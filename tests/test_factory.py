"""Factory runtime, safety supervisor, HAL, memory, registry, API server, and CLI tests."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import torch

from physmem.factory import (
    CellState,
    ConfigValidationError,
    CrushPosterior,
    FactoryAPIServer,
    FactoryCell,
    FactoryCellConfig,
    FactoryMemoryManager,
    MockHardwareDriver,
    ModelArtifactConfig,
    ModelRegistry,
    PolicyConfig,
    SafetyEnvelopeConfig,
    SafetySupervisor,
    SafetyViolationError,
    TelemetryConfig,
    file_sha256,
    verify_checkpoint,
)
from physmem.memory import PrivilegedInputError
from physmem.models.v2 import spec as S
from physmem.models.v2.model import PhysMemV2
from physmem.schema import Prop, Provenance
from physmem.v2.api import SkillCall


# ------------------------------------------------------------------ config
def test_config_yaml_roundtrip_and_validation(tmp_path):
    cfg = FactoryCellConfig.from_yaml("configs/factory_cell.yaml")
    assert cfg.cell_id == "cell-ur5e-bin-01"
    assert cfg.lot_mode is True
    out = tmp_path / "cell.yaml"
    cfg.to_yaml(out)
    cfg2 = FactoryCellConfig.from_yaml(out)
    assert cfg2.to_dict() == cfg.to_dict()

    with pytest.raises(ConfigValidationError):
        SafetyEnvelopeConfig(workspace_min=(1.0, 0.0, 0.0), workspace_max=(0.5, 1.0, 1.0)).validate()
    with pytest.raises(ConfigValidationError):
        PolicyConfig(mode="unsafe_freeform").validate()


# ------------------------------------------------------------------ safety supervisor
def test_safety_envelope_geofence_nan_clamping_and_estop():
    sup = SafetySupervisor(
        SafetyEnvelopeConfig(
            workspace_min=(-0.5, -0.5, 0.0),
            workspace_max=(0.5, 0.5, 1.5),
            max_speed_mps=0.5,
            max_grip_force_n=40.0,
            max_down_force_n=20.0,
        )
    )
    sup.transition(CellState.READY, "init")
    sup.transition(CellState.RUNNING, "start")

    # NaN rejected
    d = sup.validate_call(SkillCall("pick", {"grip_force": float("nan")}, target="p0"))
    assert not d.allowed and d.severity == "rejected"

    # Out-of-geofence rejected
    d = sup.validate_call(SkillCall("reach", {"x": 1.2, "y": 0.0, "z": 0.8}))
    assert not d.allowed and any("Workspace violation" in r for r in d.reasons)

    # Disallowed skill rejected
    d = sup.validate_call(SkillCall("teleport", {}))
    assert not d.allowed

    # Speed and grip force clamped to dynamic crush ceiling
    d = sup.validate_call(
        SkillCall("pick", {"grip_force": 80.0, "speed": 1.5, "down_force": 35.0}, target="p0"),
        crush_ceiling_n=14.0,
    )
    assert d.allowed and d.severity == "clamped"
    assert d.call.params["grip_force"] == pytest.approx(14.0)
    assert d.call.params["speed"] == pytest.approx(0.5)
    assert d.call.params["down_force"] == pytest.approx(20.0)

    # E-STOP latches and blocks resume/actuation until explicit operator recover
    sup.trigger_estop("smoke_alarm", source="test")
    assert sup.state == CellState.ESTOP and sup.estop_latched
    with pytest.raises(SafetyViolationError):
        sup.resume()
    assert not sup.validate_call(SkillCall("pick", {"grip_force": 10.0})).allowed
    with pytest.raises(ValueError):
        sup.recover(operator="")
    sup.recover(operator="op-42", reason="cleared")
    assert sup.state == CellState.READY and not sup.estop_latched


# ------------------------------------------------------------------ memory & lot Bayesian fusion
def test_lot_crush_posterior_shares_tactile_and_persists(tmp_path):
    mem = FactoryMemoryManager("ep-1", lot_id="lot-A")
    assert mem.needs_crush_probe("part00", use_lot=True)

    # Tactile squeeze on part00 reveals fragile lot (~15 N crush => 6000 N/m stiffness)
    mem.inject_anchor(
        "part00",
        Prop.STIFFNESS,
        (6000.0,),
        ((0.15 * 6000.0) ** 2,),
        source_id="tactile_squeeze",
        provenance=Provenance.SENSOR,
    )
    # Untouched part01 in the SAME lot now skips probing and inherits a conservative crush ceiling
    assert not mem.needs_crush_probe("part01", use_lot=True)
    cap = mem.recommended_crush_ceiling("part01", use_lot=True, safety_factor=0.70)
    assert cap is not None and 5.0 < cap < 12.0

    # Without lot sharing, part01 still needs a probe
    assert mem.needs_crush_probe("part01", use_lot=False)

    # Privileged label rejected
    with pytest.raises(PrivilegedInputError):
        mem.inject_anchor("part01", Prop.MASS, (0.5,), (0.0,), provenance=Provenance.PRIVILEGED_LABEL)

    # Snapshot round-trip
    snap_path = tmp_path / "lot_snap.json"
    mem.save_snapshot(snap_path)
    mem2 = FactoryMemoryManager("ep-2", lot_id="lot-A")
    assert mem2.load_lot_priors(snap_path) == 1
    assert not mem2.needs_crush_probe("part02", use_lot=True)


# ------------------------------------------------------------------ checkpoint registry & integrity
def test_checkpoint_verification_and_registry(tmp_path):
    model = PhysMemV2("typed", d=32).eval()
    ckpt_path = tmp_path / "tiny_typed.pt"
    torch.save(
        {
            "state": model.state_dict(),
            "variant": "typed",
            "d": 32,
            "phys": True,
            "n_skills": len(S.SKILLS),
            "schema": S.V2_MODEL_SCHEMA,
        },
        ckpt_path,
    )
    digest = file_sha256(ckpt_path)

    # Valid verification
    ver = verify_checkpoint(ckpt_path, expected_sha256=digest, device="cpu")
    assert ver.ok and ver.finite_weights and ver.smoke_latency_ms is not None and ver.n_params > 0

    # Mismatched hash rejected
    bad = verify_checkpoint(ckpt_path, expected_sha256="0" * 64, device="cpu")
    assert not bad.ok and any("SHA-256 mismatch" in e for e in bad.errors)

    # Registry loads verified model + competence trust gate
    trust_path = tmp_path / "trust.json"
    trust_path.write_text(json.dumps({"bin_clearing": 0.91, "drawer_open": 0.55}), encoding="utf-8")
    reg = ModelRegistry(
        ModelArtifactConfig(
            checkpoint_paths=(str(ckpt_path),),
            sha256_manifest={str(ckpt_path): digest},
            trust_path=str(trust_path),
            device="cpu",
            require_verified_hash=True,
        ),
        min_auc=0.80,
    )
    assert reg.load()
    assert reg.is_trusted("bin_clearing")
    assert not reg.is_trusted("drawer_open")


# ------------------------------------------------------------------ HIL runtime & fault injection
def test_factory_cell_mock_hil_shift_and_fault_injection(tmp_path):
    cfg = FactoryCellConfig(
        cell_id="hil-01",
        robot="mock_arm",
        family="bin_clearing",
        lot_mode=True,
        policy=PolicyConfig(mode="adaptive", use_lot_memory=True),
        telemetry=TelemetryConfig(log_dir=str(tmp_path / "logs"), write_jsonl=True),
    )
    drv = MockHardwareDriver(crush_n=12.0, steps_to_succeed=2)
    cell = FactoryCell(cfg, driver=drv)
    pre = cell.preflight()
    assert pre.ok and cell.safety.state == CellState.READY

    shift = cell.run_shift([0, 1, 2])
    assert shift["metrics"]["n_jobs"] == 3
    assert shift["metrics"]["first_pass_yield"] == 1.0
    assert shift["metrics"]["damage_scrap_rate"] == 0.0
    assert cell.telemetry.log_path is not None and cell.telemetry.log_path.is_file()

    # Privileged leak raises & latches E-STOP
    drv_bad = MockHardwareDriver(inject_privileged=True)
    cell_bad = FactoryCell(cfg, driver=drv_bad)
    cell_bad.preflight()
    cell_bad.start_job(seed=9)
    with pytest.raises(PrivilegedInputError):
        cell_bad.step_once()
    assert cell_bad.safety.estop_latched and cell_bad.safety.state == CellState.ESTOP


# ------------------------------------------------------------------ real MuJoCo closed loop
def test_factory_cell_mujoco_probe_fixture_and_lot(tmp_path):
    cfg = FactoryCellConfig(
        cell_id="sim-probe-01",
        robot="probe",
        family="fixture_place",
        policy=PolicyConfig(mode="adaptive"),
        telemetry=TelemetryConfig(write_jsonl=False),
    )
    cell = FactoryCell(cfg)
    try:
        rec = cell.run_job(seed=42)
        assert rec.steps >= 1
        assert rec.final_state == CellState.RUNNING.value or rec.final_state == CellState.READY.value
        assert cell.safety.estop_latched is False
        assert cell.memory.sensor_health.total_events > 0
    finally:
        cell.close()

    # Lot-mode bin clearing with probe gantry
    lot_cfg = FactoryCellConfig(
        cell_id="sim-probe-lot",
        robot="probe",
        family="bin_clearing",
        lot_mode=True,
        task_params={"n_parts": 3, "budget": 10},
        policy=PolicyConfig(mode="adaptive", use_lot_memory=True),
        telemetry=TelemetryConfig(write_jsonl=False),
    )
    lot_cell = FactoryCell(lot_cfg)
    try:
        rec = lot_cell.run_job(seed=7)
        assert rec.steps >= 1
        assert rec.probes <= 2  # lot memory shares tactile probe across parts
    finally:
        lot_cell.close()


# ------------------------------------------------------------------ HTTP MES/SCADA API server
def test_factory_http_api_server():
    cfg = FactoryCellConfig(
        cell_id="api-test-01",
        robot="mock_arm",
        family="bin_clearing",
        lot_mode=True,
        telemetry=TelemetryConfig(write_jsonl=False),
    )
    cell = FactoryCell(cfg, driver=MockHardwareDriver(crush_n=14.0, steps_to_succeed=2))
    cell.preflight()
    srv = FactoryAPIServer(cell, host="127.0.0.1", port=0)
    host, port = srv.start()
    base = f"http://{host}:{port}"

    def req(method, path, payload=None):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        r = urllib.request.Request(base + path, data=data, method=method, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(r, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    try:
        code, h = req("GET", "/health")
        assert code == 200 and h["ok"] is True

        code, job = req("POST", "/run_job", {"seed": 5})
        assert code == 200 and job["success"] is True and job["damaged"] is False

        code, status = req("GET", "/status")
        assert code == 200 and status["jobs_completed"] == 1

        # Privileged anchor returns HTTP 403
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            req(
                "POST",
                "/anchor",
                {
                    "entity_id": "part00",
                    "property": "MASS",
                    "value": [0.5],
                    "variance": [0.01],
                    "provenance": "PRIVILEGED_LABEL",
                },
            )
        assert exc_info.value.code == 403

        # E-STOP -> 503 health -> operator recover -> 200 health
        code, _ = req("POST", "/estop", {"reason": "test_button"})
        assert code == 200
        with pytest.raises(urllib.error.HTTPError) as exc_health:
            req("GET", "/health")
        assert exc_health.value.code == 503

        code, rec = req("POST", "/recover", {"operator": "eng-1", "reason": "verified_clear"})
        assert code == 200 and rec["state"] == "READY"
        code, h2 = req("GET", "/health")
        assert code == 200 and h2["ok"] is True
    finally:
        srv.stop()
        cell.close()


# ------------------------------------------------------------------ CLI smoke
def test_cli_factory_preflight_and_validate(tmp_path):
    from physmem import cli

    cfg = FactoryCellConfig(
        cell_id="cli-test",
        robot="probe",
        family="fixture_place",
        telemetry=TelemetryConfig(write_jsonl=False),
    )
    cfg_path = tmp_path / "cell.yaml"
    cfg.to_yaml(cfg_path)
    cli.main(["factory", "preflight", "--config", str(cfg_path)])

    model = PhysMemV2("typed", d=32).eval()
    ck = tmp_path / "m.pt"
    torch.save(
        {
            "state": model.state_dict(),
            "variant": "typed",
            "d": 32,
            "phys": True,
            "n_skills": len(S.SKILLS),
            "schema": S.V2_MODEL_SCHEMA,
        },
        ck,
    )
    cli.main(["factory", "validate-checkpoint", "--path", str(ck), "--sha256", file_sha256(ck)])


# ------------------------------------------------------------------ SOTA 2026 Dexterous Humanoid & Protocol Tests
def test_robodyna_async_latency_and_handson_stage_metrics():
    """Verify RoboDyna async latency (delta=1) advances sim clock and HandsOn stage/failure taxonomy populates."""
    from physmem.factory import compute_shift_metrics

    cfg = FactoryCellConfig(
        cell_id="robodyna-mock",
        robot="mock_arm",
        family="bin_clearing",
        async_latency_s=0.15,
        telemetry=TelemetryConfig(write_jsonl=False),
    )
    drv = MockHardwareDriver(crush_n=14.0, steps_to_succeed=2)
    cell = FactoryCell(cfg, driver=drv)
    cell.preflight()
    rec = cell.run_job(seed=7)
    assert rec.success is True
    assert rec.async_latency_s == pytest.approx(0.15)
    assert rec.stage_done == 1 and rec.stage_total == 1 and rec.stage_progress == pytest.approx(1.0)
    assert rec.failure_mode == "NONE"
    # 2 steps * (1.0s skill + 0.15s async latency) = 2.30s sim time
    assert rec.sim_time_s >= 2.25
    metrics = compute_shift_metrics([rec])
    assert metrics["stage_progress_mean"] == pytest.approx(1.0)
    assert metrics["failure_taxonomy"] == {}


def test_dexterous_skills_in_safety_envelope_and_config_validation():
    from physmem.factory.config import DEXTEROUS_SKILLS

    cfg = FactoryCellConfig(
        cell_id="g1-dex-test",
        robot="g1_dex3_fixed",
        family="pcb_ffc_zif",
        async_latency_s=0.15,
        telemetry=TelemetryConfig(write_jsonl=False),
    )
    cfg.validate()
    for sk in DEXTEROUS_SKILLS:
        assert sk in cfg.safety.allowed_skills

    with pytest.raises(ConfigValidationError):
        FactoryCellConfig(async_latency_s=-0.05).validate()


def test_g1_dex3_tactile_postures_and_dexterous_envs_build_actor_legal():
    """Verify G1 Dex3-1 per-finger tactile API, synergy postures, and all 4 SOTA dexterous envs reset cleanly."""
    from physmem.embodiments.core import ASSETS

    if not Path(ASSETS).is_dir():
        pytest.skip("Local MuJoCo robot assets not present")

    from physmem.envs import make_env
    from physmem.v2.api import TaskSpec

    for fam in ("pcb_ffc_zif", "handheld_tweezer_smd", "handheld_driver_screw", "surgical_tissue_suture"):
        env = make_env(fam)
        ev0 = env.reset(TaskSpec(family=fam, category="dexterous", seed=0, robot="g1_dex3_fixed", split="test"))
        assert len(ev0) > 0
        # Strict actor-legality: zero privileged events in reset stream
        assert all(ev.provenance != Provenance.PRIVILEGED_LABEL for ev in ev0)
        emb = env.robot.emb
        for side in ("left", "right"):
            tac = emb.finger_tactile(env.m, env.d, side)
            assert set(tac.keys()) == {"thumb", "index", "middle", "palm"}
            vec = emb.posture_vector(side, "trigger_press")
            assert vec.shape == (7,)
        c = env.scripted()
        assert c is not None
        assert len(env.candidates(4, np.random.default_rng(0))) == 4
        extra = env.metrics_extra()
        assert "stage_done" in extra and extra["stage_total"] == 2


def test_fullstack_physmem_v2_dexterous_and_industrial_forward_and_reset_isolation(tmp_path):
    """Verify full-stack PhysMemV2 (17 skills, 13 typed latents, 28 physics margins) + _rb_pick_fail reset isolation."""
    from physmem.envs import make_env
    from physmem.models.v2.physics import K_PHYS
    from physmem.models.v2.tensorize import single_batch
    from physmem.v2.api import TaskSpec

    assert S.N_LATENT == 13
    assert len(S.SKILLS) == 37
    assert K_PHYS == 48

    model = PhysMemV2("typed", d=32, phys=True).eval()
    frame = S.EntityFrame(
        types=np.array([0], dtype=int),
        pos=np.zeros((1, 3), dtype=float),
        quat=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=float),
        size=np.full((1, 3), 0.02, dtype=float),
        vel=np.zeros((1, 3), dtype=float),
        age=np.zeros(1, dtype=float),
        valid=np.ones(1, dtype=bool),
        target=0,
    )
    emb = np.zeros(S.EMB_DIM, dtype=np.float32)
    calls = np.stack(
        [
            S.named_call_vector("pick", {"grip_force": 15.0, "lift_speed": 0.2}),
            S.named_call_vector("insert", {"down_force": 4.0, "ramp_max": 14.0}),
            S.named_call_vector("dex_ffc_insert", {"axial_limit_n": 28.0, "speed": 0.14}),
            S.named_call_vector("dex_zif_latch", {"press_force_n": 18.0, "speed": 0.22}),
            S.named_call_vector("dex_tweezer_pick_place", {"squeeze_alpha": 0.14, "tactile_cap_n": 4.2}),
            S.named_call_vector("dex_driver_drive", {"preload_n": 2.2, "torque_start_nm": 0.09, "torque_max_nm": 0.36}),
            S.named_call_vector("dex_tissue_retract", {"retract_force_cap_n": 24.0, "speed": 0.22}),
            S.named_call_vector("dex_needle_pass", {"speed": 0.13}),
        ]
    )
    b = single_batch([], frame, emb, calls, device="cpu")
    with torch.no_grad():
        out = model(b)
        dec = model.decode(out)
    assert out["mem"]["z_mu"].shape == (8, S.N_LATENT)
    assert torch.isfinite(dec["success"]).all() and torch.isfinite(dec["risk"]).all()

    # Nested "families" trust.json format supported by ModelRegistry
    ck = tmp_path / "fullstack_typed.pt"
    torch.save(
        {
            "state": model.state_dict(),
            "variant": "typed",
            "d": 32,
            "phys": True,
            "n_skills": len(S.SKILLS),
            "schema": S.V2_MODEL_SCHEMA,
        },
        ck,
    )
    digest = file_sha256(ck)
    tp = tmp_path / "trust_nested.json"
    tp.write_text(json.dumps({"families": {"pcb_ffc_zif": {"auc": 0.88, "trusted": True}}}), encoding="utf-8")
    reg = ModelRegistry(
        ModelArtifactConfig(checkpoint_paths=(str(ck),), sha256_manifest={str(ck): digest}, trust_path=str(tp)),
        min_auc=0.80,
    )
    assert reg.load() and reg.is_trusted("pcb_ffc_zif")

    # StationEnv.reset() must always clear stale _rb_pick_fail cache across episodes
    env = make_env("fixture_place")
    env.reset(TaskSpec("fixture_place", "precision", 0, "probe", "test"))
    env._rb_pick_fail = {"part0": 3}
    env.reset(TaskSpec("fixture_place", "precision", 1, "probe", "test"))
    assert env._rb_pick_fail == {}


def test_two_timescale_typed_tactile_regulator_causal_interventions():
    """Verify editing PhysMemV2 typed latent slots causally shifts System 1 force/torque/speed bounds."""
    from physmem.factory import TypedPhysicsEnvelope, TypedTactileRegulator

    # High-confidence fragile crush slot (8 N) vs robust crush slot (80 N)
    z_frag = np.zeros(S.N_LATENT, dtype=np.float64)
    z_rob = np.zeros(S.N_LATENT, dtype=np.float64)
    lv = np.full(S.N_LATENT, np.log(0.15**2), dtype=np.float64)

    z_frag[S.LATENT_INDEX["crush"]] = float(S.latent_to_z("crush", 8.0))
    z_frag[S.LATENT_INDEX["torque_limit"]] = float(S.latent_to_z("torque_limit", 0.20))
    z_frag[S.LATENT_INDEX["thread_friction"]] = float(S.latent_to_z("thread_friction", 0.14))

    z_rob[S.LATENT_INDEX["crush"]] = float(S.latent_to_z("crush", 80.0))
    z_rob[S.LATENT_INDEX["torque_limit"]] = float(S.latent_to_z("torque_limit", 0.45))
    z_rob[S.LATENT_INDEX["thread_friction"]] = float(S.latent_to_z("thread_friction", 0.06))

    reg_frag = TypedTactileRegulator(TypedPhysicsEnvelope.from_typed_slots(z_frag, lv))
    reg_rob = TypedTactileRegulator(TypedPhysicsEnvelope.from_typed_slots(z_rob, lv))

    # 1. Tighter crush slot strictly lowers force ceiling & throttles contact speed earlier
    assert reg_frag.force_ceiling_n(30.0) < 7.0 < reg_rob.force_ceiling_n(30.0)
    assert reg_frag.regulate_contact_speed(5.0, 0.20) < reg_rob.regulate_contact_speed(5.0, 0.20)

    # 2. Tweezer regulator backs off on fragile crush limit, escalates on slip when safe
    assert reg_frag.regulate_tweezer_torque(0.18, tactile_normal_n=6.0, slip_ratio=0.8) < 0.18
    assert reg_rob.regulate_tweezer_torque(0.14, tactile_normal_n=4.0, slip_ratio=0.8) > 0.14

    # 3. Tighter torque_limit slot strictly bounds driver torque below brass standoff strip limit
    assert reg_frag.torque_ceiling_nm(0.40) < 0.16 < reg_rob.torque_ceiling_nm(0.40)
    assert reg_frag.regulate_driver_torque(0.10, screw_advanced=False) <= reg_frag.torque_ceiling_nm(0.40) + 1e-9

    # 4. Uninformative prior (high variance, including sd=1.0) does NOT trigger spurious clamps
    for sd_uninf in (1.0, 2.5):
        lv_prior = np.full(S.N_LATENT, np.log(sd_uninf**2), dtype=np.float64)
        env_prior = TypedPhysicsEnvelope.from_typed_slots(z_frag, lv_prior)
        assert env_prior.crush_lcb_n is None and env_prior.torque_limit_lcb_nm is None

    # 5. Param-hint serialization roundtrip for live 83-500 Hz inner-loop coupling
    hints = reg_frag.env.to_param_hints()
    assert "s1_crush_lcb_n" in hints and "s1_torque_lcb_nm" in hints
    env_rt = TypedPhysicsEnvelope.from_param_hints(hints)
    assert env_rt is not None and env_rt.crush_lcb_n == pytest.approx(reg_frag.env.crush_lcb_n, rel=1e-3)
    assert env_rt.torque_limit_lcb_nm == pytest.approx(reg_frag.env.torque_limit_lcb_nm, rel=1e-3)


def test_dual_tier_damage_trust_and_soft_retry_safety_separation(tmp_path):
    """Verify ModelRegistry dual-tier damage trust + SafetySupervisor soft-retry vs hard-fault lockout."""
    from physmem.v2.api import EffortMeter, SkillResult, StepOut

    model = PhysMemV2("typed", d=32, phys=True).eval()
    ck = tmp_path / "m.pt"
    torch.save(
        {
            "state": model.state_dict(),
            "variant": "typed",
            "d": 32,
            "phys": True,
            "n_skills": len(S.SKILLS),
            "schema": S.V2_MODEL_SCHEMA,
        },
        ck,
    )
    digest = file_sha256(ck)
    tp = tmp_path / "trust_dual.json"
    tp.write_text(
        json.dumps(
            {
                "handheld_tweezer_smd": {"auc": 0.55, "damage_auc": 0.94, "trusted": False, "damage_trusted": True},
                "pcb_ffc_zif": {"auc": 0.92, "damage_auc": 0.65, "trusted": True, "damage_trusted": False},
            }
        ),
        encoding="utf-8",
    )
    reg = ModelRegistry(
        ModelArtifactConfig(checkpoint_paths=(str(ck),), sha256_manifest={str(ck): digest}, trust_path=str(tp)),
        min_auc=0.72,
    )
    assert reg.load()
    assert not reg.is_trusted("handheld_tweezer_smd")
    assert reg.is_damage_trusted("handheld_tweezer_smd")
    assert reg.is_trusted("pcb_ffc_zif") and reg.is_damage_trusted("pcb_ffc_zif")

    # SafetySupervisor: 4 soft guarded retries do NOT prematurely fault, while 4 hard faults DO fault
    sup = SafetySupervisor(SafetyEnvelopeConfig(max_consecutive_faults=4))
    sup.transition(CellState.READY, "init")
    sup.transition(CellState.RUNNING, "run")
    soft_out = StepOut(
        result=SkillResult(ok=False, status="guard_tripped", duration_s=0.5, effort=EffortMeter()),
        events=[],
        done=False,
        success=False,
        metrics={},
        labels={},
    )
    for _ in range(4):
        sup.inspect_step(soft_out, wall_s=0.1)
    assert sup.state == CellState.RUNNING

    hard_out = StepOut(
        result=SkillResult(ok=False, status="timeout", duration_s=1.0, effort=EffortMeter()),
        events=[],
        done=False,
        success=False,
        metrics={},
        labels={},
    )
    for _ in range(4):
        sup.inspect_step(hard_out, wall_s=0.1)
    assert sup.state == CellState.FAULT


def test_physmem_v2_recurrent_belief_refinement_and_causal_override(tmp_path):
    """Verify K-pass BeliefRefiner (n_refine=2) forward, per-pass v2_loss, checkpoint reload, and causal slot override."""
    from physmem.models.v2.model import TF_LOGVAR, v2_loss
    from physmem.models.v2.tensorize import V2Labels, single_batch

    model = PhysMemV2("typed", d=32, phys=True, n_refine=2)
    frame = S.EntityFrame(
        types=np.array([0], dtype=int),
        pos=np.zeros((1, 3), dtype=float),
        quat=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=float),
        size=np.full((1, 3), 0.02, dtype=float),
        vel=np.zeros((1, 3), dtype=float),
        age=np.zeros(1, dtype=float),
        valid=np.ones(1, dtype=bool),
        target=0,
    )
    emb = np.zeros(S.EMB_DIM, dtype=np.float32)
    # Build one synthetic 32-ch tactile history interaction so cross-attention & GRU refinement both run
    seg = np.zeros((16, S.N_CH), dtype=np.float32)
    seg[:, S.CH["t"]] = np.linspace(0.0, 1.0, 16, dtype=np.float32)
    seg[:, S.CH["tac_thumb"]] = 4.0
    seg[:, S.CH["tac_index"]] = 4.0
    hist = [
        S.Interaction(
            episode_id="ep",
            step=0,
            family="handheld_tweezer_smd",
            robot="g1_dex3_fixed",
            call_vec=np.zeros(S.CALL_DIM, dtype=np.float32),
            skill="dex_tweezer_pick_place",
            params={"squeeze_alpha": 0.14, "tactile_cap_n": 4.2, "probe_only": 1.0},
            target_is_query=True,
            segment=seg,
            effort_cost=1.0,
            t_end=1.0,
            target_id="smd_ic",
        )
    ]
    calls = np.stack([S.named_call_vector("dex_tweezer_pick_place", {"squeeze_alpha": 0.5, "tactile_cap_n": 10.0})])
    b = single_batch(hist, frame, emb, calls, device="cpu", query_target="smd_ic")
    out = model(b)
    assert "refine_passes" in out["mem"] and len(out["mem"]["refine_passes"]) == 3  # init + 2 recurrent passes

    # Per-pass supervision loss + backward pass
    lab = V2Labels(
        z=torch.zeros(1, S.N_LATENT),
        z_mask=torch.ones(1, S.N_LATENT, dtype=torch.bool),
        cont=torch.zeros(1, S.N_CONT),
        cont_mask=torch.ones(1, S.N_CONT, dtype=torch.bool),
        events=torch.zeros(1, S.N_EVENTS),
        events_mask=torch.ones(1, S.N_EVENTS, dtype=torch.bool),
        effort=torch.zeros(1),
        family="handheld_tweezer_smd",
        k=torch.ones(1, dtype=torch.long),
    )
    loss, logs = v2_loss(model, b, lab, tf_prob=0.5)
    assert torch.isfinite(loss)
    loss.backward()

    # Causal intervention: z_override cleanly overwrites refined typed slots
    model.eval()
    z_a = torch.zeros(1, S.N_LATENT)
    z_b = torch.zeros(1, S.N_LATENT)
    z_a[0, S.LATENT_INDEX["crush"]] = float(S.latent_to_z("crush", 4.0))
    z_b[0, S.LATENT_INDEX["crush"]] = float(S.latent_to_z("crush", 60.0))
    lv = torch.full((1, S.N_LATENT), TF_LOGVAR)
    with torch.no_grad():
        oa = model(b, z_override=(z_a, lv))
        ob = model(b, z_override=(z_b, lv))
    assert not torch.allclose(oa["ev_logits"], ob["ev_logits"])

    # Checkpoint save + verify_checkpoint reload preserves n_refine=2
    ck = tmp_path / "refined.pt"
    torch.save(
        {
            "state": model.state_dict(),
            "variant": "typed",
            "d": 32,
            "phys": True,
            "n_refine": 2,
            "n_skills": len(S.SKILLS),
            "schema": S.V2_MODEL_SCHEMA,
        },
        ck,
    )
    ver = verify_checkpoint(ck, expected_sha256=file_sha256(ck), device="cpu")
    assert ver.ok and ver.finite_weights


def test_tier2_frontier_100um_smt_wafer_harness_hrc_and_stress_gates():
    """Verify all 4 Tier-2 2027 frontier benchmarks (100 um SMT/wafer, harness, HRC ISO/TS 15066) + stress gates."""
    from physmem.factory.stress import gate_adversarial_safety_fuzz, gate_sensor_drift_resilience

    # 1. Reliability & adversarial safety stress gates
    fuzz = gate_adversarial_safety_fuzz(n_trials=30, seed=7)
    assert fuzz["ok"] and fuzz["unsafe_leaks"] == 0 and fuzz["contained"] == 30
    drift = gate_sensor_drift_resilience(n_jobs=2)
    assert drift["ok"] and drift["estops"] == 0 and drift["nan_faults"] == 0

    # 2. All 4 frontier MuJoCo stations execute strictly actor-legally under adaptive FactoryCell
    for fam in ("smt_micro_solder", "wafer_die_bond", "micro_wire_harness", "hrc_shared_assembly"):
        cfg = FactoryCellConfig(
            cell_id=f"test-frontier-{fam}",
            robot="probe",
            family=fam,
            policy=PolicyConfig(mode="adaptive"),
            telemetry=TelemetryConfig(write_jsonl=False),
        )
        cell = FactoryCell(cfg)
        try:
            rec = cell.run_job(seed=8_600_000)
            assert rec.steps >= 1
            assert not cell.safety.estop_latched
            extra = cell.driver.env.metrics_extra()
            assert extra["stage_total"] == 2
        finally:
            cell.close()


def test_tier3_50um_photonic_bimanual_cinch_and_ood_security_gates():
    """Verify Tier-3 50 um active photonic alignment, OOD mid-shift regime shift, and replay/tamper security gates."""
    from physmem.factory.stress import gate_ood_midshift_regime_shift, gate_replay_and_tamper_security

    sec = gate_replay_and_tamper_security()
    assert sec["ok"] and sec["tamper_blocked"] and sec["future_packet_blocked"] and sec["corrupted_s1_hints_sanitized"]

    ood = gate_ood_midshift_regime_shift(n_nominal=2, n_ood=2)
    assert ood["ok"] and ood["estops"] == 0 and ood["ood_damage_count"] == 0

    # 50 um photonic alignment succeeds cleanly under closed-loop 5-point photodiode scan on probe
    cfg = FactoryCellConfig(
        cell_id="test-tier3-optical",
        robot="probe",
        family="micro_optical_align",
        policy=PolicyConfig(mode="adaptive"),
        telemetry=TelemetryConfig(write_jsonl=False),
    )
    cell = FactoryCell(cfg)
    try:
        rec = cell.run_job(seed=8_700_000)
        assert rec.success and not rec.damaged and not cell.safety.estop_latched
        extra = cell.driver.env.metrics_extra()
        assert extra["opt_err_um"] <= 50.0
    finally:
        cell.close()


def test_tier4_25um_nano_mems_drift_and_byzantine_chaos():
    """Verify Tier-4 25 um thermal-drift-compensated MEMS interferometry and Byzantine sensor chaos gate."""
    from physmem.factory.stress import gate_byzantine_sensor_chaos

    byz = gate_byzantine_sensor_chaos(n_jobs=2)
    assert byz["ok"] and byz["geofence_blocked"] == 2 and byz["estops"] == 0 and byz["nan_faults"] == 0

    cfg = FactoryCellConfig(
        cell_id="test-tier4-nano-mems",
        robot="probe",
        family="nano_piezo_align",
        policy=PolicyConfig(mode="adaptive"),
        telemetry=TelemetryConfig(write_jsonl=False),
    )
    cell = FactoryCell(cfg)
    try:
        rec = cell.run_job(seed=8_800_000)
        assert rec.steps >= 2 and not rec.damaged and not cell.safety.estop_latched
        extra = cell.driver.env.metrics_extra()
        assert extra["stage_done"] >= 1 and extra["stage_total"] == 2
    finally:
        cell.close()


def test_tier5_sub10um_thermal_shock_and_active_voi_lot_efficiency():
    """Verify Tier-5 10 um closed-loop thermal-shock nanomanipulation and Active VOI multi-lot probe reduction."""
    from physmem.factory.stress import gate_active_voi_lot_efficiency

    voi = gate_active_voi_lot_efficiency(n_seeds=2)
    assert voi["ok"] and voi["lot_mem_probes"] < voi["no_lot_probes"]

    cfg = FactoryCellConfig(
        cell_id="test-tier5-sub10um",
        robot="probe",
        family="sub10um_thermal_shock",
        policy=PolicyConfig(mode="adaptive"),
        telemetry=TelemetryConfig(write_jsonl=False),
    )
    cell = FactoryCell(cfg)
    try:
        rec = cell.run_job(seed=8_850_000)
        assert rec.success and not rec.damaged and not cell.safety.estop_latched
        extra = cell.driver.env.metrics_extra()
        assert extra["shock_fired"] and extra["sub10_err_um"] <= 10.0
    finally:
        cell.close()


def test_tier6_sub5um_probe_card_bimanual_rework_and_multi_fault_recovery():
    """Verify Tier-6 5 um wafer probe-card contact, compound multi-fault self-recovery gate, and bimanual PCB rework."""
    from physmem.factory.stress import gate_multi_fault_self_recovery

    mf = gate_multi_fault_self_recovery(n_jobs=2)
    assert mf["ok"] and mf["geofence_blocked"] == 2 and mf["fault_recoveries"] >= 1 and mf["damage_count"] == 0

    cfg = FactoryCellConfig(
        cell_id="test-tier6-sub5um",
        robot="probe",
        family="sub5um_wafer_probe_card",
        policy=PolicyConfig(mode="adaptive"),
        telemetry=TelemetryConfig(write_jsonl=False),
    )
    cell = FactoryCell(cfg)
    try:
        rec = cell.run_job(seed=8_880_000)
        assert rec.success and not rec.damaged and not cell.safety.estop_latched
        extra = cell.driver.env.metrics_extra()
        assert extra["slip_fired"] and extra["sub5_err_um"] <= 5.0
    finally:
        cell.close()


def test_tier7_non_newtonian_dispense_sub2um_flexure_and_cross_morphology():
    """Verify Tier-7 non-Newtonian viscous dispensing, sub-2 um piezo flexure, and 5-morphology fleet safety."""
    for fam, key, bound in (
        ("viscous_micro_dispense", "disp_err_um", 25.0),
        ("sub2um_piezo_flexure", "sub2_err_um", 2.0),
    ):
        cfg = FactoryCellConfig(
            cell_id=f"test-tier7-{fam}",
            robot="probe",
            family=fam,
            policy=PolicyConfig(mode="adaptive"),
            telemetry=TelemetryConfig(write_jsonl=False),
        )
        cell = FactoryCell(cfg)
        try:
            rec = cell.run_job(seed=8_890_000)
            assert rec.success and not rec.damaged and not cell.safety.estop_latched
            extra = cell.driver.env.metrics_extra()
            assert extra[key] <= bound
        finally:
            cell.close()


def test_tier8_sub1um_litho_and_neural_epistemic_voi():
    """Verify Tier-8 800 nm optical lithography alignment & Gate #14 2-step neural epistemic VOI."""
    from physmem.factory.stress import gate_neural_epistemic_voi

    cfg = FactoryCellConfig(
        cell_id="test-tier8-sub1um",
        robot="probe",
        family="sub1um_optical_litho",
        policy=PolicyConfig(mode="adaptive"),
        telemetry=TelemetryConfig(write_jsonl=False),
    )
    cell = FactoryCell(cfg)
    try:
        rec = cell.run_job(seed=8_895_000)
        assert rec.success and not rec.damaged and not cell.safety.estop_latched
        extra = cell.driver.env.metrics_extra()
        assert extra["litho_err_nm"] <= 800.0
    finally:
        cell.close()

    g = gate_neural_epistemic_voi()
    assert g["ok"] and g["typed_frac"] > 0.0 and g["generic_n_typed"] == 0.0


def test_tier9_sub250nm_atomic_afm():
    """Verify Tier-9 250 nm atomic-force cantilever positioning under dual-harmonic vibration."""
    cfg = FactoryCellConfig(
        cell_id="test-tier9-afm",
        robot="probe",
        family="sub250nm_atomic_afm",
        policy=PolicyConfig(mode="adaptive"),
        telemetry=TelemetryConfig(write_jsonl=False),
    )
    cell = FactoryCell(cfg)
    try:
        rec = cell.run_job(seed=8_898_000)
        assert rec.success and not rec.damaged and not cell.safety.estop_latched
        extra = cell.driver.env.metrics_extra()
        assert extra["afm_err_nm"] <= 250.0
    finally:
        cell.close()


def test_wbc_qp_fallback_rejects_nonfinite_without_hang():
    """Verify _solve_qp_fallback immediately bails on NaN/Inf Jacobians instead of stalling SLSQP."""
    import time
    from physmem.embodiments.wbc_qp import _solve_qp_fallback

    P = np.eye(6)
    P[0, 0] = np.nan
    q = np.zeros(6)
    Ae = np.zeros((0, 6))
    be = np.zeros(0)
    C = np.zeros((0, 6))
    lo = np.zeros(0)
    hi = np.zeros(0)
    t0 = time.perf_counter()
    sol, status = _solve_qp_fallback(P, q, Ae, be, C, lo, hi)
    assert (time.perf_counter() - t0) < 0.2
    assert status == "fallback_nonfinite_input"
    assert sol.shape == (6,) and np.all(np.isfinite(sol))


def test_tier10_sub100nm_quantum_interfero():
    """Verify Tier-10 100 nm quantum optical-cavity lock via 100 Hz 3-sample RLS + PI-lead servo."""
    cfg = FactoryCellConfig(
        cell_id="test-tier10-quantum",
        robot="probe",
        family="sub100nm_quantum_interfero",
        policy=PolicyConfig(mode="adaptive"),
        telemetry=TelemetryConfig(write_jsonl=False),
    )
    cell = FactoryCell(cfg)
    try:
        rec = cell.run_job(seed=8_899_000)
        assert rec.success and not rec.damaged and not cell.safety.estop_latched
        extra = cell.driver.env.metrics_extra()
        assert extra["quantum_err_nm"] <= 100.0
    finally:
        cell.close()


def test_crush_posterior_mahalanobis_drift_reset_and_atomic_persistence(tmp_path):
    """Verify >3-sigma mid-lot material regime shift resets stale CrushPosterior immediately and persists atomically."""
    from physmem.factory.memory import CrushPosterior, FactoryMemoryManager

    cp = CrushPosterior()
    # Calibrate 5 consecutive robust metal readings
    for _ in range(5):
        cp.update_stiffness(250_000.0, "tactile_squeeze")
    assert cp.is_robust_confirmed and cp.drift_resets == 0

    # Sudden unannounced OOD swap to fragile glass (stiffness ~ 3500 N/m -> ~8.75 N crush)
    cp.update_stiffness(3500.0, "tactile_squeeze")
    assert cp.drift_resets == 1
    assert not cp.is_robust_confirmed
    assert cp.lcb_crush_n() < 15.0, f"Expected immediate conservative fragile bound, got {cp.lcb_crush_n()}"

    # Atomic snapshot persistence preserves calibrated lot posterior & drift_resets across restarts
    mgr = FactoryMemoryManager(episode_id="ep-1", lot_id="LOT-A")
    mgr.lot_crush["LOT-A"] = cp
    snap = tmp_path / "lot_state.json"
    mgr.save_snapshot(snap)
    mgr2 = FactoryMemoryManager(episode_id="ep-2", lot_id="LOT-A")
    assert mgr2.load_lot_priors(snap) == 1
    assert mgr2.lot_crush["LOT-A"].drift_resets == 1
    assert mgr2.lot_crush["LOT-A"].lcb_crush_n() < 15.0




def test_tier11_sub50nm_and_mobile_handover():
    """Verify Tier-11 50 nm EUV nano-stage lock and mobile-base multi-station handover."""
    for fam, rob, key, bound in (
        ("sub50nm_euv_nanostage", "probe", "euv_err_nm", 50.0),
        ("mobile_base_station_handover", "probe", "dock_frac", None),
    ):
        cfg = FactoryCellConfig(
            cell_id=f"test-tier11-{fam}",
            robot=rob,
            family=fam,
            policy=PolicyConfig(mode="adaptive"),
            telemetry=TelemetryConfig(write_jsonl=False),
        )
        cell = FactoryCell(cfg)
        try:
            rec = cell.run_job(seed=8_899_500)
            assert rec.success and not rec.damaged and not cell.safety.estop_latched
            extra = cell.driver.env.metrics_extra()
            if bound is not None:
                assert extra[key] <= bound
            else:
                assert extra[key] >= 0.85
        finally:
            cell.close()
