"""V3 section 0: structural guarantees of the looped belief store and the chain family."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mujoco")

from physmem.models.v3 import belief as B, chain as C
from physmem.models.v3.tracks import CameraTracker


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    from physmem import v3_chain
    d = tmp_path_factory.mktemp("chain")
    v3_chain.gen(str(d), "train", 12)
    return B.ChainStore(str(d / "train.npz"), "cpu")


def test_tracker_backprojection_exact_without_noise():
    rng = np.random.default_rng(0)
    cfg = dict(jitter=0, frame_drop=0, px=0, outlier_p=0, kp_drop=0, occ_p=0, depth_rel=0, depth_abs=0, calib_f=0,
               calib_rot=0, calib_t=0)
    cam = CameraTracker(rng, cfg=cfg)
    P = np.array([[[0.05, 0.0, 0.04], [0.2, 0.0, 0.04]]])
    u, v, d = cam.observe(P, rng)
    assert np.allclose(cam.backproject(u, v, d), P, atol=1e-9)


def test_law_residuals_small_on_truth(store):
    b, lab = store.gather(store.rows())
    mass = torch.where(b.ent_type == 0, torch.full_like(lab.mass, C.PUSHER_M), lab.mass)
    r = B.law_residuals(lab.X, lab.V, lab.Fint, mass, lab.mu, lab.k, b)
    assert r["cone"] < 0.01 and r["slide"] < 0.01 and r["comp"] < 0.05 and r["kin"] < 0.5


def test_lbs_state_passes_only_through_named_store(store):
    """editing a named belief between passes changes everything downstream; re-running a pass from the written
    store reproduces the model's next store exactly (no hidden channel)."""
    torch.manual_seed(0)
    m = B.build("lbs").eval()
    b, _ = store.gather(store.rows()[:8])
    ids = torch.randn(8, C.N_ENT, B.ID_D)
    with torch.no_grad():
        outs = m(b, passes=3, ids=ids)
        ev = m.evidence(b, ids)
        mask = B.graph_mask(b)
        cl = [B.anchor_mask(b)]
        nxt = B.apply_clamps(m.step(outs[1], b, ids, ev, mask, 2), cl)
    assert torch.allclose(nxt.ent, outs[2].ent, atol=1e-5) and torch.allclose(nxt.edge, outs[2].edge, atol=1e-5)


def test_clamps_hold_at_every_pass(store):
    m = B.build("lbs").eval()
    b, _ = store.gather(store.rows()[:4])
    mm = torch.zeros(4, C.N_ENT, B.NP + 2 * B.NT, dtype=torch.bool); mm[:, 1, 1] = True
    val = torch.full((4, C.N_ENT, B.NP + 2 * B.NT), 1.234)
    with torch.no_grad():
        outs = m(b, passes=4, clamps=((mm, val),))
    for s in outs:
        assert torch.allclose(s.pm()[:, 1, 1], torch.full((4,), 1.234))


def test_blocking_all_edges_isolates_entities(store):
    """with every relation blocked, entity 1's beliefs cannot depend on other entities' evidence."""
    m = B.build("lbs").eval()
    rows = store.rows(ks=(3,))[:6]
    b, _ = store.gather(rows)
    ids = torch.randn(len(rows), C.N_ENT, B.ID_D)
    blk = torch.ones(len(rows), C.N_EDGE, dtype=torch.bool)
    b2 = B.Batch(**{**b.__dict__, "ev": b.ev.clone()})
    other = b.ev_ent != 1
    b2.ev[other] += 0.05
    with torch.no_grad():
        s1 = m(b, passes=3, ids=ids, block_edges=blk)[-1]
        s2 = m(b2, passes=3, ids=ids, block_edges=blk)[-1]
        u1 = m(b, passes=3, ids=ids)[-1]
        u2 = m(b2, passes=3, ids=ids)[-1]
    assert torch.allclose(s1.ent[:, 1], s2.ent[:, 1], atol=1e-5)
    assert not torch.allclose(u1.ent[:, 1], u2.ent[:, 1], atol=1e-5)


def test_v1_has_no_writeback_typed_estimates_fixed_before_loop(store):
    m = B.build("v1").eval()
    b, _ = store.gather(store.rows()[:4])
    ids = torch.randn(4, C.N_ENT, B.ID_D)
    with torch.no_grad():
        p2 = m(b, passes=2, ids=ids)[-1].pm()
        p6 = m(b, passes=6, ids=ids)[-1].pm()
    assert torch.allclose(p2, p6)           # loop depth cannot change the typed estimates (the audited v1 gap)


def test_counterfactual_replay_close():
    p, tr, obs, a, lab = C.generate_episode(5, L=2)
    k = 2
    q = p.copy(actions=[p.actions[k]], pusher_gap=[p.pusher_gap[k]])
    tr2 = C.simulate(q, windows=1, init_state=(tr["start_x"][k], tr["start_v"][k]))
    X2, _, _ = C.grid_truth(tr2, 0)
    assert np.abs(X2[:, 1:] - lab["X"][k, 1:p.L + 1].T).max() < 0.01


def test_contract_is_superset_of_v2_latents():
    from physmem.models.v2 import spec
    from physmem.models.v3 import contract as K
    assert K.V2_LATENTS == spec.LATENT_NAMES
    for (n, tr, loc, sc, unit), p in zip(spec.LATENTS, K.PROPERTIES):
        assert (n, tr, unit) == (p[0], p[2], p[5]) and abs(loc - p[3]) < 1e-12 and abs(sc - p[4]) < 1e-12
    for n in ("spring_k", "k_over_m", "c_over_m", "mass_ratio", "restitution", "length_scale"):
        assert n in K.PROP_NAMES


def test_human_trackset_adapter_duck_typed():
    from types import SimpleNamespace
    from physmem.models.v3 import contract as K
    T = 60
    xyz = np.random.default_rng(0).normal(0, 0.01, (T, 1, 21, 3))
    xyz[:, 0, :, 1] -= np.linspace(0, 0.1, T)[:, None]          # lift along -y (up)
    xyz[5:8] = np.nan
    ts = SimpleNamespace(kind="human", t=np.arange(T) / 30.0, xyz=xyz, keypoints=K.HAND_JOINTS)
    ev, av = K.human_evidence(ts)
    assert av[0] and ev.shape == (1, 32, len(K.HUMAN_CH)) and np.isfinite(ev).all()
    assert ev[0, -1, 1] < ev[0, 0, 1]                              # wrist moves up (-y)


def test_paired_estimator_is_independent_of_future_command(store):
    from dataclasses import replace

    b, _ = store.gather(store.rows(ks=(3,))[:4])
    model = B.build("arm_i_paired", d=32).eval()
    ids = torch.zeros(len(b.xhat), C.N_ENT, B.ID_D)
    changed = replace(b, action=b.action + torch.tensor([8.0, 0.0]))
    with torch.no_grad():
        factual = model(b, passes=2, ids=ids)[-1]
        edited = model(changed, passes=2, ids=ids)[-1]
    torch.testing.assert_close(factual.pm(), edited.pm(), rtol=0, atol=0)
    assert not torch.equal(factual.xm(), edited.xm())


def test_inkling_typed_writes_backpropagate_with_language_adapters_off(store):
    pytest.importorskip("transformers.models.inkling2_loop.modeling_inkling2_loop")
    from physmem.models.inkling import tiny_text_model
    from physmem.models.v3.inkling import InklingBeliefStore

    tm = tiny_text_model(device="cpu")
    language = torch.arange(8)[None]
    with torch.no_grad():
        reference = tm(input_ids=language).last_hidden_state
    model = InklingBeliefStore(tm, d=32, lora_rank=2)
    b, _ = store.gather(store.rows(ks=(3,))[:1])
    ids = torch.zeros(len(b.xhat), C.N_ENT, B.ID_D)
    stages, _ = model.loop(b, 2, ids)
    assert not torch.equal(stages[0].pm(), stages[1].pm())
    stages[-1].pm().square().mean().backward()
    assert any(m.B.grad is not None and m.B.grad.abs().sum() > 0 for m in model.lora)
    assert all(m.mode == "off" for m in model.lora)
    with torch.no_grad():
        factual = model(b, passes=2, ids=ids)[-1]
        reassigned = model(b, passes=2, ids=torch.randn_like(ids))[-1]
        torch.testing.assert_close(factual.ent, reassigned.ent, rtol=0, atol=0)
        torch.testing.assert_close(factual.edge, reassigned.edge, rtol=0, atol=0)
        torch.testing.assert_close(tm(input_ids=language).last_hidden_state, reference, rtol=0, atol=0)
    checkpoint = model.adapter_state()
    assert checkpoint and all(name.endswith((".A", ".B")) for name in checkpoint if name.startswith("tm."))
    model.load_adapter_state(checkpoint)


def test_scheduled_actor_anchors_replace_retract_and_reject_labels(store):
    from physmem.schema import Provenance
    from physmem.memory import PrivilegedInputError

    b, _ = store.gather(store.rows(ks=(3,))[:1])
    m = B.build("arm_i_paired", d=32).eval()
    ids = torch.zeros(1, C.N_ENT, B.ID_D)
    source = Provenance.ESTIMATED
    updated = torch.tensor(2.1, requires_grad=True)
    edits = (
        B.AnchorEdit(0, 0, 1, "mass", 1.9, source),
        B.AnchorEdit(1, 0, 1, "mass", updated, source, log_variance=-3.0),
        B.AnchorEdit(2, 0, 1, "mass", None, source),
    )
    stages = m(b, passes=3, ids=ids, anchors=edits)
    torch.testing.assert_close(stages[0].pm()[0, 1, 0], torch.tensor(1.9))
    torch.testing.assert_close(stages[1].pm()[0, 1, 0], updated)
    torch.testing.assert_close(stages[1].plv()[0, 1, 0], torch.tensor(-3.0))
    assert not torch.isclose(stages[2].pm()[0, 1, 0], updated)
    stages[1].pm()[0, 1, 0].backward()
    torch.testing.assert_close(updated.grad, torch.ones_like(updated))
    with pytest.raises(PrivilegedInputError):
        m(b, passes=1, ids=ids, anchors=(B.AnchorEdit(0, 0, 1, "mass", 1.0, Provenance.PRIVILEGED_LABEL),))


def test_coverage_ignores_unlabelled_slots():
    from physmem.v3_chain_eval import central_coverage

    assert central_coverage(np.array([0.0, np.nan, 1.28, 2.0, np.nan, np.inf])) == 0.5


def test_analytic_rollout_edge_mask_blocks_contact_transport():
    run = C.AnalyticChain.run(
        x0=(0.0, 0.04, 0.10), half=(0.023, 0.024), mass=np.full((2, 2), 0.5),
        mu=np.full((2, 2), 0.2), k=0.0, spring=False, F=10.0, T=0.2,
        contact_mask=np.array([[True, True], [True, False]]), record_dynamics=True,
    )
    assert run["x"][0, -1, 2] > 0.10
    assert np.allclose(run["x"][1, :, 2], 0.10)
    assert run["impulse"][0, -1, 1] > 0
    assert np.allclose(run["impulse"][1, :, 1], 0)


def test_exact_edge_counterfactual_removes_downstream_spring():
    from physmem.v3_chain_eval import sim_window

    for seed in range(16):
        p, trajectory, *_ = C.generate_episode(seed, L=2)
        if p.spring:
            break
    assert p.spring
    z = {"eval_start_x": trajectory["start_x"][None], "eval_start_v": trajectory["start_v"][None]}
    x, impulse = sim_window(p, z, 0, 3, 10.0, 0.2, far_from=2, remove_downstream=True)
    assert np.allclose(x[:, 2], trajectory["start_x"][3, 2])
    assert np.allclose(impulse[1], 0)
    assert x[-1, 1] > x[0, 1]


def test_state_refit_supervises_only_unanchored_box_velocity():
    store = B.Store.from_parts(torch.zeros(1, 3, B.NP + 2*B.NT, requires_grad=True),
                               torch.zeros(1, 3, B.NP + 2*B.NT), torch.zeros(1, C.N_EDGE, B.GFD))
    target_v = torch.full_like(store.vm(), 0.5)
    box = torch.tensor([[False, True, False]])
    targets = (torch.zeros_like(store.pm()), box[..., None].expand_as(store.pm()),
               torch.zeros_like(store.xm()), target_v, box[..., None].expand_as(store.xm()))
    grad = torch.autograd.grad(B.estimator_stage_loss(store, targets, box, 1.0)[0], store.ent)[0]
    grad_v = B.Store(grad, store.edge).vm()
    assert grad_v[0, 1, 0] == -0.5
    assert torch.count_nonzero(grad_v) == 1


def test_simulator_rollout_uses_requested_force_and_removes_blocked_box(store):
    from physmem.models.v3.simulator import SimulatorStoreRollout
    from physmem.v3_chain_eval import repeat_batch, with_action

    r = next(row for row in store.rows(ks=(3,)) if store.L[row[0]] >= 2)
    b, _ = store.gather(r.unsqueeze(0))
    query = with_action(repeat_batch(b, 3), [3., 10., 10.], 0.2)
    state = B.init_store(query)
    blocked = torch.zeros_like(query.edge_mask)
    blocked[2, 1] = True
    sim = SimulatorStoreRollout()
    x, _, _, _, _, f = sim(state.pm(), state.xm()[..., 0], state.vm()[..., 0], query, None, blocked)
    assert torch.isfinite(x).all()
    assert not torch.allclose(x[0, 1], x[1, 1])
    assert torch.equal(x[2, 2], x[2, 2, :1].expand_as(x[2, 2]))
    assert not f[2, 1:].any()


def test_split_estimator_preserves_each_source_and_late_mask(store):
    from physmem.models.v3.simulator import SplitEstimatorSimulator

    state = B.build("arm_i_paired", d=32).eval()
    parameters = B.build("arm_i_paired", d=32).eval()
    model = SplitEstimatorSimulator(state, parameters).eval()
    b, _ = store.gather(store.rows(ks=(3,))[:1])
    ids = torch.zeros(1, C.N_ENT, B.ID_D)
    with torch.no_grad():
        kwargs = dict(passes=3, ids=ids, late_ev=b.ev_mask & (b.ev_age == 1), late_from=2)
        expected_state, _ = state.loop(b, **kwargs)
        expected_parameters, _ = parameters.loop(b, **kwargs)
        merged, _ = model.loop(b, **kwargs)
    for result, s, p in zip(merged, expected_state, expected_parameters, strict=True):
        torch.testing.assert_close(result.pm(), p.pm())
        torch.testing.assert_close(result.plv(), p.plv())
        torch.testing.assert_close(result.xm(), s.xm())
        torch.testing.assert_close(result.vm(), s.vm())
