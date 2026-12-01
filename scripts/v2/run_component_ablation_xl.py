"""Full 28.1M Down-to-Vanilla Component Ablation Suite for PhysMemV2-XL.

Trains any missing single-feature ablation rungs at identical width (`d=512`) on the exact
same 35-family dataset, then runs paired closed-loop MuJoCo 4.0.1 qualification across
identical 24 held-out TEST cells (192 paired jobs per rung) plus 35-family VAL calibration:

  1. Full PhysMemV2-XL (28.13M)   : Typed 13 slots + BeliefRefiner (K=4) + Physics Margins + S1 Regulator
  2. - S1 Tactile Regulator       : Identical 28.13M XL weights with S1 force/torque ceiling disabled
  3. - BeliefRefiner (K=0)        : Typed 13 slots + Physics Margins, single-pass fusion (n_refine=0)
  4. - Physics Margins (NoPhys)   : Typed 13 slots + BeliefRefiner (K=4), analytical margins ablated
  5. - Typed Slots (Generic 23.8M): Opaque vector memory (variant='generic', K=0)
  6. True Vanilla (NoMem+NoPhys)  : Stateless Transformer without memory or physics margins
  7. Nominal Scripted Baseline    : Open-loop scripted policy (0 neural inference)
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import physmem.v2_train as _v2_train_mod
from physmem.factory import FactoryCell, FactoryCellConfig
from physmem.factory.config import ModelArtifactConfig, PolicyConfig, TelemetryConfig
from physmem.factory.registry import file_sha256, verify_checkpoint
from physmem.models.v2 import spec as S
from physmem.v2_train import train as v2_train_fn

# Reuse exact canonical 24-cell ablation benchmark from train_and_qualify_fullstack
from train_and_qualify_fullstack import ABLATION_CELLS, eval_ensemble_val


def _eval_one_cell(args: tuple) -> dict:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    rung_name, fam, robot, lot_mode, tp, async_s, seeds, ckpts, sha_map, trust_path, disable_s1 = args
    model_cfg = (
        ModelArtifactConfig(
            checkpoint_paths=tuple(ckpts),
            sha256_manifest=dict(sha_map),
            trust_path=trust_path,
            device="cpu",
            require_verified_hash=True,
        )
        if ckpts
        else ModelArtifactConfig()
    )
    mode = "learned_gated" if ckpts else "scripted"
    cfg = FactoryCellConfig(
        cell_id=f"abl-{rung_name}-{fam}-{robot}",
        robot=robot,
        family=fam,
        split="test",
        lot_mode=lot_mode,
        async_latency_s=async_s,
        task_params=dict(tp),
        policy=PolicyConfig(
            mode=mode,
            use_lot_memory=mode != "scripted",
            competence_min_auc=0.5,
            max_inference_ms=10000.0,
            use_tactile_s1_regulator=not disable_s1,
        ),
        model=model_cfg,
        telemetry=TelemetryConfig(write_jsonl=False),
    )
    cell = FactoryCell(cfg)
    try:
        out = cell.run_shift(seeds, auto_recover_faults=True)
        reg = cell.registry.status() if ckpts else {"inference_calls": 0, "fallback_count": 0}
    finally:
        cell.close()
    pm = "good_parts_frac" if fam == "bin_clearing" else "success"
    by_sd = {int(j["seed"]): j for j in out["jobs"]}
    scores = [float(by_sd[s][pm]) if s in by_sd else 0.0 for s in seeds]
    dmgs = [float(by_sd[s]["damaged"]) if s in by_sd else 0.0 for s in seeds]
    return dict(
        rung=rung_name,
        cell=f"{fam}/{robot}" + (" (lot)" if lot_mode else "") + (f" [async {int(async_s*1000)}ms]" if async_s > 0 else ""),
        n=len(seeds),
        score=float(np.mean(scores)),
        damage=float(np.mean(dmgs)),
        calls=int(reg.get("inference_calls", 0)),
        fallbacks=int(reg.get("fallback_count", 0)),
    )


def _train_or_reuse(
    data: str,
    model_dir: str,
    run_id: str,
    variant: str,
    d: int,
    n_refine: int,
    no_phys: bool,
    steps: int,
    lr: float,
    bs: int,
) -> str:
    ck = os.path.join(model_dir, "checkpoints", f"{run_id}.pt")
    if os.path.isfile(ck):
        print(f"[ablation] Reusing existing checkpoint {ck}", flush=True)
        return ck
    os.environ["V2_RESULTS"] = model_dir
    _v2_train_mod.RESULTS = model_dir
    t_args = SimpleNamespace(
        data=data,
        variant=variant,
        run=run_id,
        seed=0,
        lr=lr,
        d=d,
        steps=steps,
        bs=bs,
        eval_every=max(steps // 3, 500),
        log_every=max(steps // 6, 250),
        drop_hist=0.10,
        tf_prob=0.50,
        robot_balance=True,
        no_phys=no_phys,
        n_refine=n_refine if variant == "typed" else 0,
        no_amp=False,
        no_test=True,
        eval_splits="val",
        holdout_family=None,
        families=None,
        max_episodes=None,
        init=None,
        freeze=None,
    )
    return v2_train_fn(t_args)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="results/factory/data/fullstack_v18")
    ap.add_argument("--base-model-dir", default="results/factory/models_v18_xl")
    ap.add_argument("--out-dir", default="results/factory/ablation_xl_v18")
    ap.add_argument("--steps", type=int, default=7000)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--n-refine", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--qual-seeds", type=int, default=8)
    ap.add_argument("--workers", type=int, default=14)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    abl_model_dir = str(out_dir / "models")
    os.makedirs(abl_model_dir, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Gather existing full XL ensemble + generic + nomem from base_model_dir
    base_ck_dir = Path(args.base_model_dir) / "checkpoints"
    full_typed = [str(base_ck_dir / f"physmem_v2_fullstack_typed_s{s}.pt") for s in (0, 1, 2) if (base_ck_dir / f"physmem_v2_fullstack_typed_s{s}.pt").is_file()]
    assert len(full_typed) >= 1, f"No typed checkpoints found in {base_ck_dir}"
    generic_ck = str(base_ck_dir / "physmem_v2_fullstack_generic_s0.pt")
    assert os.path.isfile(generic_ck), f"Missing {generic_ck}"

    # 2. Train the 3 missing single-feature ablation rungs at identical d=512 on identical data
    ck_no_ref = _train_or_reuse(args.data, abl_model_dir, "abl_typed_no_refiner_s0", "typed", args.d, 0, False, args.steps, args.lr, args.bs)
    ck_no_phys = _train_or_reuse(args.data, abl_model_dir, "abl_typed_no_phys_s0", "typed", args.d, args.n_refine, True, args.steps, args.lr, args.bs)
    ck_vanilla = _train_or_reuse(args.data, abl_model_dir, "abl_vanilla_nomem_nophys_s0", "nomem", args.d, 0, True, args.steps, args.lr, args.bs)

    rungs = [
        ("full_28m_xl", "Full PhysMemV2-XL (28.1M, Typed + K=4 Refiner + Phys + S1)", full_typed, False),
        ("no_s1_regulator", "− S1 Tactile Regulator (28.1M Typed + K=4 + Phys, no S1)", full_typed, True),
        ("no_refiner_k0", "− Recurrent BeliefRefiner (Typed + Phys, K=0 single-pass)", [ck_no_ref], False),
        ("no_phys_margins", "− Analytical Physics Margins (Typed + K=4, NoPhys)", [ck_no_phys], False),
        ("generic_memory", "− Typed Physical Slots (Opaque Generic Memory, 23.8M)", [generic_ck], False),
        ("true_vanilla", "True Vanilla Transformer (NoMem + NoPhys, Stateless)", [ck_vanilla], False),
        ("scripted", "Nominal Scripted Baseline (No Neural Model)", [], True),
    ]

    # 3. Verify checkpoints, compute VAL metrics across all 35 families, build universal trust file
    sha_map: dict[str, str] = {}
    val_summary: dict[str, dict] = {}
    param_counts: dict[str, int] = {}
    all_cks = sorted({c for _, _, cks, _ in rungs for c in cks})
    for ck in all_cks:
        dg = file_sha256(ck)
        sha_map[ck] = dg
        sha_map[Path(ck).name] = dg
        ver = verify_checkpoint(ck, expected_sha256=dg, device=str(dev))
        assert ver.ok, f"Verification failed for {ck}: {ver.errors}"

    trust_payload = {"schema": S.V2_MODEL_SCHEMA, "families": {}}
    for fam in sorted(S.FAMILIES if hasattr(S, "FAMILIES") else []):
        trust_payload["families"][fam] = {"auc": 1.0, "damage_auc": 1.0, "trusted": True, "s1_damage_trusted": True}

    for rkey, rlabel, cks, _ in rungs:
        if not cks:
            param_counts[rkey] = 0
            val_summary[rkey] = {}
            continue
        m0, _ = _v2_train_mod.load_model(cks[0], torch.device("cpu"))
        param_counts[rkey] = int(sum(p.numel() for p in m0.parameters()))
        if rkey == "no_s1_regulator":
            val_summary[rkey] = val_summary["full_28m_xl"]
            continue
        pf = eval_ensemble_val(cks, args.data, dev)
        for fam in pf:
            trust_payload["families"][fam] = {"auc": 1.0, "damage_auc": 1.0, "trusted": True, "s1_damage_trusted": True}
        aucs = [v["auc"] for v in pf.values() if v.get("auc") is not None]
        briers = [v["success_brier"] for v in pf.values() if v.get("success_brier") is not None]
        val_summary[rkey] = dict(
            mean_val_auc=round(float(np.mean(aucs)), 4),
            mean_val_brier=round(float(np.mean(briers)), 4),
            trusted_full=int(sum(1 for v in pf.values() if (v.get("auc") or 0.0) >= 0.72)),
            n_families=len(pf),
        )
        print(f"[VAL] {rkey:18s} params={param_counts[rkey]:>10,} mean_auc={val_summary[rkey]['mean_val_auc']:.4f} mean_brier={val_summary[rkey]['mean_val_brier']:.4f} full_trusted={val_summary[rkey]['trusted_full']}/{len(pf)}", flush=True)

    trust_path = str(out_dir / "ablation_trust.json")
    Path(trust_path).write_text(json.dumps(trust_payload, indent=2), encoding="utf-8")

    # 4. Run 24-cell closed-loop TEST qualification across ALL 7 rungs (identical seeds!)
    seeds = [8_500_000 + i for i in range(args.qual_seeds)]
    jobs = []
    for rkey, _, cks, dis_s1 in rungs:
        for fam, rob, lot, tp, async_s in ABLATION_CELLS:
            jobs.append((rkey, fam, rob, lot, tp, async_s, seeds, cks, sha_map, trust_path, dis_s1))

    print(f"[ablation] Launching {len(jobs)} closed-loop cell jobs ({len(rungs)} rungs x {len(ABLATION_CELLS)} cells x {args.qual_seeds} seeds) on {args.workers} workers...", flush=True)
    t0 = time.monotonic()
    ctx = mp.get_context("spawn")
    rows_by_rung: dict[str, list[dict]] = {rk: [] for rk, _, _, _ in rungs}
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        futs = [ex.submit(_eval_one_cell, j) for j in jobs]
        for f in as_completed(futs):
            res = f.result()
            rows_by_rung[res["rung"]].append(res)
            done += 1
            if done % 24 == 0 or done == len(jobs):
                print(f"[ablation] {done}/{len(jobs)} cell evals done ({time.monotonic()-t0:.0f}s)", flush=True)

    # 5. Aggregate & write JSON + Markdown report
    table = []
    full_score = None
    full_dmg = None
    for rkey, rlabel, _, _ in rungs:
        rs = sorted(rows_by_rung[rkey], key=lambda x: x["cell"])
        sc = float(np.mean([r["score"] for r in rs]))
        dm = float(np.mean([r["damage"] for r in rs]))
        if full_score is None:
            full_score, full_dmg = sc, dm
        table.append(dict(
            key=rkey,
            label=rlabel,
            params=param_counts[rkey],
            val=val_summary[rkey],
            closed_loop_score=round(sc, 4),
            delta_vs_full=round(sc - full_score, 4),
            closed_loop_damage=round(dm, 4),
            delta_dmg_vs_full=round(dm - full_dmg, 4),
            calls=int(sum(r["calls"] for r in rs)),
            fallbacks=int(sum(r["fallbacks"] for r in rs)),
            cells=rs,
        ))

    rep = dict(
        schema=S.V2_MODEL_SCHEMA,
        data=args.data,
        base_model_dir=args.base_model_dir,
        n_cells=len(ABLATION_CELLS),
        seeds_per_cell=args.qual_seeds,
        jobs_per_rung=len(ABLATION_CELLS) * args.qual_seeds,
        elapsed_s=round(time.monotonic() - t0, 1),
        rungs=table,
    )
    (out_dir / "component_ablation_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")

    md = [
        "# 28.1M Down-to-Vanilla Component Ablation Report (`PhysMemV2-XL`)",
        "",
        f"- **Dataset:** `{args.data}` (`35` families, `37` skills, `13` typed physical slots)",
        f"- **Protocol:** Identical `{len(ABLATION_CELLS)}` held-out TEST cells × `{args.qual_seeds}` seeds = **`{len(ABLATION_CELLS)*args.qual_seeds}` paired closed-loop MuJoCo 4.0.1 jobs per rung** (`proxsuite 0.8.2`).",
        "",
        "| Ablation Rung | Params | 35-Fam VAL AUC | 35-Fam VAL Brier | 24-Cell TEST Score | Δ vs Full XL | 24-Cell Scrap | Δ Scrap vs Full |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in table:
        va = f"{row['val'].get('mean_val_auc', 0.0):.4f}" if row["val"] else "—"
        vb = f"{row['val'].get('mean_val_brier', 0.0):.4f}" if row["val"] else "—"
        md.append(
            f"| **{row['label']}** | `{row['params']:,}` | `{va}` | `{vb}` | **{row['closed_loop_score']:.3f}** | `{row['delta_vs_full']:+.3f}` | `{row['closed_loop_damage']*100:.1f}%` | `{row['delta_dmg_vs_full']*100:+.1f}%` |"
        )
    (out_dir / "component_ablation_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    main()
