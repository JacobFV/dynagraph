"""Closed-loop MuJoCo 4.0.1 + Zero-Shot + System-II Language Preservation & Causal Slot-Edit Evaluator
for fine-tuned Inkling-2-Mini System I/II checkpoints.

Loads the Inkling-2-Mini backbone ONCE on GPU and evaluates multiple trained ablation arms
(e.g. typed_p3, typed_p1, typed_nophys, generic_p3, nomem_nophys) head-to-head on identical
held-out TEST seeds (8,500,000+), plus Nominal Scripted and Hand-Tuned Adaptive baselines.

Outputs:
  - <out-dir>/inkling_ablation_report.json
  - <out-dir>/inkling_ablation_report.md
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

# Allow importing canonical cell lists from scripts/v2/train_and_qualify_fullstack.py
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v2"))
from train_and_qualify_fullstack import ABLATION_CELLS, QUAL_CELLS, ZEROSHOT_ROBOT_CELLS  # noqa: E402

from physmem.factory import FactoryCell, FactoryCellConfig  # noqa: E402
from physmem.factory.config import ModelArtifactConfig, PolicyConfig, TelemetryConfig  # noqa: E402
from physmem.models.inkling_quant import load_inkling_quant  # noqa: E402
from physmem.models.sys12 import (  # noqa: E402
    InklingSys1V2,
    Sys1Core,
    parse_operator_physics_edit,
    set_lora_mode,
    sys1_planner,
)
from physmem.models.v2 import spec as S  # noqa: E402
from physmem.models.v2.tensorize import single_batch  # noqa: E402
from physmem.planner import PlannerConfig  # noqa: E402
from physmem.v2_train import load_model, load_stores  # noqa: E402

from finetune_inkling_fullstack import eval_val  # noqa: E402

QUICK_CELLS = [
    ("fixture_place", "probe", False, {}, 0.0),
    ("bin_clearing", "probe", True, {}, 0.0),
    ("pcb_ffc_zif", "g1_dex3_fixed", False, {}, 0.15),
    ("bimanual_cable_cinch", "g1_dex3_fixed", False, {}, 0.15),
    ("bimanual_membrane_drape", "g1_dex3_fixed", False, {}, 0.15),
    ("deformable_suture_tension", "g1_dex3_fixed", False, {}, 0.15),
    ("sub100nm_quantum_interfero", "probe", False, {}, 0.0),
    ("dual_arm_handover_assembly", "g1_dex3_fixed", False, {}, 0.15),
]

SYS2_LANGUAGE_PROBES = [
    "Explain Hooke's law and why brittle ceramics shatter under small elastic strain.",
    "What is the difference between static Coulomb friction and viscous damping?",
    "Write a concise Python function that computes the dot product of two 3D vectors.",
    "Summarize why lower-confidence-bound force limits prevent crushing fragile optics.",
    "Translate 'fragile optical assembly, handle gently' into Spanish.",
]


def _build_inkling_from_ckpt(ckpt_path: str, tm, tok, dev: torch.device) -> tuple[InklingSys1V2, Sys1Core, dict]:
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    variant = str(ck.get("variant", "typed"))
    phys = bool(ck.get("phys", True))
    d = int(ck.get("d", 256))
    n_skills = int(ck.get("n_skills", len(S.SKILLS)))
    n_refine = int(ck.get("n_refine", 0))
    passes = int(ck.get("passes", 1))
    lora_rank = int(ck.get("lora_rank", 8))
    lora_alpha = float(ck.get("lora_alpha", 32.0))
    lora_mode = str(ck.get("lora_mode", "gated"))

    base_m = None
    if "model_state" not in ck and ck.get("base_physmem") and Path(ck["base_physmem"]).is_file():
        base_m, _ = load_model(ck["base_physmem"], dev)
        base_m.eval()

    core = Sys1Core(
        tm,
        tok,
        d_mem=d,
        act_dim=n_skills,
        n_readout=16,
        passes=passes,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        lora_mode=lora_mode,
        checkpoint_layers=False,
        seed=0,
        fast_experts=True,
    )
    model = InklingSys1V2(
        base=base_m,
        core=core,
        d=d,
        variant=variant,
        phys=phys,
        n_skills=n_skills,
        n_refine=n_refine,
        train_memory=False,
        device=dev,
    ).to(dev)
    if "model_state" in ck:
        model.load_state_dict(ck["model_state"], strict=False)
    else:
        model.head.load_state_dict(ck["head_state"])
        model.type_emb.data.copy_(ck["type_emb"].to(dev))
        model.typed_tok.load_state_dict(ck["typed_tok"])
    core.load_adapter_state(ck["core_adapter"])
    model.eval()
    return model, core, ck


@torch.no_grad()
def eval_language_slot_steering(model: InklingSys1V2, va_stores: dict, dev: torch.device) -> dict:
    """Measure System-II operator language -> System-I physical-slot causal effect on predicted damage & success."""
    if model.variant != "typed":
        return dict(supported=False, reason=f"variant={model.variant} lacks typed SI physical slots")

    fragile_prompt = "Borosilicate wafer cartridge: fragile glass, max force 1.2 N and mass 150 g."
    rigid_prompt = "Solid machined steel block: crush limit 120 N and mass 2.5 kg."
    ed_frag = parse_operator_physics_edit(fragile_prompt)
    ed_rigid = parse_operator_physics_edit(rigid_prompt)

    fam = "fixture_place" if "fixture_place" in va_stores else sorted(va_stores.keys())[0]
    st = va_stores[fam]
    n = min(32, int(st.n))
    b, _ = st.gather(torch.arange(n, device=dev))
    b = model.norm_batch(b)

    def _run_with_edits(edits: dict[str, float]) -> tuple[float, float]:
        mu = torch.zeros(n, S.N_LATENT, device=dev)
        lv = torch.full((n, S.N_LATENT), -8.0, device=dev)
        mask = torch.zeros(n, S.N_LATENT, dtype=torch.bool, device=dev)
        for k, v in edits.items():
            idx = S.LATENT_INDEX[k]
            mu[:, idx] = float(S.latent_to_z(k, v))
            mask[:, idx] = True
        o = model(b, z_override=(mu, lv), z_mask_override=mask, family=fam)
        dec = model.decode(o)
        p_dmg = float(dec["p"][:, S.OUT_EVENTS.index("damage")].mean().item())
        p_succ = float(dec["success"].mean().item())
        return p_dmg, p_succ

    dmg_frag, succ_frag = _run_with_edits(ed_frag)
    dmg_rigid, succ_rigid = _run_with_edits(ed_rigid)
    return dict(
        supported=True,
        family=fam,
        n_samples=n,
        fragile_prompt=fragile_prompt,
        fragile_parsed_si=ed_frag,
        rigid_prompt=rigid_prompt,
        rigid_parsed_si=ed_rigid,
        p_damage_fragile=round(dmg_frag, 4),
        p_damage_rigid=round(dmg_rigid, 4),
        delta_p_damage=round(dmg_frag - dmg_rigid, 4),
        p_success_fragile=round(succ_frag, 4),
        p_success_rigid=round(succ_rigid, 4),
        delta_p_success=round(succ_frag - succ_rigid, 4),
    )


def eval_closed_loop_cells(
    arm_name: str,
    cells: list[tuple],
    seeds: list[int],
    *,
    mode: str,
    model: InklingSys1V2 | None = None,
    slot_override: dict[str, float] | None = None,
) -> dict:
    planner = sys1_planner(model, PlannerConfig(n_z=16, voi=False)) if model is not None else None
    if planner is not None and slot_override:
        planner.set_slot_override(slot_override)

    rows = []
    for fam, rob, lot_mode, tp, async_s in cells:
        if model is not None:
            model.family = fam
        cfg = FactoryCellConfig(
            cell_id=f"ink-{arm_name}-{fam}-{rob}",
            robot=rob,
            family=fam,
            split="test",
            lot_mode=lot_mode,
            async_latency_s=float(async_s),
            task_params=dict(tp),
            policy=PolicyConfig(
                mode=mode,
                use_lot_memory=mode != "scripted",
                competence_min_auc=0.5,
                max_inference_ms=10000.0,
            ),
            model=ModelArtifactConfig(),
            telemetry=TelemetryConfig(write_jsonl=False),
        )
        cell = FactoryCell(cfg)
        if planner is not None:
            cell.registry.planners = [planner]
            cell.registry.trust = {fam: True}
            cell.registry.damage_trust = {fam: True}
            planner._cache = None
        try:
            out = cell.run_shift(seeds, auto_recover_faults=True)
            calls = int(cell.registry.inference_calls)
            fb = int(cell.registry.fallback_count)
        finally:
            cell.close()
        pm = "good_parts_frac" if fam == "bin_clearing" else "success"
        by_sd = {int(j["seed"]): j for j in out["jobs"]}
        sc = float(np.mean([float(by_sd[s][pm]) if s in by_sd else 0.0 for s in seeds]))
        dm = float(np.mean([float(by_sd[s]["damaged"]) if s in by_sd else 0.0 for s in seeds]))
        tag = f"{fam}/{rob}" + (" (lot)" if lot_mode else "") + (f" [async {int(async_s*1000)}ms]" if async_s > 0 else "")
        rows.append(dict(cell=tag, family=fam, robot=rob, score=round(sc, 4), damage=round(dm, 4), calls=calls, fallbacks=fb))
        print(f"  [{arm_name:22s}] {tag:48s} score={sc:.3f} dmg={dm:.3f} calls={calls} fb={fb}", flush=True)

    return dict(
        mean_score=round(float(np.mean([r["score"] for r in rows])), 4),
        mean_damage=round(float(np.mean([r["damage"] for r in rows])), 4),
        total_calls=int(sum(r["calls"] for r in rows)),
        total_fallbacks=int(sum(r["fallbacks"] for r in rows)),
        cells=rows,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Closed-loop Inkling-2-Mini multi-arm ablation & System-II evaluator.")
    ap.add_argument("--inkling-path", default="ckpt/Inkling-2-Mini")
    ap.add_argument("--data", default="results/factory/data/fullstack_v18")
    ap.add_argument("--arms", nargs="+", required=True, help="List of name=path/to/best.pt pairs")
    ap.add_argument("--suite", choices=("quick", "ablation", "full"), default="ablation")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--include-zeroshot", action="store_true", help="Also run 6-cell zero-shot unseen-robot transfer")
    ap.add_argument("--cache-core-layers", action="store_true")
    ap.add_argument("--out-dir", default="results/inkling_a100/eval")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.monotonic()

    cells = QUICK_CELLS if args.suite == "quick" else (ABLATION_CELLS if args.suite == "ablation" else QUAL_CELLS)
    seeds = [8_500_000 + i for i in range(args.seeds)]

    cache_layers = tuple(range(6, 18)) if args.cache_core_layers else ()
    print(f"[inkling-eval] Loading Inkling-2-Mini ONCE from {args.inkling_path} (cache_layers={list(cache_layers)})", flush=True)
    _full, tm, tok, _rep = load_inkling_quant(
        args.inkling_path,
        device=str(dev),
        cache_layers=cache_layers,
        keep_lm_head=False,
        log=print,
    )

    # Record clean base System-II representations BEFORE attaching any adapter
    probe_tensors = [
        torch.tensor(tok(p, add_special_tokens=False)["input_ids"][:32], device=dev)[None]
        for p in SYS2_LANGUAGE_PROBES
    ]
    with torch.no_grad():
        base_sys2_states = [tm(input_ids=ids).last_hidden_state.clone() for ids in probe_tensors]

    va_stores = load_stores(args.data, "val", dev)

    # 1. Baselines (Scripted & Adaptive) on identical seeds
    print(f"[inkling-eval] Running scripted & adaptive baselines ({len(cells)} cells x {len(seeds)} seeds)...", flush=True)
    baselines = {
        "scripted": eval_closed_loop_cells("scripted", cells, seeds, mode="scripted"),
        "adaptive": eval_closed_loop_cells("adaptive", cells, seeds, mode="adaptive"),
    }
    zs_baselines = {}
    if args.include_zeroshot:
        zs_baselines = {
            "scripted": eval_closed_loop_cells("zs_scripted", ZEROSHOT_ROBOT_CELLS, seeds, mode="scripted"),
            "adaptive": eval_closed_loop_cells("zs_adaptive", ZEROSHOT_ROBOT_CELLS, seeds, mode="adaptive"),
        }

    # 2. Evaluate every Inkling-2-Mini arm head-to-head
    arm_results = []
    for spec_str in args.arms:
        name, ck_path = spec_str.split("=", 1)
        print(f"\n[inkling-eval] === Arm: {name} ({ck_path}) ===", flush=True)
        model, core, ck = _build_inkling_from_ckpt(ck_path, tm, tok, dev)

        # System-II language bit-exact check across all 5 probes
        if ck.get("lora_mode", "gated") == "gated":
            core.disarm()
        else:
            set_lora_mode(tm, "always", None)
        diffs = []
        with torch.no_grad():
            for ids, ref in zip(probe_tensors, base_sys2_states):
                cur = tm(input_ids=ids).last_hidden_state
                diffs.append(float((ref - cur).abs().max().item()))
        sys2_max_diff = max(diffs)

        val_res = eval_val(model, va_stores, max_per_fam=64, bs=32)
        lang_steer = eval_language_slot_steering(model, va_stores, dev)
        cl_res = eval_closed_loop_cells(name, cells, seeds, mode="learned_gated", model=model)
        zs_res = None
        if args.include_zeroshot:
            zs_res = eval_closed_loop_cells(f"zs_{name}", ZEROSHOT_ROBOT_CELLS, seeds, mode="learned_gated", model=model)

        arm_results.append(
            dict(
                name=name,
                checkpoint=ck_path,
                step=int(ck.get("step", 0)),
                variant=model.variant,
                phys=bool(model.phys),
                passes=int(ck.get("passes", 1)),
                lora_rank=int(ck.get("lora_rank", 8)),
                lora_mode=str(ck.get("lora_mode", "gated")),
                val=dict(
                    mean_val_auc=val_res["mean_val_auc"],
                    mean_val_brier=val_res["mean_val_brier"],
                    trusted_full=val_res["trusted_full"],
                    n_families=val_res["n_families"],
                ),
                system2_max_abs_diff=sys2_max_diff,
                system2_bit_exact=bool(sys2_max_diff == 0.0),
                language_slot_steering=lang_steer,
                closed_loop=cl_res,
                zeroshot_robots=zs_res,
            )
        )

    rep = dict(
        schema=S.V2_MODEL_SCHEMA,
        inkling_path=args.inkling_path,
        suite=args.suite,
        n_cells=len(cells),
        seeds_per_cell=len(seeds),
        jobs_per_arm=len(cells) * len(seeds),
        elapsed_s=round(time.monotonic() - t0, 1),
        baselines=baselines,
        zeroshot_baselines=zs_baselines,
        arms=arm_results,
    )
    (out_dir / "inkling_ablation_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")

    md = [
        "# Inkling-2-Mini System I/II Closed-Loop Physical-Memory Ablation Report",
        "",
        f"- **Suite:** `{args.suite}` (`{len(cells)}` held-out TEST cells × `{len(seeds)}` seeds = **`{len(cells)*len(seeds)}` paired jobs/arm**)",
        f"- **Baselines:** Scripted `{baselines['scripted']['mean_score']:.3f}` (`{baselines['scripted']['mean_damage']*100:.1f}%` scrap) · Hand-Tuned Adaptive `{baselines['adaptive']['mean_score']:.3f}` (`{baselines['adaptive']['mean_damage']*100:.1f}%` scrap)",
        "",
        "| Inkling-2-Mini Arm | Variant | Passes | 35-Fam VAL AUC | TEST Score | Scrap | Sys-II Bit-Exact | Lang→Slot ΔP(dmg) |",
        "|---|---|---:|---:|---:|---:|---|---:|",
    ]
    for a in arm_results:
        ls = a["language_slot_steering"]
        ls_str = f"`{ls['delta_p_damage']:+.3f}`" if ls.get("supported") else "N/A (no slots)"
        ex = "`True (0.0)`" if a["system2_bit_exact"] else f"`False ({a['system2_max_abs_diff']:.2e})`"
        md.append(
            f"| **{a['name']}** | `{a['variant']}` (`phys={a['phys']}`) | `{a['passes']}` | `{a['val']['mean_val_auc']:.4f}` | "
            f"**{a['closed_loop']['mean_score']:.3f}** | `{a['closed_loop']['mean_damage']*100:.1f}%` | {ex} | {ls_str} |"
        )
    if args.include_zeroshot:
        md += [
            "",
            "## Zero-Shot Unseen-Robot Transfer (`Panda`, `TidyBot`, `Z1`)",
            f"- Scripted `{zs_baselines['scripted']['mean_score']:.3f}` · Adaptive `{zs_baselines['adaptive']['mean_score']:.3f}`",
        ]
        for a in arm_results:
            z = a["zeroshot_robots"]
            md.append(f"- **{a['name']}**: **`{z['mean_score']:.3f}`** (`{z['mean_damage']*100:.1f}%` scrap, `Δ vs adp = {z['mean_score'] - zs_baselines['adaptive']['mean_score']:+.3f}`)")

    md_text = "\n".join(md) + "\n"
    (out_dir / "inkling_ablation_report.md").write_text(md_text, encoding="utf-8")
    print("\n" + md_text, flush=True)


if __name__ == "__main__":
    main()
