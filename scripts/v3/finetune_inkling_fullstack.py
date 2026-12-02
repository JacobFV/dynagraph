"""A100-cluster-ready 35-family Inkling-2-Mini System I/II fine-tuning & ablation trainer.

Directly answers whether explicit Typed Physical Memory + multi-pass looped recurrence works
INSIDE a real pretrained foundation model (`Inkling-2-Mini`) without relying on any standalone
28M model:

  - `--variant typed   --passes 3` : Full thesis arm (explicit 13 SI slots + 3-pass Inkling loop + physics margins)
  - `--variant typed   --passes 1` : Recurrence ablation (1-pass Inkling core)
  - `--variant typed   --no-phys`  : Physics-margin ablation inside Inkling
  - `--variant generic --passes 3` : Opaque memory ablation (unstructured latent memory inside Inkling)
  - `--variant nomem   --no-phys`  : True stateless vanilla Inkling baseline (LoRA + scene tokens only)
  - `--lora-mode always`           : Ungated LoRA control (measures System-II language drift vs gated bit-exactness)

Supports BOTH:
  1. Pure end-to-end training from scratch (`--from-scratch`, zero standalone PhysMemV2 checkpoint needed), AND
  2. Warm-start from a pretrained memory front-end (`--base-physmem <ckpt>`, optionally `--train-memory`).

A100 80 GB optimizations:
  - `--cache-core-layers` keeps looped core layers (6..17) dequantized in HBM2e (5-8x faster than GB10)
  - `--no-grad-ckpt` disables activation checkpointing when VRAM >= 80 GB
  - `--grad-accum K` scales effective batch size cleanly
  - TF32 matmul enabled automatically on Ampere+ GPUs
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from physmem.models.inkling_quant import load_inkling_quant
from physmem.models.sys12 import InklingSys1V2, Sys1Core, sys1_loss
from physmem.models.v2 import spec as S
from physmem.v2_train import _auc, fit_scalers, load_model, load_stores


@torch.no_grad()
def eval_val(model: InklingSys1V2, va_stores: dict, max_per_fam: int = 64, bs: int = 32) -> dict:
    model.eval()
    per_fam: dict[str, dict] = {}
    aucs, briers, dmg_aucs = [], [], []
    for fam, st in sorted(va_stores.items()):
        n = min(int(st.n), int(max_per_fam))
        ps_all, pd_all, ys_all, yd_all = [], [], [], []
        for i in range(0, n, bs):
            idx = torch.arange(i, min(i + bs, n), device=st.k.device)
            b, lab = st.gather(idx)
            out = model(b, family=fam)
            dec = model.decode(out)
            ps_all.append(dec["success"].float().cpu().numpy())
            pd_all.append(dec["p"][:, S.OUT_EVENTS.index("damage")].float().cpu().numpy())
            ys_all.append(lab.events[:, 0].float().cpu().numpy())
            yd_all.append(lab.events[:, S.OUT_EVENTS.index("damage")].float().cpu().numpy())
        ps = np.concatenate(ps_all)
        pd = np.concatenate(pd_all)
        ys = np.concatenate(ys_all)
        yd = np.concatenate(yd_all)
        s_auc = _auc(ps, ys)
        d_auc = _auc(pd, yd)
        brier = float(np.mean((ps - ys) ** 2))
        eff = float(s_auc) if np.isfinite(s_auc) else (float(d_auc) if np.isfinite(d_auc) else max(0.0, 1.0 - brier))
        aucs.append(eff)
        briers.append(brier)
        if np.isfinite(d_auc):
            dmg_aucs.append(float(d_auc))
        per_fam[fam] = dict(
            auc=round(eff, 4),
            damage_auc=None if not np.isfinite(d_auc) else round(float(d_auc), 4),
            brier=round(brier, 4),
            n=n,
        )
    return dict(
        mean_val_auc=round(float(np.mean(aucs)), 4),
        mean_val_brier=round(float(np.mean(briers)), 4),
        mean_dmg_auc=round(float(np.mean(dmg_aucs)), 4) if dmg_aucs else None,
        trusted_full=int(sum(1 for v in per_fam.values() if v["auc"] >= 0.72)),
        n_families=len(per_fam),
        per_fam=per_fam,
    )


def save_inkling_checkpoint(
    path: Path,
    model: InklingSys1V2,
    core: Sys1Core,
    *,
    step: int,
    args: argparse.Namespace,
    val_cur: dict,
    sys2_max_diff: float,
) -> None:
    non_core_sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if not k.startswith("core.")}
    tmp = path.with_suffix(".tmp.pt")
    torch.save(
        dict(
            step=int(step),
            schema=S.V2_MODEL_SCHEMA,
            variant=model.variant,
            phys=bool(model.phys),
            d=int(model.d),
            n_skills=int(model.n_skills),
            n_refine=int(getattr(model, "n_refine", 0)),
            passes=int(args.passes),
            lora_rank=int(args.lora_rank),
            lora_alpha=float(args.lora_alpha),
            lora_mode=str(args.lora_mode),
            train_memory=bool(model.train_memory),
            base_physmem=str(args.base_physmem or ""),
            model_state=non_core_sd,
            core_adapter=core.adapter_state(),
            val=val_cur,
            system2_max_abs_diff=float(sys2_max_diff),
            system2_bit_exact=bool(sys2_max_diff == 0.0),
        ),
        tmp,
    )
    tmp.replace(path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Inkling-2-Mini System I/II on 35-family physical memory tasks.")
    ap.add_argument("--inkling-path", default="ckpt/Inkling-2-Mini", help="Local path or HF repo dir for Inkling-2-Mini")
    ap.add_argument("--data", default="results/factory/data/fullstack_v18", help="35-family dataset directory")
    ap.add_argument("--out-dir", default="results/inkling_a100/typed_p3")
    ap.add_argument("--base-physmem", default="", help="Optional PhysMemV2 warm-start checkpoint (omit for --from-scratch)")
    ap.add_argument("--from-scratch", action="store_true", help="Train tactile encoder + typed slots jointly end-to-end with Inkling (no standalone checkpoint)")
    ap.add_argument("--train-memory", action="store_true", help="Unfreeze memory front-end even when --base-physmem is provided")
    ap.add_argument("--variant", choices=("typed", "generic", "nomem"), default="typed")
    ap.add_argument("--no-phys", action="store_true", help="Disable 48 analytical physics margins")
    ap.add_argument("--d", type=int, default=256, help="Memory/token embedding dimension (ignored if warm-starting from --base-physmem)")
    ap.add_argument("--n-refine", type=int, default=0, help="Extra front-end BeliefRefiner passes (0 = let Inkling's looped core refine beliefs)")
    ap.add_argument("--passes", type=int, default=3, help="Inkling native looped-core passes (1, 2, or 3)")
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--lora-mode", choices=("gated", "always"), default="gated")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=16, help="Micro-batch size per optimizer step")
    ap.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps (effective bs = bs * grad_accum)")
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--tf-prob", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--val-max-per-fam", type=int, default=64)
    ap.add_argument("--cache-core-layers", action="store_true", help="A100 80GB optimization: cache dequantized BF16 looped core layers (6..17) in HBM")
    ap.add_argument("--cache-all-layers", action="store_true", help="Cache all 24 MoE layers in HBM (requires >=80GB VRAM)")
    ap.add_argument("--no-grad-ckpt", action="store_true", help="A100 80GB optimization: disable gradient checkpointing for faster backward")
    ap.add_argument("--resume", default="", help="Resume from a saved InklingSys1V2 checkpoint")
    args = ap.parse_args()

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.monotonic()

    base_m = None
    d_model = int(args.d)
    if args.base_physmem and not args.from_scratch:
        print(f"[inkling-ft] Loading warm-start PhysMemV2 front-end: {args.base_physmem}", flush=True)
        base_m, base_cfg = load_model(args.base_physmem, dev)
        base_m.eval()
        d_model = int(base_cfg.get("d", d_model))
    else:
        print(f"[inkling-ft] Pure end-to-end Inkling-2-Mini mode (--from-scratch, variant={args.variant}, phys={not args.no_phys}, d={d_model})", flush=True)

    cache_layers: tuple[int, ...] = ()
    if args.cache_all_layers:
        cache_layers = tuple(range(24))
    elif args.cache_core_layers:
        cache_layers = tuple(range(6, 18))

    print(f"[inkling-ft] Loading Inkling-2-Mini from {args.inkling_path} (cache_layers={list(cache_layers)}, grad_ckpt={not args.no_grad_ckpt})", flush=True)
    _full, tm, tok, load_rep = load_inkling_quant(
        args.inkling_path,
        device=str(dev),
        cache_layers=cache_layers,
        keep_lm_head=False,
        log=print,
    )

    core = Sys1Core(
        tm,
        tok,
        d_mem=d_model,
        act_dim=len(S.SKILLS),
        n_readout=16,
        passes=int(args.passes),
        lora_rank=int(args.lora_rank),
        lora_alpha=float(args.lora_alpha),
        lora_mode=str(args.lora_mode),
        checkpoint_layers=not args.no_grad_ckpt,
        seed=int(args.seed),
        fast_experts=True,
    )
    model = InklingSys1V2(
        base=base_m,
        core=core,
        d=d_model,
        variant=args.variant,
        phys=not args.no_phys,
        n_skills=len(S.SKILLS),
        n_refine=int(args.n_refine),
        train_memory=bool(args.train_memory or args.from_scratch or base_m is None),
        device=dev,
    ).to(dev)

    tr = load_stores(args.data, "train", dev)
    va = load_stores(args.data, "val", dev)
    fams = sorted(tr.keys())
    if base_m is None:
        fit_scalers(model, tr)
    print(f"[inkling-ft] Loaded {len(fams)} families from {args.data} | variant={model.variant} phys={model.phys} passes={args.passes} train_memory={model.train_memory}", flush=True)

    start_step = 0
    if args.resume and Path(args.resume).is_file():
        ck = torch.load(args.resume, map_location=dev, weights_only=False)
        if "model_state" in ck:
            model.load_state_dict(ck["model_state"], strict=False)
        else:
            model.head.load_state_dict(ck["head_state"])
            model.type_emb.data.copy_(ck["type_emb"].to(dev))
            model.typed_tok.load_state_dict(ck["typed_tok"])
        core.load_adapter_state(ck["core_adapter"])
        start_step = int(ck.get("step", 0))
        print(f"[inkling-ft] Resumed from {args.resume} (start_step={start_step})", flush=True)

    # Bit-exact System-II probe BEFORE training
    probe_ids = torch.tensor(
        tok("Explain Hooke's law and Coulomb friction in two concise sentences.", add_special_tokens=False)["input_ids"][:24],
        device=dev,
    )[None]
    core.disarm()
    with torch.no_grad():
        sys2_before = tm(input_ids=probe_ids).last_hidden_state.clone()

    train_params = list(core.trainable_parameters()) + [
        p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("core.")
    ]
    n_trainable = sum(p.numel() for p in train_params)
    print(f"[inkling-ft] Trainable params: {n_trainable:,} (eff_bs={args.bs * args.grad_accum}, lr={args.lr})", flush=True)

    val_init = eval_val(model, va, max_per_fam=args.val_max_per_fam, bs=max(args.bs, 16))
    print(f"[inkling-ft] VAL init: auc={val_init['mean_val_auc']:.4f} brier={val_init['mean_val_brier']:.4f} trusted={val_init['trusted_full']}/{val_init['n_families']}", flush=True)

    opt = torch.optim.AdamW(train_params, lr=args.lr, weight_decay=args.weight_decay)

    def _lr_mult(step_idx: int) -> float:
        if step_idx < args.warmup_steps:
            return max(step_idx / max(args.warmup_steps, 1), 0.05)
        prog = (step_idx - args.warmup_steps) / max(args.steps - args.warmup_steps, 1)
        return 0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * min(max(prog, 0.0), 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)
    rng = np.random.default_rng(args.seed + start_step)
    history: list[dict] = []
    best_auc = float(val_init["mean_val_auc"])

    def _check_sys2() -> float:
        if args.lora_mode == "gated":
            core.disarm()
        else:
            from physmem.models.sys12 import set_lora_mode
            set_lora_mode(tm, "always", None)
        with torch.no_grad():
            sys2_after = tm(input_ids=probe_ids).last_hidden_state
            diff = float((sys2_before - sys2_after).abs().max().item())
        if args.lora_mode == "gated":
            assert diff == 0.0, f"System-II bit-exact check FAILED: max_abs_diff={diff}"
        return diff

    def _save_status(step: int, val_cur: dict, sys2_diff: float, ckpt_path: str | None = None) -> None:
        status = dict(
            backbone="Inkling-2-Mini (looped MoE core)",
            arm=f"inkling_{model.variant}_p{args.passes}" + ("_nophys" if not model.phys else "") + (f"_{args.lora_mode}" if args.lora_mode != "gated" else ""),
            variant=model.variant,
            phys=bool(model.phys),
            passes=int(args.passes),
            lora_rank=int(args.lora_rank),
            lora_mode=str(args.lora_mode),
            train_memory=bool(model.train_memory),
            from_scratch=bool(base_m is None),
            cache_layers=list(cache_layers),
            schema=S.V2_MODEL_SCHEMA,
            n_families=len(fams),
            n_skills=len(S.SKILLS),
            n_latents=S.N_LATENT,
            n_trainable_params=int(n_trainable),
            eff_batch_size=int(args.bs * args.grad_accum),
            step=int(step),
            total_steps=int(args.steps),
            elapsed_s=round(time.monotonic() - t0, 1),
            peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else 0.0,
            system2_max_abs_diff=float(sys2_diff),
            system2_bit_exact=bool(sys2_diff == 0.0),
            val_before=dict(mean_val_auc=val_init["mean_val_auc"], mean_val_brier=val_init["mean_val_brier"], trusted_full=val_init["trusted_full"]),
            val_latest=dict(mean_val_auc=val_cur["mean_val_auc"], mean_val_brier=val_cur["mean_val_brier"], trusted_full=val_cur["trusted_full"]),
            best_val_auc=round(best_auc, 4),
            recent_losses=history[-30:],
            checkpoint=ckpt_path,
            load_report=load_rep,
        )
        (out_dir / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")

    _save_status(start_step, val_init, 0.0)

    for st in range(start_step + 1, args.steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_ev = 0.0
        step_fam = ""
        valid_micro = 0
        for _ in range(max(args.grad_accum, 1)):
            fam = fams[int(rng.integers(0, len(fams)))]
            store = tr[fam]
            idx = torch.randint(0, int(store.n), (min(args.bs, int(store.n)),), device=dev)
            b, lab = store.gather(idx)
            loss, logs = sys1_loss(model, b, lab, family=fam, tf_prob=args.tf_prob)
            if not torch.isfinite(loss):
                continue
            (loss / max(args.grad_accum, 1)).backward()
            core.disarm()
            step_loss += logs["loss"]
            step_ev += logs["l_ev"]
            step_fam = fam
            valid_micro += 1
        if valid_micro == 0:
            print(f"[inkling-ft] WARN non-finite batch at step {st}, skipping", flush=True)
            continue
        torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        opt.step()
        sched.step()
        avg_loss = step_loss / valid_micro
        avg_ev = step_ev / valid_micro
        history.append(dict(step=st, fam=step_fam, loss=round(avg_loss, 4), l_ev=round(avg_ev, 4)))

        if st == start_step + 1 or st % 25 == 0 or st == args.steps:
            lr_now = opt.param_groups[0]["lr"]
            sps = (st - start_step) * args.bs * args.grad_accum / max(time.monotonic() - t0, 1e-3)
            print(
                f"[inkling-ft] step {st:5d}/{args.steps} lr={lr_now:.2e} fam={step_fam:26s} "
                f"loss={avg_loss:+.3f} l_ev={avg_ev:.3f} sps={sps:5.1f} elapsed={time.monotonic()-t0:.0f}s",
                flush=True,
            )

        if st % args.save_every == 0 or st == args.steps:
            val_cur = eval_val(model, va, max_per_fam=args.val_max_per_fam, bs=max(args.bs, 16))
            sys2_diff = _check_sys2()
            latest_ck = out_dir / "latest.pt"
            save_inkling_checkpoint(latest_ck, model, core, step=st, args=args, val_cur=val_cur, sys2_max_diff=sys2_diff)
            if val_cur["mean_val_auc"] >= best_auc:
                best_auc = float(val_cur["mean_val_auc"])
                save_inkling_checkpoint(out_dir / "best.pt", model, core, step=st, args=args, val_cur=val_cur, sys2_max_diff=sys2_diff)
            _save_status(st, val_cur, sys2_diff, str(latest_ck))
            print(
                f"[inkling-ft] SAVED step={st} | VAL auc={val_cur['mean_val_auc']:.4f} (best {best_auc:.4f}) "
                f"brier={val_cur['mean_val_brier']:.4f} trusted={val_cur['trusted_full']}/{val_cur['n_families']} "
                f"| sys2_max_diff={sys2_diff:.2e} bit_exact={sys2_diff == 0.0}",
                flush=True,
            )


if __name__ == "__main__":
    main()
