"""Fine-tune Inkling-2-Mini (System I/II looped core) on Dynagraph's 35-family PhysMemV2-XL typed features.

Attaches `Sys1Core` (position-gated LoRA + zero-init typed-memory cross-attention + `<sys1>`/`<sys2>` mode
tokens) directly onto the frozen `PhysMemV2-XL` (`28.13M`, `d=512`, `K=4` BeliefRefiner, `13` typed physical
slots, `37` skills) memory front-end, fine-tuning across all 35 multi-physics task families while asserting
bit-exact System-II language logit preservation (`rtol=0, atol=0`).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from physmem.models.inkling_quant import load_inkling_quant
from physmem.models.sys12 import InklingSys1V2, Sys1Core, sys1_loss
from physmem.models.v2 import spec as S
from physmem.v2_train import load_model, load_stores


def _auc(scores: np.ndarray, y: np.ndarray) -> float:
    y = y.astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


@torch.no_grad()
def eval_val(model: InklingSys1V2, val_stores: dict, max_per_fam: int = 32) -> dict:
    model.eval()
    aucs, briers = [], []
    per_fam = {}
    for fam, st in sorted(val_stores.items()):
        n = min(int(st.n), max_per_fam)
        idx = torch.arange(n, device=st.call.device)
        b, lab = st.gather(idx)
        out = model.decode(model(b, family=fam))
        ps = out["success"].float().cpu().numpy()
        ys = lab.events[:, 0].float().cpu().numpy()
        br = float(np.mean((ps - ys) ** 2))
        au = _auc(ps, ys)
        briers.append(br)
        if np.isfinite(au):
            aucs.append(au)
        per_fam[fam] = dict(brier=round(br, 4), auc=None if not np.isfinite(au) else round(au, 4))
    return dict(
        mean_val_auc=round(float(np.mean(aucs)), 4) if aucs else 0.0,
        mean_val_brier=round(float(np.mean(briers)), 4) if briers else 1.0,
        n_families=len(val_stores),
        per_fam=per_fam,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inkling-path", default="/home/brandonin/dynagraph/ckpt/Inkling-2-Mini")
    ap.add_argument("--base-physmem", default="results/factory/models_v18_xl/checkpoints/physmem_v2_fullstack_typed_s0.pt")
    ap.add_argument("--data", default="results/factory/data/fullstack_v18")
    ap.add_argument("--out-dir", default="results/inkling_fullstack")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--passes", type=int, default=1)
    ap.add_argument("--lora-rank", type=int, default=8)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--resume", default="", help="Optional step checkpoint to resume adapter/head weights from")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.monotonic()

    print(f"[inkling-ft] Loading frozen PhysMemV2-XL memory front-end: {args.base_physmem}", flush=True)
    base_m, base_cfg = load_model(args.base_physmem, dev)
    base_m.eval()

    print(f"[inkling-ft] Loading quantized Inkling-2-Mini from: {args.inkling_path}", flush=True)
    _full, tm, tok, _rep = load_inkling_quant(args.inkling_path, device=str(dev), keep_lm_head=False, log=print)

    d_model = int(base_cfg.get("d", 512))
    core = Sys1Core(
        tm,
        tok,
        d_mem=d_model,
        act_dim=len(S.SKILLS),
        n_readout=16,
        passes=int(args.passes),
        lora_rank=int(args.lora_rank),
        lora_mode="gated",
        checkpoint_layers=True,
        seed=0,
        fast_experts=True,
    )
    model = InklingSys1V2(base_m, core, d=d_model).to(dev)
    start_step = 0
    if args.resume and Path(args.resume).is_file():
        ck = torch.load(args.resume, map_location=dev, weights_only=False)
        core.load_adapter_state(ck["core_adapter"])
        model.head.load_state_dict(ck["head_state"])
        model.type_emb.data.copy_(ck["type_emb"].to(dev))
        model.typed_tok.load_state_dict(ck["typed_tok"])
        start_step = int(ck.get("step", 0))
        print(f"[inkling-ft] Resumed adapter+head from {args.resume} (start_step={start_step})", flush=True)

    # Bit-exact System-II preservation check BEFORE fine-tuning
    probe_ids = torch.tensor(tok("Explain Hooke's law in one sentence.", add_special_tokens=False)["input_ids"][:16], device=dev)[None]
    core.disarm()
    with torch.no_grad():
        sys2_before = tm(input_ids=probe_ids).last_hidden_state.clone()

    tr = load_stores(args.data, "train", dev)
    va = load_stores(args.data, "val", dev)
    fams = sorted(tr.keys())
    print(f"[inkling-ft] Loaded {len(fams)} families from {args.data}", flush=True)

    train_params = list(core.trainable_parameters()) + [
        p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("core.")
    ]
    n_trainable = sum(p.numel() for p in train_params)
    print(f"[inkling-ft] Trainable System-I adapter + head params: {n_trainable:,} (base Inkling frozen)", flush=True)

    val_before = eval_val(model, va, max_per_fam=16)
    print(f"[inkling-ft] VAL before: auc={val_before['mean_val_auc']:.4f} brier={val_before['mean_val_brier']:.4f}", flush=True)

    opt = torch.optim.AdamW(train_params, lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.steps, 1), eta_min=args.lr * 0.1)
    rng = np.random.default_rng(0)
    history = []

    def _save_status(step: int, val_cur: dict, sys2_exact: bool, ckpt_path: str | None = None):
        status = dict(
            backbone="Inkling-2-Mini (NVFP4 quantized looped core)",
            base_physmem=args.base_physmem,
            schema=S.V2_MODEL_SCHEMA,
            n_families=len(fams),
            n_skills=len(S.SKILLS),
            n_latents=S.N_LATENT,
            n_trainable_params=int(n_trainable),
            step=int(step),
            total_steps=int(args.steps),
            elapsed_s=round(time.monotonic() - t0, 1),
            peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else 0.0,
            system2_bit_exact=bool(sys2_exact),
            val_before=dict(mean_val_auc=val_before["mean_val_auc"], mean_val_brier=val_before["mean_val_brier"]),
            val_latest=dict(mean_val_auc=val_cur["mean_val_auc"], mean_val_brier=val_cur["mean_val_brier"]),
            recent_losses=history[-20:],
            checkpoint=ckpt_path,
        )
        (out_dir / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")

    _save_status(0, val_before, True)

    for st in range(start_step + 1, args.steps + 1):
        model.train()
        fam = fams[int(rng.integers(0, len(fams)))]
        store = tr[fam]
        idx = torch.randint(0, int(store.n), (min(args.bs, int(store.n)),), device=dev)
        b, lab = store.gather(idx)
        opt.zero_grad(set_to_none=True)
        loss, logs = sys1_loss(model, b, lab, family=fam, tf_prob=0.5)
        if not torch.isfinite(loss):
            print(f"[inkling-ft] WARN non-finite loss at step {st}, skipping", flush=True)
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        opt.step()
        sched.step()
        history.append(dict(step=st, fam=fam, loss=round(float(logs["loss"]), 4), l_ev=round(float(logs["l_ev"]), 4)))
        if st == 1 or st % 20 == 0 or st == args.steps:
            print(
                f"[inkling-ft] step {st}/{args.steps} fam={fam:26s} loss={logs['loss']:.3f} "
                f"l_ev={logs['l_ev']:.3f} elapsed={time.monotonic()-t0:.0f}s",
                flush=True,
            )
        if st % args.save_every == 0 or st == args.steps:
            val_cur = eval_val(model, va, max_per_fam=16)
            core.disarm()
            with torch.no_grad():
                sys2_after = tm(input_ids=probe_ids).last_hidden_state
                torch.testing.assert_close(sys2_before, sys2_after, rtol=0, atol=0)
            ck_path = out_dir / f"inkling_sys1_fullstack_step{st}.pt"
            tmp = ck_path.with_suffix(".tmp.pt")
            torch.save(
                dict(
                    step=st,
                    schema=S.V2_MODEL_SCHEMA,
                    d=d_model,
                    n_refine=int(getattr(base_m, "n_refine", 0)),
                    base_physmem=args.base_physmem,
                    core_adapter=core.adapter_state(),
                    head_state={k: v.detach().cpu() for k, v in model.head.state_dict().items()},
                    type_emb=model.type_emb.detach().cpu(),
                    typed_tok={k: v.detach().cpu() for k, v in model.typed_tok.state_dict().items()},
                    val=val_cur,
                    system2_bit_exact=True,
                ),
                tmp,
            )
            tmp.replace(ck_path)
            _save_status(st, val_cur, True, str(ck_path))
            print(
                f"[inkling-ft] SAVED {ck_path.name} | VAL auc={val_cur['mean_val_auc']:.4f} "
                f"brier={val_cur['mean_val_brier']:.4f} | System-II BIT-EXACT=True",
                flush=True,
            )


if __name__ == "__main__":
    main()
