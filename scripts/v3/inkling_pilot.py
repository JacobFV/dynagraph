"""Bounded TRAIN/VAL engineering pilot on the pinned quantized Inkling checkpoint."""
import argparse
import json
from pathlib import Path
import time

import torch

from physmem.models.v3 import belief as B
from physmem.v3_chain import quick_eval


def run(args):
    start = time.monotonic()
    torch.manual_seed(0)
    device = torch.device("cuda")
    total = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, 25 * 2**30 / total))
    data = B.ChainStore(str(args.data / "train.npz"), device, max_episodes=128)
    val = B.ChainStore(str(args.data / "val.npz"), device, max_episodes=32)
    if not data.has_cf:
        raise ValueError("The pilot requires the registered TRAIN counterfactual archive")
    model = B.build("arm_i_inkling", 32, inkling_path=args.inkling_path, device=device)
    language = torch.tensor([[2, 3, 4]], device=device)
    with torch.no_grad():
        language_before = model.tm(input_ids=language).last_hidden_state
    before = quick_eval(model, val, passes=2, bs=1)
    print(json.dumps(dict(val_before=before)), flush=True)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=3e-4)
    rng = torch.Generator(device=device).manual_seed(0)
    rows = data.rows()
    for step in range(1, 65):
        selected = rows[torch.randint(len(rows), (1,), device=device, generator=rng)]
        batch, labels = data.gather(selected)
        edits = data.gather_cf(selected, batch, labels, 0.5, rng)
        optimizer.zero_grad(set_to_none=True)
        loss, metrics = B.arm_i_loss(model, batch, labels, passes=2, cf=edits, gen=rng, late_frac=0.2)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite Inkling pilot loss at step {step}")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 8 == 0:
            print(json.dumps(dict(step=step, grad_norm=float(norm), **metrics)), flush=True)
    after = quick_eval(model, val, passes=2, bs=1)
    with torch.no_grad():
        language_after = model.tm(input_ids=language).last_hidden_state
        torch.testing.assert_close(language_before, language_after, rtol=0, atol=0)
    report = dict(val_before=before, val_after=after, language_state_exact=True, gradients_finite=True,
                  elapsed_s=time.monotonic() - start, peak_gib=torch.cuda.max_memory_allocated() / 2**30)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pending = args.out.with_suffix(".tmp.pt")
    torch.save(dict(kind=model.kind, d=32, state=model.adapter_state(),
                    cfg=dict(inkling_path=args.inkling_path, seed=0), pilot=report), pending)
    pending.replace(args.out)
    print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inkling-path", required=True)
    parser.add_argument("--data", type=Path, default=Path("data/v3_chain"))
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
