"""One training step and a language-isolation check on the pinned Inkling snapshot."""
import argparse
import json

import torch

from physmem.models.v3 import belief as B, chain as C


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inkling-path", required=True)
    parser.add_argument("--train", default="data/v3_chain/train.npz")
    args = parser.parse_args()
    torch.manual_seed(0)
    device = torch.device("cuda")
    total = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, 25 * 2**30 / total))
    model = B.build("arm_i_inkling", 32, inkling_path=args.inkling_path, device=device)
    language = torch.tensor([[2, 3, 4]], device=device)
    with torch.no_grad():
        before = model.tm(input_ids=language).last_hidden_state
    data = B.ChainStore(args.train, device, max_episodes=4)
    rows = data.rows(ks=(3,))[:1]
    batch, labels = data.gather(rows)
    cf = data.gather_cf(rows, batch, labels, 1.0)
    loss, metrics = B.arm_i_loss(model, batch, labels, passes=2, cf=cf)
    if not torch.isfinite(loss):
        raise RuntimeError("Nonfinite Inkling training loss")
    loss.backward()
    if not any(layer.B.grad is not None and torch.any(layer.B.grad != 0) for layer in model.lora):
        raise RuntimeError("No gradient reached Inkling loop LoRA")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    opt.step()
    with torch.no_grad():
        after = model.tm(input_ids=language).last_hidden_state
        torch.testing.assert_close(before, after, rtol=0, atol=0)
        ids = torch.zeros(len(rows), C.N_ENT, B.ID_D, device=device)
        stages = model(batch, passes=2, ids=ids)
        if torch.equal(stages[0].pm(), stages[1].pm()):
            raise RuntimeError("Second Inkling pass did not update the property store")
    print(json.dumps(dict(language_hidden_state_exact=True, loop_lora_gradient=True, passes=2,
                          peak_gib=torch.cuda.max_memory_allocated() / 2**30, **metrics), indent=2))


if __name__ == "__main__":
    main()
