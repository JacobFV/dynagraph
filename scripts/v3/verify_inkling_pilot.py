"""Saved-checkpoint engineering check on one fixed validation row."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from physmem.models.v3 import belief as B, chain as C
from physmem.v3_chain import load
from physmem.v3_chain_eval import repeat_batch, with_action

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("checkpoint", nargs="?", type=Path,
                    default=Path("results/v3/checkpoints/arm_i_inkling_pilot_s0.pt"))
ckpt = parser.parse_args().checkpoint
device = torch.device("cuda")
capacity = torch.cuda.get_device_properties(device).total_memory
torch.cuda.set_per_process_memory_fraction(min(1.0, 25 * 2**30 / capacity))
model, saved = load(ckpt, device)
batch, _ = B.ChainStore("data/v3_chain/val.npz", device, max_episodes=1).gather(
    torch.tensor([[0, C.N_WIN - 1]], device=device))
ids = torch.zeros((1, C.N_ENT, B.ID_D), device=device)
with torch.no_grad():
    states, _ = model.loop(batch, 2, ids)
    original = states[-1]
    means = original.means()
    means[0, 1, 0] += 0.67
    edited = B.Store.from_parts(means, original.lvs(), original.edge)
    query = with_action(repeat_batch(batch, 2), [4.0, 10.0], 0.2)
    rollout_ids = ids.expand(2, -1, -1)
    def predict(state):
        duplicated = B.Store(state.ent.expand(2, -1, -1), state.edge.expand(2, -1, -1))
        return model.write_future(duplicated, query, rollout_ids).xm()[:, 1, -1] * B.X_SC
    response = predict(original)
    changed = predict(edited)
    if not torch.isfinite(torch.stack([response, changed])).all():
        raise RuntimeError("Restored Inkling returned nonfinite action or edit predictions")
    if torch.equal(response, changed) or response[0] == response[1]:
        raise RuntimeError("Restored rollout ignored the edit or action")
with ckpt.open("rb") as handle:
    digest = hashlib.file_digest(handle, "sha256").hexdigest()
print(json.dumps(dict(restored=True, checkpoint_sha256=digest, force_grid_n=[4.0, 10.0],
                      factual_box_final_x_m=response.tolist(), edited_box_final_x_m=changed.tolist(),
                      pilot=saved["pilot"]), allow_nan=False))
