"""Render the first discordant episode in each significant round-6 typed-vs-ACT cell.

Run from the round-6 artifact directory with EXPECT_ENV=envs-r7.1, the frozen
overlay in PYTHONPATH, and MUJOCO_GL=egl. Outputs are diagnostics with the
original table, task order and recorded outcome kept as the source of truth.
"""
import argparse
import json
from pathlib import Path
import subprocess

import torch

import il_eval
from paired_videos import EV, StripRecorder
from r9_eval import residual
from physmem.envs import make_env
from physmem.envs.splits import make_tasks
from physmem.models.v2.harness import run_episode
from physmem.models.v2.env_adapter import EnvAdapter
from physmem.models.v2.imitation.data import env_version


def read_json(path):
    return json.loads(Path(path).read_text())


def select_episode(cell_path, act_path, comparison):
    cell, act = read_json(cell_path), read_json(act_path)
    typed = cell["episodes"]["typed_full"]
    imitation = act["episodes"]
    if cell["env_version"] != "envs-r7.1" or act["env_version"] != cell["env_version"]:
        raise ValueError("Replay requires matching envs-r7.1 episodes")
    if [e["seed"] for e in typed] != [e["seed"] for e in imitation]:
        raise ValueError("Round-6 replay episodes are not paired")
    if not comparison or comparison[1] <= 0:
        raise ValueError("The pre-registered P2 comparison did not show a significant win")
    index = next(i for i, (t, a) in enumerate(zip(typed, imitation))
                 if t["success_in_budget"] and not (a["success"] and a["cycle_t"] <= a["budget"]))
    tasks = make_tasks(cell["family"], cell["split"], len(typed), cell["robot"], base_seed=cell["base_seed"])
    if tasks[index].seed != typed[index]["seed"]:
        raise ValueError("Frozen task seeds differ from the recorded seeds")
    return tasks[index], index


def attach_recorder(env, task, path, policy):
    info = dict(robot=task.robot, family=task.family, split=task.split, seed=task.seed)
    recorder = StripRecorder(env, str(path), info, EV.SPEED.get(task.family, 2))
    recorder.policy_label = policy
    recorder.show_effort = False
    original = env.post_physics

    def post(stop=None):
        ret = original(stop)
        recorder.tick()
        return ret

    env.post_physics = post
    return recorder


def render(task, index, planner, act, meta, output):
    stem = f"{task.family}__{task.robot}__s{task.seed}"
    typed_path = output / f".{stem}_typed.mp4"
    act_path = output / f".{stem}_act.mp4"

    class RecordedAdapter(EnvAdapter):
        def reset(self, spec):
            ret = super().reset(spec)
            self.rec = attach_recorder(self.env, task, typed_path, "Typed memory, full data")
            return ret

    ad = RecordedAdapter(make_env(task.family))
    t = run_episode(ad, task, "planner", planner, rng_seed=index)
    typed_ok = t["success"] and t["sim_t"] <= ad.env.time_budget()
    ad.rec.status = "SUCCESS" if typed_ok else "FAIL"
    ad.rec.close()

    recorder = None

    def capture(env):
        nonlocal recorder
        recorder = attach_recorder(env, task, act_path, "ACT imitation")
        recorder.skill = "Continuous control"

    a = il_eval.evaluate_episode(task, act, meta, 0.1, il_eval.fallback_budget(meta, task.family, task.robot), capture)
    act_ok = a["success"] and a["cycle_t"] <= a["budget"]
    recorder.status = "SUCCESS" if act_ok else "FAIL"
    recorder.close()
    if a["err"] is not None or not typed_ok or act_ok:
        raise RuntimeError(f"Replay did not reproduce the recorded outcome for {stem}: {t} / {a}")
    out = output / f"{stem}.mp4"
    duration = max(recorder.n_frames, ad.rec.n_frames) / EV.FPS
    subprocess.run([
        EV.FFMPEG, "-y", "-loglevel", "error", "-i", str(typed_path), "-i", str(act_path),
        "-filter_complex_threads", "1", "-filter_complex",
        "[0:v]tpad=stop_mode=clone:stop_duration=120[a];"
        "[1:v]tpad=stop_mode=clone:stop_duration=120[b];[a][b]hstack",
        "-t", str(duration), "-c:v", "libx264", "-threads", "2", "-crf", "22",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out),
    ], check=True)
    for path in (typed_path, act_path):
        path.unlink()
    result = dict(family=task.family, robot=task.robot, seed=task.seed, split=task.split,
                  task_index=index, typed_success_in_budget=bool(typed_ok), act_success_in_budget=bool(act_ok),
                  typed_sim_t=t["sim_t"], act_sim_t=a["sim_t"], video=out.name)
    out.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell", action="append", help="family:robot, defaults to all significant P2 cells")
    parser.add_argument("--output", type=Path, default=Path("results/v2/videos_r9"))
    args = parser.parse_args()
    if env_version() != "envs-r7.1":
        raise SystemExit("The round-6 replay needs envs-r7.1")
    torch.set_num_threads(1)
    base = Path("results/v2/closed_loop")
    summary = read_json(base / "robot_table_r9.json")
    cells = args.cell or [f"{f}:{r}" for key, value in summary.items()
                         for f, r, policy in [key.split("|")]
                         if policy == "typed_full" and value["d_act"] and value["d_act"][1] > 0]
    il_run = "r9t_h10v_50k"
    model, meta = il_eval.load_policy(il_run)
    planner = residual("typed_full", "r9")
    args.output.mkdir(parents=True, exist_ok=True)
    for spec in cells:
        family, robot = spec.split(":")
        act_file = Path(f"results/v2_il/test/il_{il_run}_m0.1__{family}__{robot}__test.json")
        comparison = summary[f"{family}|{robot}|typed_full"]["d_act"]
        task, index = select_episode(base / f"v2_r9_{family}_{robot}.json", act_file, comparison)
        stem = args.output / f"{family}__{robot}__s{task.seed}"
        if not (stem.with_suffix(".mp4").is_file() and stem.with_suffix(".json").is_file()):
            render(task, index, planner, model, meta, args.output)


if __name__ == "__main__":
    main()
