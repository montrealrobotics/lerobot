"""Replay merged-dataset demos through the dexjocox sim worker: state at reset must match, replay must succeed.

    python examples/dexjocox/replay_check.py --dataset <merged dataset> --sim-python <py3.11> --repo <DexJoCo-X> \
        --data-root <training_v1> [--episodes 0 50 100]
"""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "lerobot" / "envs"))
from dexjocox_worker import recv, send  # noqa: E402


def call(proc, cmd, arg=None):
    send(proc.stdin, (cmd, arg))
    status, reply = recv(proc.stdout)
    if status != "ok":
        raise RuntimeError(reply)
    return reply


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--sim-python", required=True)
    p.add_argument("--repo", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--hand", default="allegro")
    p.add_argument("--episodes", type=int, nargs="+", default=[0, 50, 100])
    args = p.parse_args()
    meta = pd.read_parquet(args.dataset / "meta/episodes/chunk-000/file-000.parquet").set_index("episode_index")
    worker_py = Path(__file__).resolve().parents[2] / "src/lerobot/envs/dexjocox_worker.py"
    failures = 0
    for ep in args.episodes:
        row = meta.loc[ep]
        df = pd.read_parquet(args.dataset / f"data/chunk-000/episode_{ep:06d}.parquet")
        state, action = np.stack(df["observation.state"]), np.stack(df["action"])
        proc = subprocess.Popen(
            [args.sim_python, str(worker_py), "--repo", args.repo, "--data-root", args.data_root,
             "--task", row["source_task"], "--hand", args.hand, "--dims", str(state.shape[1])],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        obs, max_steps = call(proc, "reset", int(row["source_seed"]))
        state_err = float(np.abs(obs["state"] - state[0]).max())
        success, steps, drift = False, 0, {}
        for a in action:
            obs, success, terminated, truncated = call(proc, "step", a)
            steps += 1
            if steps < len(state):
                drift[steps] = float(np.abs(obs["state"] - state[steps]).max())
            if success or terminated or truncated:
                break
        marks = [t for t in (1, 5, 20, 50, 100, 200, 400, len(state) - 1) if t in drift]
        print("  state drift by step: " + ", ".join(f"{t}:{drift[t]:.1e}" for t in marks), flush=True)
        send(proc.stdin, ("close", None))
        proc.wait(timeout=60)
        ok = success and state_err < 1e-3
        failures += not ok
        print(f"episode {ep} {row['source_task']}: frame-0 state max err {state_err:.2e}, replay success {success} "
              f"after {steps}/{len(action)} steps (limit {max_steps}), images {obs['front'].shape} "
              f"{obs['wrist_right'].dtype} -> {'OK' if ok else 'FAIL'}", flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
