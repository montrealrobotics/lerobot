"""One DexJoCo-X simulator in its own Python 3.11 process, driven over stdin/stdout by lerobot's dexjocox env.

    <sim python> dexjocox_worker.py --repo <DexJoCo-X checkout> --data-root <training_v1> --task T --hand H --dims D

The benchmark pins numpy 1.26 and Python < 3.12, so it cannot share the training venv. The worker owns the
official evaluation Runtime and Native200PolicyAdapter: it returns the policy's normalized `dims`-wide state and
decodes each normalized action in float64 exactly as the benchmark's pi0.5 server does. This file imports only
the standard library and numpy so the training side can reuse `send` and `recv`.
"""

import argparse
import os
import pickle
import struct
import sys

import numpy as np


def _encode(obj):
    if isinstance(obj, np.ndarray):
        return ("__nd__", obj.dtype.str, obj.shape, obj.tobytes())
    if isinstance(obj, dict):
        return {k: _encode(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_encode(v) for v in obj)
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def _decode(obj):
    if isinstance(obj, tuple) and len(obj) == 4 and obj[0] == "__nd__":
        return np.frombuffer(obj[3], dtype=np.dtype(obj[1])).reshape(obj[2]).copy()
    if isinstance(obj, dict):
        return {k: _decode(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_decode(v) for v in obj)
    return obj


# numpy pickles name numpy._core, which numpy 1.26 cannot import, so arrays cross as raw bytes.
def send(stream, obj) -> None:
    payload = pickle.dumps(_encode(obj), protocol=4)
    stream.write(struct.pack("<Q", len(payload)) + payload)
    stream.flush()


def recv(stream):
    header = stream.read(8)
    if len(header) < 8:
        raise EOFError("dexjocox worker stream closed")
    (size,) = struct.unpack("<Q", header)
    return _decode(pickle.loads(stream.read(size)))


class Worker:
    def __init__(self, repo, data_root, task, hand, dims):
        sys.path[:0] = [os.path.join(repo, "evaluation"), repo]
        from dataset.tools.adapters import load_training_stats
        from dataset.tools.policy_adapter import Native200PolicyAdapter
        from runtime import CONTRACTS, PROTOCOL, Runtime

        groups = load_training_stats(data_root, "lerobot_final_v3")
        self.adapter = Native200PolicyAdapter({f"{task}/{hand}": groups[f"{task}/{hand}"]})
        self.Runtime, self.protocol = Runtime, PROTOCOL
        self.instruction = CONTRACTS[f"{task}/{hand}"]["instruction"]
        self.task, self.hand, self.dims = task, hand, dims
        self.runtime = self.obs = None

    def reset(self, scene_seed):
        if self.runtime is not None:
            self.runtime.close()
        self.runtime = self.Runtime(self.task, self.hand, int(scene_seed), "arm40_v1", "native")
        return self.observe(), int(self.runtime.e.contract["max_episode_steps"])

    def observe(self):
        self.obs = self.runtime.observation()
        state, _ = self.adapter.state(self.obs)
        return {"state": state[: self.dims].astype(np.float32), "front": self.obs["base"],
                "wrist_right": self.obs["wrist_right"]}

    def step(self, action):
        labels = np.zeros((1, 200), np.float32)
        labels[0, : self.dims] = action
        command = self.adapter.actions(labels, self.obs)[0]
        success, terminated, truncated, _, _ = self.runtime.step(command)
        return self.observe(), success, terminated, truncated

    def info(self):
        return {"test_scene_seeds": [int(s) for s in self.protocol["test_scene_seeds"][self.task]],
                "instruction": self.instruction}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--hand", required=True)
    p.add_argument("--dims", type=int, required=True)
    args = p.parse_args()
    # The simulator and its libraries print to stdout; keep that stream for replies only.
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    inp = sys.stdin.buffer
    worker = Worker(args.repo, args.data_root, args.task, args.hand, args.dims)
    while True:
        try:
            cmd, arg = recv(inp)
        except EOFError:
            return
        try:
            if cmd == "reset":
                reply = worker.reset(arg)
            elif cmd == "step":
                reply = worker.step(arg)
            elif cmd == "info":
                reply = worker.info()
            elif cmd == "close":
                return
            else:
                raise ValueError(f"unknown command {cmd!r}")
            send(out, ("ok", reply))
        except Exception as error:  # the parent raises it with the worker's traceback text
            import traceback

            send(out, ("error", f"{type(error).__name__}: {error}\n{traceback.format_exc()}"))


if __name__ == "__main__":
    main()
