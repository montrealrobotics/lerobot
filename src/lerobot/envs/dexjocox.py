"""DexJoCo-X single-arm tasks as lerobot eval envs, each sub-env proxying a simulator in the benchmark's own venv.

The benchmark needs Python < 3.12 and numpy 1.26, so every sub-env runs `dexjocox_worker.py` under
$DEXJOCOX_SIM_PYTHON, with the benchmark checkout at $DEXJOCOX_REPO and Training v1 at $DEXJOCOX_DATA_ROOT, and exchanges normalized states and actions with it (see that file). Each task is its own suite, so in-loop eval
logs per-task success. Episode k of sub-env i in a batch reset with seed s plays the benchmark's test scene
`test_scene_seeds[task][s - seed_base]`, so every eval replays the same scenes.
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np

from lerobot.configs import FeatureType, PolicyFeature

from .configs import EnvConfig
from .dexjocox_worker import recv, send

WORKER = Path(__file__).with_name("dexjocox_worker.py")


class DexJoCoXEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(self, cfg: DexJoCoXEnvConfig, task: str):
        self.cfg, self.task = cfg, task
        self.observation_space = gym.spaces.Dict({
            "pixels": gym.spaces.Dict({
                cam: gym.spaces.Box(0, 255, (256, 256, 3), np.uint8) for cam in ("front", "wrist_right")
            }),
            "agent_pos": gym.spaces.Box(-np.inf, np.inf, (cfg.dims,), np.float32),
        })
        # Normalized labels may leave [-1, 1]; the worker's decoder applies the physical limits.
        self.action_space = gym.spaces.Box(-np.inf, np.inf, (cfg.dims,), np.float32)
        self.proc = subprocess.Popen(
            [os.environ["DEXJOCOX_SIM_PYTHON"], str(WORKER), "--repo", os.environ["DEXJOCOX_REPO"],
             "--data-root", os.environ["DEXJOCOX_DATA_ROOT"], "--task", task,
             "--hand", cfg.hand, "--dims", str(cfg.dims)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=os.environ | {"MUJOCO_GL": "egl"})
        info = self._call("info")
        self.scene_seeds = json.loads(Path(cfg.scene_seed_file).read_text())[task] if cfg.scene_seed_file else info["test_scene_seeds"]
        self.task_description = f"Embodiment: {cfg.hand}. {info['instruction']}"
        self._max_episode_steps = None
        self._obs = None
        self._done = False

    def _call(self, cmd, arg=None):
        send(self.proc.stdin, (cmd, arg))
        status, reply = recv(self.proc.stdout)
        if status != "ok":
            raise RuntimeError(f"dexjocox worker ({self.task}): {reply}")
        return reply

    def _format(self, raw):
        self._obs = {"pixels": {"front": raw["front"], "wrist_right": raw["wrist_right"]}, "agent_pos": raw["state"]}
        return self._obs

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # The vector env resets a finished sub-env without a seed while the others play on; keep it parked.
        if seed is None and self._obs is not None:
            return self._obs, {"is_success": False}
        index = (0 if seed is None else seed - self.cfg.seed_base) % len(self.scene_seeds)
        raw, self._max_episode_steps = self._call("reset", self.scene_seeds[index])
        self._done = False
        return self._format(raw), {"is_success": False, "scene_seed": self.scene_seeds[index]}

    def step(self, action):
        # A parked sub-env is still stepped while the others play on, but the simulator refuses steps once it ends.
        if self._done:
            return self._obs, 0.0, True, False, {"is_success": False}
        raw, success, terminated, truncated = self._call("step", np.asarray(action, np.float32))
        self._done = bool(success or terminated or truncated)
        return self._format(raw), float(success), bool(success or terminated), bool(truncated), {"is_success": success}

    def render(self):
        return self._obs["pixels"]["front"]

    def close(self):
        if self.proc.poll() is None:
            try:
                send(self.proc.stdin, ("close", None))
                self.proc.wait(timeout=30)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                self.proc.kill()


@EnvConfig.register_subclass("dexjocox")
@dataclass
class DexJoCoXEnvConfig(EnvConfig):
    tasks: tuple[str, ...] = ("hammer_nail", "pick_bucket", "single_hand_hanoi")
    hand: str = "allegro"
    dims: int = 22
    fps: int = 20
    seed_base: int = 0
    # JSON file {task: [scene seeds]} replacing the benchmark's test scenes, e.g. held-out demos' source seeds.
    scene_seed_file: str = ""

    def __post_init__(self) -> None:
        self.features = {
            "action": PolicyFeature(type=FeatureType.ACTION, shape=(self.dims,)),
            "agent_pos": PolicyFeature(type=FeatureType.STATE, shape=(self.dims,)),
            "pixels/front": PolicyFeature(type=FeatureType.VISUAL, shape=(256, 256, 3)),
            "pixels/wrist_right": PolicyFeature(type=FeatureType.VISUAL, shape=(256, 256, 3)),
        }
        self.features_map = {
            "action": "action",
            "agent_pos": "observation.state",
            "pixels/front": "observation.images.front",
            "pixels/wrist_right": "observation.images.wrist_right",
        }

    @property
    def gym_kwargs(self) -> dict:
        return {}

    def create_envs(self, n_envs: int, use_async_envs: bool = False) -> dict[str, dict[int, gym.vector.VectorEnv]]:
        # Workers are already separate processes, so a sync vector env is enough.
        from gymnasium.vector import AutoresetMode

        return {
            task: {0: gym.vector.SyncVectorEnv([lambda t=task: DexJoCoXEnv(self, t) for _ in range(n_envs)],
                                                autoreset_mode=AutoresetMode.SAME_STEP)}
            for task in self.tasks
        }
