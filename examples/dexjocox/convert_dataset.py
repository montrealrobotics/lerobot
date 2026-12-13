"""Merge DexJoCo-X Training v1 prepared LeRobot views into one single-arm dataset for pi05.

    python examples/dexjocox/convert_dataset.py --data-root <training_v1> --hand allegro --out <dir>

Reads prepared/lerobot_final_v3/train/<task>/<hand> for the three single-arm tasks. Their labels are already
normalized (quantile_affine_v3) into a 200-wide layout whose right side starts at 0: six wrist dims, then the hand.
A single-arm hand only uses that prefix, so state and action keep their first `dims` coordinates; everything past
them is masked out in every frame (checked here). Videos are hard-linked, parquet is rewritten with new indices.
"""

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

TASKS = ("hammer_nail", "pick_bucket", "single_hand_hanoi")
CAMERAS = ("observation.images.front", "observation.images.wrist_right")


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def stats(x: np.ndarray) -> dict:
    q = np.quantile(x, [0.01, 0.10, 0.50, 0.90, 0.99], axis=0)
    return {
        "min": x.min(0).tolist(), "max": x.max(0).tolist(), "mean": x.mean(0).tolist(), "std": x.std(0).tolist(),
        "count": [len(x)], "q01": q[0].tolist(), "q10": q[1].tolist(), "q50": q[2].tolist(), "q90": q[3].tolist(),
        "q99": q[4].tolist(),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--hand", default="allegro")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(f"{args.out} exists; remove it first")

    episodes, data, task_names = [], {"observation.state": [], "action": []}, []
    info = dims = None
    for task_index, task in enumerate(TASKS):
        src = args.data_root / "prepared/lerobot_final_v3/train" / task / args.hand
        src_info = json.loads((src / "meta/info.json").read_text())
        assert src_info["pre_normalized"] and src_info["normalization_version"] == "quantile_affine_v3", src_info
        info = info or src_info
        meta = pd.read_parquet(src / "meta/episodes/chunk-000/file-000.parquet").sort_values("episode_index")
        task_names.append(meta["tasks"].iloc[0][0])
        for _, row in meta.iterrows():
            old, new = int(row["episode_index"]), len(episodes)
            df = pd.read_parquet(src / f"data/chunk-000/episode_{old:06d}.parquet")
            state_mask, action_mask = np.stack(df["observation.state_mask"]), np.stack(df["action.valid_mask"])
            active = np.flatnonzero(state_mask.any(0) | action_mask.any(0))
            dims = dims or int(active.max()) + 1
            assert (state_mask == state_mask[0]).all() and (action_mask == action_mask[0]).all()
            assert active.max() < dims and np.array_equal(active, np.arange(dims)), (task, old, active)
            start = sum(e["length"] for e in episodes)
            out = pd.DataFrame({
                "observation.state": list(np.stack(df["observation.state"])[:, :dims].astype(np.float32)),
                "action": list(np.stack(df["action"])[:, :dims].astype(np.float32)),
                "timestamp": df["timestamp"].astype(np.float32),
                "frame_index": df["frame_index"].astype(np.int64),
                "episode_index": np.int64(new),
                "index": np.arange(start, start + len(df), dtype=np.int64),
                "task_index": np.int64(task_index),
            })
            path = args.out / f"data/chunk-000/episode_{new:06d}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            out.to_parquet(path, index=False)
            for key in data:
                data[key].append(np.stack(out[key]))
            for cam in CAMERAS:
                link(src / f"videos/{cam}/chunk-000/episode_{old:06d}.mp4",
                     args.out / f"videos/{cam}/chunk-000/episode_{new:06d}.mp4")
            ep = {
                "episode_index": new, "tasks": [task_names[-1]], "length": len(df),
                "dataset_from_index": start, "dataset_to_index": start + len(df),
                "source_task": task, "source_episode": old, "source_scene": row["source_scene"],
                "source_seed": int(row["source_seed"]), "data/chunk_index": 0, "data/file_index": new,
            }
            for cam in CAMERAS:
                ep |= {f"videos/{cam}/chunk_index": 0, f"videos/{cam}/file_index": new,
                       f"videos/{cam}/from_timestamp": float(row[f"videos/{cam}/from_timestamp"]),
                       f"videos/{cam}/to_timestamp": float(row[f"videos/{cam}/to_timestamp"])}
            episodes.append(ep)

    (args.out / "meta/episodes/chunk-000").mkdir(parents=True)
    pd.DataFrame(episodes).to_parquet(args.out / "meta/episodes/chunk-000/file-000.parquet", index=False)
    pd.DataFrame({"task_index": range(len(task_names))}, index=pd.Index(task_names, name="task")).to_parquet(
        args.out / "meta/tasks.parquet")
    # Placeholder camera stats in [0, 1]: training overwrites mean/std with ImageNet's, and VISUAL normalization is
    # identity. They must be non-empty, since lerobot's stats loader drops empty dicts.
    image = {"min": [[[0.0]]] * 3, "max": [[[1.0]]] * 3, "mean": [[[0.485]], [[0.456]], [[0.406]]],
             "std": [[[0.229]], [[0.224]], [[0.225]]], "count": [len(np.concatenate(data["action"]))]}
    all_stats = {k: stats(np.concatenate(v)) for k, v in data.items()} | {cam: image for cam in CAMERAS}
    (args.out / "meta/stats.json").write_text(json.dumps(all_stats))
    features = {k: v for k, v in info["features"].items() if k not in ("observation.state_mask", "action.valid_mask")}
    for key in data:
        features[key] = {"dtype": "float32", "shape": [dims], "names": None}
    total = sum(e["length"] for e in episodes)
    info |= {"robot_type": args.hand, "total_episodes": len(episodes), "total_frames": total,
             "total_tasks": len(task_names), "splits": {"train": f"0:{len(episodes)}"}, "features": features,
             "source_tasks": list(TASKS), "source_dims": dims}
    (args.out / "meta/info.json").write_text(json.dumps(info, indent=2))
    print(f"wrote {args.out}: {len(episodes)} episodes, {total} frames, {dims} dims, tasks {task_names}")


if __name__ == "__main__":
    main()
