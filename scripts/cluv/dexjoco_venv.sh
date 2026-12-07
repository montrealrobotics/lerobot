#!/bin/bash
# Build .venv-dexjoco in this checkout: the venv the DexJoCo DSRL jobs run in.
#
# DexJoCo needs mujoco 3.4.0, while robocasa asserts 3.2.6, so it cannot share .venv. This venv
# is the locked project (same torch/transformers/numpy as .venv) without the robocasa group, plus
# mujoco 3.4.0 and the dexjoco package from $DEXROBOT_DATA/dexjoco (Artur's reset-range-scale
# branch, which the DexJoCo SFT checkpoints were evaluated with; pushed with `cluv sync
# --sync-datasets`). Same recipe as dexjoco_env.sh on sft-dexjoco, but built once per checkout
# instead of per job.
#
# Needs internet: run it once per cluster on a login node after `cluv sync`, e.g.
#   cluv run nibi bash scripts/cluv/dexjoco_venv.sh
# On Mila, compute nodes have internet, so dsrl.sh also builds it on first use.
# Idempotent: rebuilds only when the lockfile, this script or the dexjoco commit changed.
set -euo pipefail

: "${SCRATCH:?SCRATCH is not set}"
DATA=${DEXROBOT_DATA:-$SCRATCH/dexrobot_data}
DEXJOCO=$DATA/dexjoco
VENV=$PWD/.venv-dexjoco
UV=$(command -v uv || echo ~/.local/bin/uv)

[ -f pyproject.toml ] && [ -f uv.lock ] || { echo "run from the project root" >&2; exit 2; }
[ -f "$DEXJOCO/pyproject.toml" ] || { echo "no dexjoco source at $DEXJOCO" >&2; exit 2; }

exec 9>.dexjoco_venv.lock
flock 9

dexjoco_rev=$(git -C "$DEXJOCO" rev-parse HEAD 2>/dev/null || stat -c %Y "$DEXJOCO/src")
stamp="$(sha1sum uv.lock "$0" | sha1sum | cut -c1-12)-$dexjoco_rev"
if [ -f "$VENV/.built" ] && [ "$(cat "$VENV/.built")" = "$stamp" ]; then
    echo "$VENV is up to date ($stamp)"
    exit 0
fi

echo "building $VENV ($stamp)"
rm -rf "$VENV"
# The locked project without the dexrobot group (robosuite, robocasa, mujoco 3.2.6), with the
# extras the dexrobot group pulls in for pi05.
UV_PROJECT_ENVIRONMENT=$VENV "$UV" sync --frozen --no-default-groups \
    --extra pi --extra peft --extra training --extra dataset
"$UV" pip install --python "$VENV/bin/python" \
    mujoco==3.4.0 "dm-robotics-transformations>=0.10.0" "tyro>=1.0.16"
# --no-deps: lerobot_env_dexjoco pins lerobot==0.6.1, which would replace this fork.
"$UV" pip install --python "$VENV/bin/python" --no-deps -e "$DEXJOCO"

"$VENV/bin/python" - <<'CHECK'
import mujoco, numpy, torch, lerobot
from dexjoco.envhub import TASKS
import importlib.util
assert mujoco.__version__ == "3.4.0", mujoco.__version__
assert importlib.util.find_spec("robocasa") is None, "robocasa leaked into the dexjoco venv"
print(f"mujoco {mujoco.__version__} | numpy {numpy.__version__} | torch {torch.__version__} | "
      f"lerobot {lerobot.__file__} | {len(TASKS)} dexjoco tasks")
CHECK
echo "$stamp" > "$VENV/.built"
echo "built $VENV"
