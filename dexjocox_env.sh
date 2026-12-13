# DexJoCo-X eval simulator for a training job, sourced after dexjoco_env.sh. The benchmark pins Python < 3.12
# and numpy 1.26, so its simulator gets its own node-local venv; lerobot's dexjocox env starts one worker per
# eval sub-env under that Python (src/lerobot/envs/dexjocox.py).
#
# Every cluster keeps $SCRATCH/dexjoco-x-data: DexJoCo-X-public/ (the benchmark checkout), training_v1/ (at least
# prepared/*_train_stats.json and bundle/manifests, which the action decoder checks), and lerobot/ (the merged
# per-hand datasets from examples/dexjocox/convert_dataset.py).
DEXJOCOX=$SCRATCH/dexjoco-x-data
export DEXJOCOX_REPO=$DEXJOCOX/DexJoCo-X-public
export DEXJOCOX_DATA_ROOT=$DEXJOCOX/training_v1
export LEROBOT_DEXJOCOX_DATASETS=$DEXJOCOX/lerobot
sim_venv="${SLURM_TMPDIR:-/tmp}/dexjocox_sim_${SLURM_JOB_ID:-local}"

for attempt in 1 2 3 4 5; do
    ~/.local/bin/uv venv --quiet --python 3.11 "$sim_venv" \
        && ~/.local/bin/uv pip install --quiet --python "$sim_venv/bin/python" \
            -c "$DEXJOCOX_REPO/requirements/constraints-python311.txt" -e "$DEXJOCOX_REPO/simulator[benchmark]" \
        && "$sim_venv/bin/python" -c "import dexjoco, mujoco, numpy; assert numpy.__version__ == '1.26.4'" \
        && break
    [ "$attempt" = 5 ] && { echo "DexJoCo-X sim venv build failed 5 times" >&2; exit 1; }
    rm -rf "$sim_venv"
    sleep $((30 + RANDOM % 90))
done
export DEXJOCOX_SIM_PYTHON=$sim_venv/bin/python
