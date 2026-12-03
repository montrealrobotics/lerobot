#!/bin/bash
# Submit one DSRL run through dsrl_mila.sbatch for the step-0 and continual (coffee_lat -> lamp)
# experiments. Keeps the task invariants in dsrl_mila.sbatch and adds only what these runs need:
#   * the bank passed explicitly (the launcher's default lamp bank in Charlotte's scratch is the
#     invalid 09-27 rebuild); argparse keeps the last --placement_bank, so this one wins;
#   * this worktree's src on PYTHONPATH (all checkouts share one editable install);
#   * resources: 8 CPUs, L40S, 48G lamp / 64G coffee;
#   * wandb entity + tags, and a row in ~/scratch/claude_tmp/cl_exp/runs.tsv.
#
#   bash cl_submit.sh <job_name> <lamp|coffee_lat> <policy_path> <seed> <tags> [sbatch opts...] -- [trainer args...]
#
# tags: comma list for WANDB_TAGS (no spaces). Output dir: $SCRATCH/lerobot/outputs/dsrl/<job_name>/seed<seed>.
set -euo pipefail
NAME=${1:?job name}; TASK=${2:?lamp|coffee_lat}; POLICY=${3:?policy path}; SEED=${4:?seed}; TAGS=${5:?tags}
shift 5
SB=(); while [ $# -gt 0 ] && [ "$1" != "--" ]; do SB+=("$1"); shift; done; [ $# -gt 0 ] && shift

REPO=$(cd "$(dirname "$0")" && pwd)
SCRATCH=/network/scratch/c/cloutiec
SHARED=/network/projects/real-g-grp/dex_vla_checkpoints/placement_banks
case "$TASK" in
  lamp)       BANK=$SHARED/screwlightbulb_xarm6_seed1_pair/bank.json;        MD5=cf7019dd418f0340b87b6bab18a3382b; MEM=48G ;;
  coffee_lat) BANK=$SHARED/coffeepressbutton_pandadex_s1_lateral/bank.json;  MD5=98aa92b1e1a6583529899202e301ae56; MEM=64G ;;
  *) echo "task must be lamp or coffee_lat" >&2; exit 2 ;;
esac
got=$(md5sum "$BANK" | cut -d' ' -f1)
[ "$got" = "$MD5" ] || { echo "ABORT: $BANK md5 $got != $MD5" >&2; exit 1; }
[ -d "$POLICY" ] || [ "${CL_ALLOW_MISSING_POLICY:-0}" = 1 ] || { echo "ABORT: no policy dir $POLICY" >&2; exit 1; }
[ -d "$SCRATCH/lerobot/outputs/dsrl/$NAME" ] && { echo "ABORT: output dir for $NAME exists (would resume)" >&2; exit 1; }

# Exported here and passed with plain --export=ALL: sbatch --export=ALL,K=V splits on commas,
# which would cut WANDB_TAGS apart.
export LEROBOT_REPO=$REPO LEROBOT_SCRATCH=$SCRATCH PYTHONPATH=$REPO/src
export WANDB_ENTITY=chacloutier-4B WANDB_PROJECT=lerobot-dsrl WANDB_TAGS=$TAGS
# Submitting from inside an allocation (e.g. an interactive job) would leak its SLURM_* (CPU binding,
# job id) into the batch job through --export=ALL; strip them.
for v in $(env | grep -o "^SLURM_[A-Z_]*"); do unset "$v"; done
ID=$(cd "$REPO" && sbatch --parsable --job-name="$NAME" --partition=long --gres=gpu:l40s:1 --cpus-per-task=8 --mem=$MEM \
  --output="$SCRATCH/lerobot/slurm_logs/%x-%j.out" --export=ALL \
  "${SB[@]}" dsrl_mila.sbatch "$TASK" "$POLICY" "$SEED" --placement_bank "$BANK" "$@")
TSV=$SCRATCH/claude_tmp/cl_exp/runs.tsv
[ -f "$TSV" ] || printf "submitted\tjob_id\tjob_name\ttask\tseed\ttags\tpolicy\tbank\tbank_md5\textra_args\twandb_run\n" > "$TSV"
printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$(date +%F_%T)" "$ID" "$NAME" "$TASK" "$SEED" "$TAGS" "$POLICY" "$BANK" "$MD5" "$*" pending >> "$TSV"
echo "$ID $NAME"
