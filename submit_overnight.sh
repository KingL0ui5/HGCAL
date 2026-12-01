#!/bin/bash
# Usage (on the HPC, from ~/HGCAL): [EPOCHS=100] [WALLTIME=14:00:00] [OUT_DIM=8] [RUN_TAG=4dEmbedding80epoch] ./submit_overnight.sh
# CLUE only supports up to 4 dimensions, so OUT_DIM > 4 evaluates with agglomerative only.

set -euo pipefail

EPOCHS="${EPOCHS:-50}"
WALLTIME="${WALLTIME:-08:00:00}"
OUT_DIM="${OUT_DIM:-3}"
RUN_TAG="${RUN_TAG:-}"

if [ "$OUT_DIM" -gt 4 ]; then
    CLUSTERINGS="${CLUSTERINGS:-agglomerative}"
else
    CLUSTERINGS="${CLUSTERINGS:-clue agglomerative}"
fi

cd "$(dirname "$0")"
mkdir -p evals/data/logs trained_models/spatial_transformer trained_models/geo_transformer

train_job="$(qsub -v EPOCHS="$EPOCHS",OUT_DIM="$OUT_DIM",RUN_TAG="$RUN_TAG" -l walltime="$WALLTIME" train_job.pbs)"
eval_job="$(qsub -W depend=afterany:"$train_job" -v EVAL_SET="${EVAL_SET:-all}",CLUSTERINGS="$CLUSTERINGS",RUN_TAG="$RUN_TAG" eval_job.pbs)"

echo "training: $train_job ($EPOCHS epochs, out dim $OUT_DIM, tag ${RUN_TAG:-none}, walltime $WALLTIME)"
echo "evals:    $eval_job (starts once every training run has finished)"
