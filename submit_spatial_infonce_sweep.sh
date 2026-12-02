#!/bin/bash
# Usage (on the HPC, from ~/HGCAL): ./submit_spatial_infonce_sweep.sh
# Queues one spatial_transformer InfoNCE training job per entry in RUNS, each followed by
# its eval job. CLUE only supports up to 4 dimensions, so higher dims use agglomerative only.

set -euo pipefail

# epochs out_dim walltime
RUNS=(
    "200 4 10:00:00"
    "400 5 20:00:00"
    "600 6 30:00:00"
)

cd "$(dirname "$0")"
mkdir -p evals/data/logs trained_models/spatial_transformer

for run in "${RUNS[@]}"; do
    read -r epochs out_dim walltime <<< "$run"
    run_tag="${out_dim}dEmbedding${epochs}epoch"

    if [ "$out_dim" -gt 4 ]; then
        clusterings="agglomerative"
    else
        clusterings="clue agglomerative"
    fi

    train_job="$(qsub -N "train_$run_tag" -l walltime="$walltime" \
        -v EXPERIMENT=spatial_transformer,LOSS=infonce,EPOCHS="$epochs",OUT_DIM="$out_dim",RUN_TAG="$run_tag" \
        train_single.pbs)"
    eval_job="$(qsub -N "eval_$run_tag" -W depend=afterany:"$train_job" \
        -v EVAL_SET=spatial,LOSSES=infonce,CLUSTERINGS="$clusterings",RUN_TAG="$run_tag" \
        eval_job.pbs)"

    echo "$run_tag: training $train_job (walltime $walltime), eval $eval_job ($clusterings)"
done
