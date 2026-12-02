# Experiment layout

Each experiment is its own folder, and the same name is used across `train/`, `evals/`
and the downloaded HPC outputs. Keep outputs from different experiments separate.

| Experiment | Training code | Eval code | Local eval outputs |
| --- | --- | --- | --- |
| `geo_transformer` | `train/geo_transformer/` | `evals/geo_transformer/` | `evals/data/geo_transformer_runs/` |
| `spatial_transformer` | `train/spatial_transformer/` | `evals/spatial_transformer/` | `evals/data/spatial_transformer_runs/` |

- `spatial_transformer`: `models/spatial_transformer.py`, an encoder with a linear projection to
  a 3-dim latent space (`--out-dim`), trained directly with infonce or discriminative loss. No
  classifier head.
- `geo_transformer`: geometry-biased attention model with a 3-dim output.

Within an experiment, runs differ by loss function (e.g. infonce, discriminative), which is encoded in the checkpoint/output filenames.

## Files pulled from the HPC

The HPC host is `ll3023@login.cx3.hpc.imperial.ac.uk`, project dir `~/HGCAL`
(capital letters). Job scripts write relative to the dir `qsub` was run from.

- Eval outputs (`eval_*.out`, `*_metrics.json`, `*_by_multiplicity.png`, `*_roc.png`) go in
  the matching experiment folder under `evals/data/`: files named
  `geo_transformer_*` or `eval_geo_*` go to `geo_transformer_runs/`; files named
  `spatial_transformer_*` or `eval_spatial_*` go to `spatial_transformer_runs/`.
- Model checkpoints and configs (`*_best.pt`, `*_last.pt`, `*_config.json`) go in the matching
  experiment folder: `trained_models/spatial_transformer/` for `spatial_*` and
  `trained_models/geo_transformer/` for `geo_*`. Training writes them there by default.
- Runs submitted with `RUN_TAG=<tag>` write into a `<tag>/` subfolder of each of these
  folders (and of `trained_models/training_output/` and `runs/`). Keep that subfolder locally.
- Only pull what is new: `rsync -avz --ignore-existing` against the destination folder.

## Running on Modal: keep it as cheap as possible

Modal bills per second for every container, mostly for the GPU, and the user pays for it
out of pocket. The HPC is free, so use it by default and only use Modal when the user asks.
When Modal is used, minimise cost:

- Use the cheapest GPU that fits. These models are small (~1M params), so default to `L4`
  (or `T4`), not `L40S`/`A100`/`H100`. Only go bigger if the user asks or a cheap GPU is
  shown to be the bottleneck.
- Don't run more containers than needed. Only launch the experiments/losses the user asked
  for (`--experiments`), and smoke-test with 1 epoch on one experiment before a full sweep.
- Before launching anything that will run for more than a few minutes, tell the user the
  estimated cost (GPU $/hr × containers × hours) and get their go-ahead.
- Don't leave idle GPUs running: evals run in the training container straight after training,
  don't keep a GPU container waiting on another, and stop apps that are no longer needed
  (`modal app stop <app-id>`).
- Keep epoch counts as low as the question allows; check whether validation loss/ROC AUC has
  plateaued before suggesting long runs.
