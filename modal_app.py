"""Run the training + eval sweep on Modal, mirroring train_job.pbs and eval_job.pbs.

One-off dataset upload:
    modal volume create hgcal-data
    modal volume put hgcal-data CLUEEEE/closeby_layer_clusters /closeby_layer_clusters

Launch (keeps running after the laptop disconnects):
    modal run --detach modal_app.py --epochs 80 --out-dim 4 --run-tag 4dEmbedding80epoch

Pull results into the same local layout as the HPC outputs:
    modal volume get hgcal-outputs trained_models/spatial_transformer/<tag> trained_models/spatial_transformer/
"""

import subprocess
import sys
from pathlib import Path

import modal

PROJECT_DIR = Path("/root/hgcal")
OUTPUTS_DIR = Path("/outputs")
OUTPUT_LINKS = ("trained_models", "runs", "evals/data")
MAX_CLUE_DIMENSIONS = 4
DAY_SECONDS = 24 * 60 * 60

EXPERIMENTS = {
    "spatial_transformer": (
        "spatial",
        "train.spatial_transformer.train",
        "evals.spatial_transformer.spatial_eval",
    ),
    "geo_transformer": (
        "geo",
        "train.geo_transformer.geo_train",
        "evals.geo_transformer.geo_transformer_eval",
    ),
}
LOSSES = ("infonce", "discriminative")

image = (
    modal.Image.debian_slim(python_version="3.13")
    .uv_sync(groups=["dev"])
    .add_local_dir(
        ".",
        str(PROJECT_DIR),
        ignore=[
            ".git",
            ".venv",
            "CLUEEEE",
            "trained_models",
            "runs",
            "evals/data",
            "**/__pycache__",
            "**/.DS_Store",
        ],
    )
)

data_volume = modal.Volume.from_name("hgcal-data")
outputs_volume = modal.Volume.from_name("hgcal-outputs", create_if_missing=True)
volumes = {
    str(PROJECT_DIR / "CLUEEEE"): data_volume,
    str(OUTPUTS_DIR): outputs_volume,
}

app = modal.App("hgcal", image=image)


def link_outputs() -> None:
    for relative_path in OUTPUT_LINKS:
        target = OUTPUTS_DIR / relative_path
        target.mkdir(parents=True, exist_ok=True)
        link = PROJECT_DIR / relative_path

        if not link.exists():
            link.symlink_to(target)


def run_module(module: str, *args: str) -> int:
    command = [sys.executable, "-m", module, *args]
    print("$", " ".join(command), flush=True)

    return subprocess.run(command, cwd=PROJECT_DIR, check=False).returncode


def latest_checkpoint(experiment: str, loss: str, run_tag: str) -> Path | None:
    prefix, _, _ = EXPERIMENTS[experiment]
    checkpoint_dir = OUTPUTS_DIR / "trained_models" / experiment / run_tag
    checkpoints = sorted(checkpoint_dir.glob(f"{prefix}_{loss}_*_best.pt"))

    return checkpoints[-1] if checkpoints else None


def evaluate_experiment(
    experiment: str,
    loss: str,
    run_tag: str,
    clusterings: list[str],
) -> int:

    _, _, eval_module = EXPERIMENTS[experiment]
    checkpoint = latest_checkpoint(experiment, loss, run_tag)

    if checkpoint is None:
        print(f"no checkpoint found for {experiment} {loss} (tag '{run_tag}')")

        return 1

    runs_dir = OUTPUTS_DIR / "evals" / "data" / f"{experiment}_runs" / run_tag
    runs_dir.mkdir(parents=True, exist_ok=True)
    project_checkpoint = PROJECT_DIR / checkpoint.relative_to(OUTPUTS_DIR)
    n_failed = 0

    for clustering in clusterings:
        command = [
            sys.executable,
            "-m",
            eval_module,
            "--checkpoint",
            str(project_checkpoint),
            "--clustering",
            clustering,
            "--run-tag",
            run_tag,
        ]
        print("$", " ".join(command), flush=True)
        result = subprocess.run(
            command,
            cwd=PROJECT_DIR,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        print(result.stdout, flush=True)
        log_path = runs_dir / f"eval_{checkpoint.stem}_{clustering}_modal.out"
        log_path.write_text(result.stdout)

        if result.returncode != 0:
            n_failed += 1

    return n_failed


@app.function(gpu="L40S", timeout=DAY_SECONDS, volumes=volumes)
def run_experiment(
    experiment: str,
    loss: str,
    epochs: int,
    out_dim: int,
    run_tag: str,
    clusterings: list[str],
) -> int:

    link_outputs()
    _, train_module, _ = EXPERIMENTS[experiment]
    train_exit_code = run_module(
        train_module,
        "--loss",
        loss,
        "--epochs",
        str(epochs),
        "--out-dim",
        str(out_dim),
        "--output-dir",
        f"trained_models/{experiment}",
        "--run-tag",
        run_tag,
    )
    outputs_volume.commit()

    n_eval_failures = evaluate_experiment(experiment, loss, run_tag, clusterings)
    outputs_volume.commit()

    return train_exit_code + n_eval_failures


@app.local_entrypoint()
def main(
    epochs: int = 50,
    out_dim: int = 3,
    run_tag: str = "",
    experiments: str = "spatial_transformer,geo_transformer",
    clusterings: str = "",
) -> None:

    clustering_list = clusterings.split(",") if clusterings else ["agglomerative"]

    if not clusterings and out_dim <= MAX_CLUE_DIMENSIONS:
        clustering_list = ["clue", "agglomerative"]

    calls = {}

    for experiment in experiments.split(","):
        for loss in LOSSES:
            calls[f"{experiment} {loss}"] = run_experiment.spawn(
                experiment, loss, epochs, out_dim, run_tag, clustering_list
            )

    print(f"submitted {len(calls)} runs, evaluating with {', '.join(clustering_list)}")

    results = modal.FunctionCall.gather(*calls.values())

    for name, n_failures in zip(calls, results, strict=True):
        print(f"{name}: {'ok' if n_failures == 0 else f'{n_failures} failures'}")
