import hashlib
import json
import math
import os
import tempfile

from pathlib import Path

import mlflow
import numpy as np
import torch

from tokenizers import Tokenizer

from config import GPTConfig, get_device
from model import GPT


# ==========================================
# Project configuration
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "processed_v4"

CHECKPOINTS = {
    "V4": ROOT / "checkpoints" / "best_model_v4.pt",

    "V5": ROOT / "checkpoints" / "v5" / "best_model_v5.pt"
}


# ==========================================
# MLflow configuration
# ==========================================

TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5001"
)

EXPERIMENT = "Mini-GPT-TinyStories"


# ==========================================
# Evaluation configuration
# ==========================================

SEED = 42
BATCH_SIZE = 16
BATCHES = 100
BLOCK = 256


PROMPTS = [
    "Once upon a time, there was a little girl",

    "One day, a dog named Max",

    "Lily was very sad because",

    "Tom had three apples. He gave one to his friend.",

    "There was a little robot named Likhon"
]


# ==========================================
# Calculate file fingerprint
# ==========================================

def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as stream:

        for chunk in iter(
            lambda: stream.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


# ==========================================
# Generate identical validation samples
# for both models
# ==========================================

def validation_windows(data):

    if len(data) <= BLOCK:

        raise ValueError(
            "Validation dataset is too small"
        )

    rng = np.random.default_rng(SEED)

    starts = rng.integers(
        0,
        len(data) - BLOCK,
        size=(BATCHES, BATCH_SIZE)
    )

    # Each sequence contains 256 input tokens
    # and their corresponding shifted targets.

    windows = data[
        starts[:, :, None] + np.arange(BLOCK + 1)
    ]

    return windows.astype(np.int64)


# ==========================================
# Evaluate model
# ==========================================

@torch.inference_mode()
def evaluate(model, windows, device):

    losses = []

    for batch in windows:

        tokens = torch.from_numpy(
            batch
        ).to(device)

        x = tokens[:, :-1]

        y = tokens[:, 1:]

        _, loss = model(x, y)

        losses.append(loss.item())

    mean = math.fsum(losses) / len(losses)

    if not math.isfinite(mean):

        raise ValueError(
            "Non-finite validation loss"
        )

    return mean


# ==========================================
# Generate sample stories
# ==========================================

@torch.inference_mode()
def sample(
    model,
    tokenizer,
    prompt,
    device,
    seed
):

    torch.manual_seed(seed)

    bos = tokenizer.token_to_id("<bos>")

    eos = tokenizer.token_to_id("<eos>")

    if bos is None or eos is None:

        raise ValueError(
            "Expected BPE tokenizer with "
            "<bos> and <eos> tokens"
        )

    ids = [
        bos,
        *tokenizer.encode(prompt).ids
    ]

    context = torch.tensor(
        [ids],
        dtype=torch.long,
        device=device
    )

    for _ in range(150):

        context = model.generate(
            context,
            max_new_tokens=1,
            temperature=0.8,
            top_k=40
        )

        if context[0, -1].item() == eos:
            break

    return tokenizer.decode(
        context[0].tolist(),
        skip_special_tokens=True
    )


# ==========================================
# Track model using MLflow
# ==========================================

def track(
    version,
    path,
    windows,
    tokenizer,
    data_hash,
    device
):

    print(
        f"\nEvaluating {version} on {device}...",
        flush=True
    )

    # --------------------------------------
    # Load checkpoint
    # --------------------------------------

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    config = GPTConfig(
        **checkpoint["config"]
    )

    saved_tokenizer = Tokenizer.from_str(
        checkpoint["tokenizer"]
    )

    # --------------------------------------
    # Validate tokenizer compatibility
    # --------------------------------------

    if (
        json.loads(saved_tokenizer.to_str())
        != json.loads(tokenizer.to_str())
    ):

        raise ValueError(
            f"{version} tokenizer differs from "
            "processed_v4/tokenizer.json"
        )

    if (
        config.block_size != BLOCK
        or config.vocab_size != tokenizer.get_vocab_size()
    ):

        raise ValueError(
            f"{version} has incompatible "
            "context or vocabulary size"
        )

    # --------------------------------------
    # Initialize model
    # --------------------------------------

    model = GPT(config)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(device)

    model.eval()

    parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    # --------------------------------------
    # Start MLflow run
    # --------------------------------------

    with mlflow.start_run(
        run_name=f"Mini-GPT-{version}"
    ) as run:

        print(f"MLflow Run ID: {run.info.run_id}")

        # ----------------------------------
        # Log metadata and tags
        # ----------------------------------

        mlflow.set_tags({
            "run_type": "checkpoint-evaluation",
            "framework": "PyTorch",
            "project": "Mini-GPT",
            "task": "Text Generation",
            "environment": "local"
        })

        # ----------------------------------
        # Log model hyperparameters
        # ----------------------------------

        mlflow.log_params({

            **checkpoint["config"],

            "model_version": version,

            "training_steps": checkpoint["step"],

            "parameters": parameters,

            "dataset": "TinyStories",

            "tokenizer": "Byte-Level BPE",

            "validation_sha256": data_hash,

            "checkpoint_sha256": sha256(path),

            "evaluation_device": device,

            "evaluation_seed": SEED,

            "evaluation_batches": BATCHES,

            "evaluation_batch_size": BATCH_SIZE,

            "temperature": 0.8,

            "top_k": 40,

            "max_new_tokens": 150
        })

        # ----------------------------------
        # Log additional training parameters
        # when available
        # ----------------------------------

        if "run_config" in checkpoint:

            mlflow.log_params({

                f"training_{key}": value

                for key, value
                in checkpoint["run_config"].items()
            })

        # ----------------------------------
        # Evaluate model performance
        # ----------------------------------

        print("Running model evaluation...")

        loss = evaluate(
            model,
            windows,
            device
        )

        perplexity = math.exp(loss)

        # ----------------------------------
        # Log evaluation metrics
        # ----------------------------------

        mlflow.log_metrics({

            "validation_loss": loss,

            "perplexity": perplexity,

            "evaluation_tokens": (
                windows.shape[0]
                * windows.shape[1]
                * BLOCK
            ),

            "checkpoint_validation_loss": float(
                checkpoint["val_loss"]
            ),

            "checkpoint_size_mb": (
                path.stat().st_size / 1e6
            )
        })

        print(f"Parameters: {parameters:,}")

        print(f"Training steps: {checkpoint['step']:,}")

        print(f"Validation loss: {loss:.4f}")

        print(f"Perplexity: {perplexity:.4f}")

        # ----------------------------------
        # Generate and save artifacts
        # ----------------------------------

        with tempfile.TemporaryDirectory() as temp:

            folder = Path(temp)

            # Save tokenizer

            tokenizer.save(
                str(folder / "tokenizer.json")
            )

            # Save model and training configs

            for key in ("config", "run_config"):

                if key in checkpoint:

                    (folder / f"{key}.json").write_text(
                        json.dumps(
                            checkpoint[key],
                            indent=2
                        ),
                        encoding="utf-8"
                    )

            # Create sample stories directory

            stories = folder / "samples"

            stories.mkdir()

            # Generate stories

            for i, prompt in enumerate(
                PROMPTS,
                start=1
            ):

                print(
                    f"Generating story "
                    f"{i}/{len(PROMPTS)}"
                )

                story = sample(
                    model,
                    tokenizer,
                    prompt,
                    device,
                    SEED + i
                )

                story_file = stories / f"story_{i}.txt"

                story_file.write_text(
                    f"Prompt: {prompt}\n\n"
                    f"Generated story:\n{story}\n",
                    encoding="utf-8"
                )

            # Upload generated artifacts

            mlflow.log_artifacts(temp)

        # ----------------------------------
        # Upload trained model checkpoint
        # ----------------------------------

        print("Uploading model checkpoint...")

        mlflow.log_artifact(
            str(path),
            artifact_path="checkpoints"
        )

        print(f"{version} successfully logged!")

    del model
    del checkpoint


# ==========================================
# Main execution
# ==========================================

def main():

    validation = DATA / "validation.bin"

    vocab = DATA / "tokenizer.json"

    # --------------------------------------
    # Verify required files
    # --------------------------------------

    required = [
        validation,
        vocab,
        *CHECKPOINTS.values()
    ]

    missing = [
        str(path)
        for path in required
        if not path.is_file()
    ]

    if missing:

        raise FileNotFoundError(
            "Missing required files:\n"
            + "\n".join(missing)
        )

    # --------------------------------------
    # Load tokenizer
    # --------------------------------------

    tokenizer = Tokenizer.from_file(
        str(vocab)
    )

    # --------------------------------------
    # Load validation data
    # --------------------------------------

    data = np.memmap(
        validation,
        mode="r",
        dtype=np.uint16
    )

    if int(data.max()) >= tokenizer.get_vocab_size():

        raise ValueError(
            "Validation data contains invalid token IDs"
        )

    # --------------------------------------
    # Prepare shared evaluation samples
    # --------------------------------------

    windows = validation_windows(data)

    data_hash = sha256(validation)

    device = get_device()

    print("===================================")
    print("Mini GPT - MLflow Experiment Tracking")
    print("===================================")

    print(f"Device: {device}")

    print(f"Validation tokens: {len(data):,}")

    print(f"Evaluation batches: {BATCHES}")

    print(f"Tracking URI: {TRACKING_URI}")

    print(f"Experiment: {EXPERIMENT}")

    # --------------------------------------
    # Connect to MLflow
    # --------------------------------------

    mlflow.set_tracking_uri(TRACKING_URI)

    mlflow.set_experiment(EXPERIMENT)

    # --------------------------------------
    # Track all model versions
    # --------------------------------------

    for version, path in CHECKPOINTS.items():

        track(
            version,
            path,
            windows,
            tokenizer,
            data_hash,
            device
        )

    print("\n===================================")
    print("Experiment tracking complete!")
    print("===================================")

    print(f"Open MLflow: {TRACKING_URI}")


if __name__ == "__main__":
    main()