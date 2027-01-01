import mlflow

from mlflow.tracking import MlflowClient


# ==========================================
# MLflow configuration
# ==========================================

TRACKING_URI = "http://127.0.0.1:5001"

EXPERIMENT_NAME = "Mini-GPT-TinyStories"


mlflow.set_tracking_uri(TRACKING_URI)

client = MlflowClient()


# ==========================================
# Retrieve experiment
# ==========================================

experiment = client.get_experiment_by_name(
    EXPERIMENT_NAME
)

if experiment is None:
    raise ValueError("Experiment not found")


# ==========================================
# Retrieve completed runs
# ==========================================

runs = client.search_runs(
    experiment_ids=[experiment.experiment_id],
    filter_string="attributes.status = 'FINISHED'",
    order_by=["attributes.start_time DESC"]
)


# ==========================================
# Extract latest V4 and V5 runs
# ==========================================

models = {}

for run in runs:

    version = run.data.params.get("model_version")

    if version not in ("V4", "V5"):
        continue

    if version in models:
        continue

    models[version] = {

        "run_id": run.info.run_id,

        "validation_loss": run.data.metrics.get(
            "validation_loss"
        ),

        "perplexity": run.data.metrics.get(
            "perplexity"
        ),

        "checkpoint_size_mb": run.data.metrics.get(
            "checkpoint_size_mb"
        ),

        "training_steps": run.data.params.get(
            "training_steps"
        ),

        "parameters": run.data.params.get(
            "parameters"
        ),

        "dataset_hash": run.data.params.get(
            "validation_sha256"
        )
    }


# ==========================================
# Validate experiment availability
# ==========================================

if "V4" not in models or "V5" not in models:

    raise ValueError(
        "Both V4 and V5 completed runs are required"
    )


# ==========================================
# Print experiment results
# ==========================================

for version, model in models.items():

    print("\n===================================")

    print(f"Model: {version}")

    print("===================================")

    print(f"Run ID: {model['run_id']}")

    print(f"Parameters: {model['parameters']}")

    print(f"Training steps: {model['training_steps']}")

    print(
        f"Validation loss: "
        f"{model['validation_loss']:.4f}"
    )

    print(
        f"Perplexity: "
        f"{model['perplexity']:.4f}"
    )

    print(
        f"Checkpoint size: "
        f"{model['checkpoint_size_mb']:.2f} MB"
    )


# ==========================================
# Verify validation dataset
# ==========================================

v4 = models["V4"]

v5 = models["V5"]


if (
    not v4["dataset_hash"]
    or v4["dataset_hash"] != v5["dataset_hash"]
):

    raise ValueError(
        "Validation dataset fingerprints "
        "are missing or different"
    )


# ==========================================
# Calculate model improvements
# ==========================================

loss_improvement = (
    (v4["validation_loss"] - v5["validation_loss"])
    / v4["validation_loss"]
) * 100


perplexity_improvement = (
    (v4["perplexity"] - v5["perplexity"])
    / v4["perplexity"]
) * 100


# ==========================================
# Display comparison
# ==========================================

print("\n===================================")

print("Model Comparison: V4 vs V5")

print("===================================")

print(
    f"Validation loss improvement: "
    f"{loss_improvement:.2f}%"
)

print(
    f"Perplexity improvement: "
    f"{perplexity_improvement:.2f}%"
)


if loss_improvement > 0:

    print("\nV5 achieved lower validation loss.")

elif loss_improvement < 0:

    print("\nV4 achieved lower validation loss.")

else:

    print("\nBoth models achieved equal validation loss.")