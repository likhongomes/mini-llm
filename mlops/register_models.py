from pathlib import Path
from importlib.metadata import version

import mlflow
import pandas as pd

from mlflow.tracking import MlflowClient
from mlflow.models import infer_signature


# ==========================================
# Configuration
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

TRACKING_URI = "http://127.0.0.1:5001"

EXPERIMENT_NAME = "Mini-GPT-TinyStories"

REGISTERED_MODEL_NAME = "Mini-GPT"


# Your existing evaluation run IDs
SOURCE_RUNS = {
    "V4": "041cd14bf9e04af9b961a996a1e148fd",
    "V5": "8fdab1168f26445691ed331ed7f97f5b"
}


# ==========================================
# Initialize MLflow
# ==========================================

mlflow.set_tracking_uri(TRACKING_URI)

mlflow.set_registry_uri(TRACKING_URI)

mlflow.set_experiment(EXPERIMENT_NAME)

client = MlflowClient()


# ==========================================
# Check existing registered versions
# ==========================================

def find_existing_version(source_run_id):

    versions = client.search_model_versions(
        f"name='{REGISTERED_MODEL_NAME}'"
    )

    for model_version in versions:

        if (
            model_version.tags.get("source_run_id")
            == source_run_id
        ):
            return model_version.version

    return None


# ==========================================
# Register model
# ==========================================

def register_model(model_label, source_run_id):

    print("\n===================================")

    print(f"Processing {model_label}")

    print("===================================")

    # Retrieve original evaluation run

    source_run = client.get_run(source_run_id)

    if source_run.info.status != "FINISHED":
        raise ValueError(
            f"{model_label} evaluation is incomplete"
        )

    if (
        source_run.data.params.get("model_version")
        != model_label
    ):
        raise ValueError(
            "Source run version mismatch"
        )

    # Avoid duplicate registration

    existing_version = find_existing_version(
        source_run_id
    )

    if existing_version is not None:

        print(
            f"{model_label} already registered "
            f"as version {existing_version}"
        )

        return existing_version

    # --------------------------------------
    # Retrieve evaluation metrics
    # --------------------------------------

    metrics = source_run.data.metrics

    validation_loss = metrics["validation_loss"]

    perplexity = metrics["perplexity"]

    print(f"Source run: {source_run_id}")

    print(f"Validation loss: {validation_loss:.4f}")

    print(f"Perplexity: {perplexity:.4f}")

    # --------------------------------------
    # Locate checkpoint in MLflow artifacts
    # --------------------------------------

    artifacts = client.list_artifacts(
        source_run_id,
        "checkpoints"
    )

    checkpoints = [
        artifact.path
        for artifact in artifacts
        if artifact.path.endswith(".pt")
    ]

    if len(checkpoints) != 1:

        raise ValueError(
            f"Expected one checkpoint for {model_label}"
        )

    checkpoint_uri = (
        f"runs:/{source_run_id}/{checkpoints[0]}"
    )

    # --------------------------------------
    # Define input and output schema
    # --------------------------------------

    input_example = pd.DataFrame({
        "prompt": [
            "Once upon a time"
        ]
    })

    output_example = pd.DataFrame({
        "generated_story": [
            "Once upon a time, there was a little girl."
        ]
    })

    signature = infer_signature(
        input_example,
        output_example
    )

    # --------------------------------------
    # Package model
    # --------------------------------------

    with mlflow.start_run(
        run_name=f"Register-{model_label}"
    ) as run:

        mlflow.set_tags({
            "run_type": "model-registration",
            "source_run_id": source_run_id,
            "source_version": model_label
        })

        mlflow.log_metrics({
            "validation_loss": validation_loss,
            "perplexity": perplexity
        })

        print("Packaging model...")

        model_info = mlflow.pyfunc.log_model(

            name="mini_gpt",

            python_model=str(
                ROOT / "mlops" / "model_wrapper.py"
            ),

            artifacts={
                "checkpoint": checkpoint_uri
            },

            code_paths=[
                str(ROOT / "model.py"),
                str(ROOT / "config.py")
            ],

            signature=signature,

            input_example=input_example,

            pip_requirements=[
                f"mlflow=={version('mlflow')}",
                f"torch=={version('torch')}",
                f"tokenizers=={version('tokenizers')}",
                f"pandas=={version('pandas')}"
            ]
        )

        # ----------------------------------
        # Register packaged model
        # ----------------------------------

        print("Registering model...")

        registered_model = mlflow.register_model(

            model_uri=model_info.model_uri,

            name=REGISTERED_MODEL_NAME,

            tags={
                "source_run_id": source_run_id,
                "source_version": model_label,
                "framework": "PyTorch",
                "dataset": "TinyStories",
                "validation_loss": str(validation_loss),
                "perplexity": str(perplexity)
            }
        )

        registry_version = registered_model.version

        print(
            f"Registered model: "
            f"{REGISTERED_MODEL_NAME}"
        )

        print(
            f"Registry version: {registry_version}"
        )

        print(
            f"Registration run ID: {run.info.run_id}"
        )

        return registry_version


# ==========================================
# Test registered model
# ==========================================

def test_model(registry_version):

    model_uri = (
        f"models:/{REGISTERED_MODEL_NAME}"
        f"/{registry_version}"
    )

    print(f"\nLoading {model_uri}")

    model = mlflow.pyfunc.load_model(model_uri)

    input_data = pd.DataFrame({
        "prompt": [
            "Once upon a time, there was a little boy"
        ]
    })

    prediction = model.predict(input_data)

    story = prediction["generated_story"].iloc[0]

    if not isinstance(story, str) or not story.strip():

        raise ValueError(
            "Model returned an invalid response"
        )

    print("\nGenerated story:\n")

    print(story)

    print("\nInference test passed.")


# ==========================================
# Assign initial aliases
# ==========================================

def assign_alias(alias, registry_version):

    registered_model = client.get_registered_model(
        REGISTERED_MODEL_NAME
    )

    # Do not overwrite existing deployment aliases
    if alias in registered_model.aliases:

        print(
            f"Alias '{alias}' already exists. "
            "Skipping reassignment."
        )

        return

    client.set_registered_model_alias(

        name=REGISTERED_MODEL_NAME,

        alias=alias,

        version=registry_version
    )

    print(
        f"Assigned alias '{alias}' "
        f"to version {registry_version}"
    )


# ==========================================
# Main execution
# ==========================================

def main():

    print("===================================")

    print("Mini-GPT Model Registry")

    print("===================================")

    print(f"MLflow version: {mlflow.__version__}")

    print(f"Tracking URI: {TRACKING_URI}")

    registered_versions = {}

    # Register and test both models

    for label, run_id in SOURCE_RUNS.items():

        registry_version = register_model(
            label,
            run_id
        )

        test_model(registry_version)

        registered_versions[label] = registry_version

    # Assign baseline and candidate aliases

    print("\nAssigning model aliases...")

    assign_alias(
        "champion",
        registered_versions["V4"]
    )

    assign_alias(
        "challenger",
        registered_versions["V5"]
    )

    print("\n===================================")

    print("Model registration complete!")

    print("===================================")

    print(
        f"V4: Registry version "
        f"{registered_versions['V4']}"
    )

    print(
        f"V5: Registry version "
        f"{registered_versions['V5']}"
    )

    print(f"Open MLflow: {TRACKING_URI}")


if __name__ == "__main__":
    main()