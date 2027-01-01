import argparse
import time

import mlflow
import pandas as pd

from mlflow.tracking import MlflowClient


TRACKING_URI = "http://127.0.0.1:5001"
MODEL_NAME = "Mini-GPT"

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_registry_uri(TRACKING_URI)

client = MlflowClient()


def load_model(alias):

    model_version = client.get_model_version_by_alias(
        name=MODEL_NAME,
        alias=alias
    )

    model_uri = (
        f"models:/{MODEL_NAME}/{model_version.version}"
    )

    print("\n===================================")
    print("Model Information")
    print("===================================")

    print(f"Model: {MODEL_NAME}")
    print(f"Alias: {alias}")
    print(f"Registry version: {model_version.version}")
    print(f"Run ID: {model_version.run_id}")

    print(
        f"Development version: "
        f"{model_version.tags.get('source_version', 'N/A')}"
    )

    print(
        f"Validation loss: "
        f"{model_version.tags.get('validation_loss', 'N/A')}"
    )

    print(
        f"Perplexity: "
        f"{model_version.tags.get('perplexity', 'N/A')}"
    )

    start_time = time.perf_counter()

    model = mlflow.pyfunc.load_model(model_uri)

    load_time = time.perf_counter() - start_time

    print(f"Loading time: {load_time:.2f} seconds")
    print("Model loaded successfully!")

    return model


def generate_story(model, prompt):

    input_data = pd.DataFrame({
        "prompt": [prompt]
    })

    start_time = time.perf_counter()

    prediction = model.predict(input_data)

    latency = time.perf_counter() - start_time

    story = prediction["generated_story"].iloc[0]

    print("\nGenerated story:\n")
    print(story)

    print("\n===================================")
    print(f"Latency: {latency:.4f} seconds")
    print(f"Output characters: {len(story):,}")
    print(f"Output words: {len(story.split()):,}")
    print("===================================")


def main():

    parser = argparse.ArgumentParser(
        description="Test registered Mini-GPT models"
    )

    parser.add_argument(
        "--alias",
        type=str,
        default="champion",
        help="Registered model alias"
    )

    args = parser.parse_args()

    model = load_model(args.alias)

    while True:

        try:

            prompt = input("\nEnter prompt: ")

            if prompt.lower() in ("exit", "quit"):
                break

            if not prompt.strip():
                continue

            generate_story(model, prompt)

        except (KeyboardInterrupt, EOFError):

            print("\nExiting...")
            break


if __name__ == "__main__":
    main()