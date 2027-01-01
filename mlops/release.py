"""Mini-GPT registry release policy. Run one release job at a time.

From mini-llm/ use uv run --project mlops python -m mlops.release check
Commands: status, check, promote, rollback. Only --apply changes aliases.
"""
import argparse
import math
import os

import mlflow
import pandas as pd
from mlflow.models import EvaluationResult, MetricThreshold
from mlflow.tracking import MlflowClient

NAME = "Mini-GPT"
URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001")
THRESHOLDS = {
    "validation_loss": MetricThreshold(threshold=2.0, greater_is_better=False),
    "perplexity": MetricThreshold(threshold=7.0, min_relative_change=0.10,
                                  greater_is_better=False),
    "checkpoint_size_mb": MetricThreshold(threshold=100.0, greater_is_better=False),
}
MATCH = ("validation_sha256", "evaluation_seed", "evaluation_batches",
         "evaluation_batch_size", "block_size", "vocab_size")


def aliases(client):
    return {k: str(v) for k, v in client.get_registered_model(NAME).aliases.items()}


def evaluation(client, version):
    mv = client.get_model_version(NAME, version)
    run_id = mv.tags.get("source_run_id")
    if not run_id or mv.status != "READY":
        raise RuntimeError(f"Version {version} needs READY status and a source_run_id tag")
    run = client.get_run(run_id)
    params = run.data.params
    if (run.info.status != "FINISHED" or not params.get("model_version")
            or params["model_version"] != mv.tags.get("source_version")):
        raise RuntimeError(f"Invalid source evaluation for version {version}")
    metrics = {k: float(run.data.metrics[k]) for k in THRESHOLDS}
    if not all(math.isfinite(x) and x > 0 for x in metrics.values()):
        raise ValueError(f"Invalid metrics in run {run_id}")
    print(f"Registry {version} ({params['model_version']}) | {metrics}")
    return params, EvaluationResult(metrics=metrics, artifacts={}, run_id=run_id)


def validate(client, current, candidate):
    base_params, base = evaluation(client, current)
    params, result = evaluation(client, candidate)
    for key in MATCH:
        if not params.get(key) or params[key] != base_params.get(key):
            raise ValueError(f"Evaluation field missing or different: {key}")
    mlflow.validate_evaluation_results(
        validation_thresholds=THRESHOLDS,
        candidate_result=result,
        baseline_result=base,
    )
    print("MLflow validation passed.")


def smoke(ref):
    # The project's wrapper returns the original prompt plus a continuation.
    prompt = "Once upon a time, there was a little girl"
    model = mlflow.pyfunc.load_model(f"models:/{NAME}{ref}")
    output = model.predict(pd.DataFrame({"prompt": [prompt]}))
    if len(output) != 1:
        raise RuntimeError("Expected exactly one generated story")
    text = output["generated_story"].iloc[0]
    if not isinstance(text, str) or not text.startswith(prompt) or not text[len(prompt):].strip():
        raise RuntimeError(f"{ref} did not generate a continuation")
    print(f"Inference passed for {ref}: {text[:100]!r}")


def release(client, action, apply):
    before = aliases(client)
    print("Registry aliases:", before)
    if action == "status":
        return
    rollback = action == "rollback"
    source = "previous" if rollback else "challenger"
    current, target = before.get("champion"), before.get(source)
    if not current or not target:
        raise RuntimeError(f"Both champion and {source} must be assigned in MLflow")
    if current == target:
        print("Champion already points to this version. No changes.")
        return
    if not rollback:
        validate(client, current, target)
    smoke("/" + target)
    print(f"Planned champion change: {current} -> {target}")
    if not apply:
        print("Dry run. Aliases unchanged.")
        return
    if aliases(client) != before:
        raise RuntimeError("Aliases changed during checks. Run again.")

    # Keep the last known champion available before switching traffic references.
    if not rollback:
        client.set_registered_model_alias(NAME, "previous", current)
    try:
        client.set_registered_model_alias(NAME, "champion", target)
        if aliases(client).get("champion") != target:
            raise RuntimeError("Champion alias verification failed")
        smoke("@champion")
    except Exception:
        print("Switch failed. Checking whether champion needs restoration.")
        try:
            live = aliases(client).get("champion")
            if live == target:
                client.set_registered_model_alias(NAME, "champion", current)
            if aliases(client).get("champion") != current:
                raise RuntimeError("Unexpected champion. Check the registry.")
            print(f"Confirmed champion is back on version {current}.")
        except Exception as recovery_error:
            raise RuntimeError(
                f"Could not verify recovery. Check {NAME}@champion in MLflow. "
                f"Original version was {current}."
            ) from recovery_error
        raise

    # Cleanup after verification only. Do not automatically re-promote a rolled-back version.
    state = aliases(client)
    if state.get("champion") != target:
        raise RuntimeError("Concurrent alias change. Check the registry.")
    if state.get(source) == target:
        client.delete_registered_model_alias(NAME, source)
    print("Verified registry aliases:", aliases(client))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["status", "check", "promote", "rollback"])
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    if args.apply and args.action in ("status", "check"):
        parser.error("--apply only works with promote or rollback")
    mlflow.set_tracking_uri(URI)
    mlflow.set_registry_uri(URI)
    release(MlflowClient(), args.action, args.apply)


if __name__ == "__main__":
    main()
