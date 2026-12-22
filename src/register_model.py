"""Registers the trained model in Azure ML. Runs only after the quality gate passes."""
import json, os, sys

from azure.ai.ml import MLClient
from azure.ai.ml.entities import Model
from azure.ai.ml.constants import AssetTypes
from azure.identity import DefaultAzureCredential

MODEL_NAME = "lead-scoring"


def main():
    subscription_id = os.environ["AZURE_SUBSCRIPTION_ID"]
    resource_group = os.environ["AZURE_RESOURCE_GROUP"]
    workspace = os.environ["AZURE_ML_WORKSPACE"]
    commit = os.environ.get("GITHUB_SHA", "local")[:7]

    metrics = json.load(open("artifacts/metrics.json"))

    ml_client = MLClient(
        DefaultAzureCredential(), subscription_id, resource_group, workspace
    )

    model = ml_client.models.create_or_update(
        Model(
            path="artifacts/model.pkl",
            name=MODEL_NAME,
            type=AssetTypes.CUSTOM_MODEL,
            description=f"Lead-conversion Random Forest. AUC {metrics['auc']}.",
            tags={
                "auc": str(metrics["auc"]),
                "training_rows": str(metrics["rows"]),
                "commit": commit,
            },
        )
    )

    print(f"Registered {model.name} version {model.version} (AUC {metrics['auc']}, commit {commit})")


if __name__ == "__main__":
    sys.exit(main())
