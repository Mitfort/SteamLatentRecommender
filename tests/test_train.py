import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from mlflow.tracking import MlflowClient


def test_run_training_completes_three_epochs(tmp_path: Path) -> None:
    # Arrange
    features = np.eye(6, dtype=np.float32)
    np.save(tmp_path / "item_features.npy", features)
    interactions = pd.DataFrame(
        {"user_id": [0, 0, 0, 1, 1, 1], "item_idx": [0, 1, 2, 3, 4, 5]}
    )
    interactions.to_parquet(tmp_path / "interactions.parquet", index=False)
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    client = MlflowClient(tracking_uri=tracking_uri)
    experiment_id = client.create_experiment(
        "three-epochs", artifact_location=(tmp_path / "mlruns").as_uri()
    )
    artifacts = tmp_path / "artifacts"
    env = {
        **os.environ,
        "DATA_PROCESSED_DIR": str(tmp_path),
        "ARTIFACTS_DIR": str(artifacts),
        "MLFLOW_TRACKING_URI": tracking_uri,
        "MLFLOW_EXPERIMENT_NAME": "three-epochs",
        "EPOCHS": "3",
        "BATCH_SIZE": "2",
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
    }

    # Act
    subprocess.run(
        [sys.executable, "-m", "src.training.train"],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        check=True,
        timeout=120,
    )

    # Assert
    (run,) = client.search_runs([experiment_id], "tags.mlflow.runName = 'two-tower-neural-net'")
    assert run.info.status == "FINISHED"
    for metric in ("train_loss", "recall_at_20", "ndcg_at_10"):
        history = sorted(client.get_metric_history(run.info.run_id, metric), key=lambda m: m.step)
        assert [point.step for point in history] == [0, 1, 2]
        assert all(np.isfinite(point.value) for point in history)

    checkpoint = torch.load(artifacts / "best_model.pth", map_location="cpu", weights_only=True)
    ndcg = client.get_metric_history(run.info.run_id, "ndcg_at_10")
    best = max(ndcg, key=lambda point: point.value)
    assert checkpoint["epoch"] in {point.step for point in ndcg if point.value == best.value}
    assert checkpoint["val_metrics"]["ndcg_at_10"] == pytest.approx(best.value)
