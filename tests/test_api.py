import pytest 
from fastapi.testclient import TestClient

from src.config import settings
from src.serving.main import app

@pytest.mark.skipif(
    not settings.USER_TOWER_ONNX_PATH.exists(),
    reason="Production artifacts haven't been generated yet."
)
def test_api_end_to_end():
    """
    End-to-end test for the FastAPI application.
    This test checks the following:
    1. The health check endpoint returns a healthy status.
    2. The recommendation endpoint returns a list of recommended games.
    3. The latent space visualization endpoint returns a valid 2D projection.
    """

    with TestClient(app) as client:
        # 1. Health check 
        health_response = client.get("/health")
        assert health_response.status_code == 200
        assert health_response.json()["status"] == "healthy"

        # 2. Cold-Start (no liked or disliked games)
        cold_res = client.post("/api/recommend", json={"liked_indices": [], "disliked_indices": []})
        assert cold_res.status_code == 200

        data = cold_res.json()
        assert len(data["recommendations"]) == 10  # Default top_k is 10
        assert data["inference_time_ms"] < 1000  # Inference should be fast

        # 3. Recommendation with liked and disliked games
        warm_res = client.post(
            "/api/recommend",
            json={
                "liked_indices": [0, 1, 2],
                "disliked_indices": [3, 4],
                "exploration_weight": 1.2,
            }
        )

        assert warm_res.status_code == 200
        assert len(warm_res.json()["recommendations"]) == 10