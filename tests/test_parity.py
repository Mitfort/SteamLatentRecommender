import faiss 
import numpy as np
import onnxruntime as ort
import pandas as pd
import pytest 
import torch 

from src.config import settings
from src.training.models import TwoTowerRecommender

@pytest.mark.skipif(
    not settings.USER_TOWER_ONNX_PATH.exists(),
    reason="Artifacts not exported yet. Run `python -m src.training.export_artifacts` first."
)
def test_pytorch_onnx_numerical_parity() -> None:
    """
    Tests, if exported model in ONNX format produces the same output as the original PyTorch model for the same input.
    """

    checkpoint_path = settings.ARTIFACTS_DIR / "best_model.pth"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    model = TwoTowerRecommender(
        features_dim=checkpoint["feature_dim"],
        hidden_dim=checkpoint["hidden_dim"],
        embedding_dim=checkpoint["embedding_dim"]
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # 16 random user profiles 
    rng = np.random.default_rng(seed=321)
    sample_inputs = rng.normal(size=(16, checkpoint["feature_dim"])).astype(np.float32)

    # PyTorch model output
    with torch.no_grad():
        pytorch_output = model.user_tower(torch.from_numpy(sample_inputs)).cpu().numpy()

    # ONNX model output
    ort_session = ort.InferenceSession(str(settings.USER_TOWER_ONNX_PATH), providers=["CPUExecutionProvider"])

    ort_outputs = np.asarray(
        ort_session.run(None, {"user_profile": sample_inputs})[0],
        dtype=np.float32
    )

    # 1. Shape integrity
    assert pytorch_output.shape == ort_outputs.shape
    np.testing.assert_allclose(pytorch_output, ort_outputs, rtol=1e-4, atol=1e-5)

    # 2. L2 norm verification
    norms = np.linalg.norm(ort_outputs, axis=1)
    np.testing.assert_allclose(norms, np.ones_like(norms), rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(
    not settings.FAISS_INDEX_PATH.exists(),
    reason="FAISS Index not generated yet. Run `python -m src.training.export_artifacts` first."
)
def test_faiss_and_metadata_consistency() -> None:
    """
    Checks if the number of records in the FAISS index matches the metadata
    """
    index = faiss.read_index(str(settings.FAISS_INDEX_PATH))
    metadata = pd.read_parquet(settings.METADATA_PATH)

    assert index.ntotal == len(metadata)
    assert index.d == settings.EMBEDDING_DIM
    assert {"umap_x", "umap_y", "interaction_count", "name"}.issubset(metadata.columns)

