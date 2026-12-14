import logging 
import shutil 
from pathlib import Path 

import faiss 
import numpy as np 
import pandas as pd
import torch 
from umap.umap_ import UMAP

from src.config import settings
from src.training.models import TwoTowerRecommender

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def export_production_artifacts(
    checkpoint_path: Path = settings.ARTIFACTS_DIR / "best_two_tower.pth",
    artifacts_dir: Path = settings.ARTIFACTS_DIR
) -> None:
    """
    1. Exports UserTower to ONNX format.
    2. Generates games embeddings using ItemTower and saves FAISS index.
    3. Calculates UMAP games embeddings for live visualization.
    4. Copies lightweight metadata and features matrix to artifacts/. folder  
    """

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

    logger.info("Exporting production artifacts...")

    artifacts_dir.mkdir(parents=True, exist_ok=True) 
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load the trained model checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)

    model = TwoTowerRecommender(
        features_dim=checkpoint["features_dim"],
        hidden_dim=checkpoint["hidden_dim"],
        embedding_dim=checkpoint["embedding_dim"]
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # 2. Export UserTower to ONNX format
    dummy_user_input = torch.randn(1, checkpoint['features_dim'], device=device, dtype=torch.float32)

    onnx_path = settings.USER_TOWER_ONNX_PATH

    torch.onnx.export(
        model.user_tower,
        (dummy_user_input,),
        str(onnx_path),
        export_params=True,
        opset_version=17,
        input_names=["user_profile"],
        output_names=["user_embedding"],
        dynamic_axes={
            "user_profile": {0: "batch_size"},
            "user_embedding": {0: "batch_size"}
        }
    )

    logger.info(f"UserTower exported to ONNX format at: {onnx_path}")

    # 3. Generate games embeddings (Offline Item Embedding Generation)
    item_features = np.load(settings.DATA_PROCESSED_DIR / "item_features.npy").astype(np.float32)

    with torch.no_grad():
        item_embeddings = model.item_tower(torch.from_numpy(item_features).to(device)).cpu().numpy().astype(np.float32)

    # L2 Normalization (Guarantees accurate cosine similarity search)
    faiss.normalize_L2(item_embeddings)

    # 4. Build and save FAISS vector index 
    dim = item_embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # Inner Product (Cosine Similarity)
    index.add(item_embeddings)
    faiss.write_index(index, str(settings.FAISS_INDEX_PATH))
    logger.info(f"FAISS index saved at: {settings.FAISS_INDEX_PATH}")

    # 5. Dimensionality reduction 2D UMAP for latent space visualization
    logger.info("Calculating UMAP embeddings for visualization...")
    reducer = UMAP(
        n_components=2,
        n_neighbors=20,
        min_dist=0.15,
        metric="cosine",
        random_state=settings.RANDOM_SEED
    )

    coords_2d = np.asarray(reducer.fit_transform(item_embeddings), dtype=np.float32)

    # 6. Metadata enhancement with 2D coordinates and popularity score
    metadata_df = pd.read_parquet(settings.DATA_PROCESSED_DIR / "games_metadata.parquet")
    interaction_df = pd.read_parquet(settings.DATA_PROCESSED_DIR / "interactions.parquet")

    item_counts = interaction_df["item_idx"].value_counts().reindex(metadata_df["item_idx"], fill_value=0).values
    
    metadata_df["interaction_count"] = item_counts.astype(np.int32)
    metadata_df["umap_x"] = coords_2d[:, 0].astype(np.float32)
    metadata_df["umap_y"] = coords_2d[:, 1].astype(np.float32)

    # Retrieve main genre/tag to paint clusters 
    metadata_df["primary_tag"] = metadata_df["tags"].apply(
        lambda t: t.split(",")[0].strip() if isinstance(t, str) and t else "Other"    
    )

    metadata_df.to_parquet(settings.METADATA_PATH, index=False)
    shutil.copy2(settings.DATA_PROCESSED_DIR / "item_features.npy", artifacts_dir / "item_features.npy")
    np.save(artifacts_dir / "item_embeddings.npy", item_embeddings)

    logger.info(f"Production artifacts exported successfully to: {artifacts_dir}")

if __name__ == "__main__":
    export_production_artifacts()