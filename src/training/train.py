import logging 
from pathlib import Path

import mlflow
import mlflow.pytorch

import numpy as np
import pandas as pd 

import torch 
from torch.utils.data import DataLoader

from src.config import settings
from src.training.data_loader import build_features_and_interactions, download_steam_data
from src.training.dataset import TwoTowerDataset, split_user_histories
from src.training.models import TwoTowerRecommender

logger = logging.getLogger(__name__)

def compute_ranking_matrics(
    user_embs: np.ndarray,
    all_item_embs: np.ndarray,
    target_items: np.ndarray,
    seen_histories: list[list[int]],
    k_recall: int = 20,
    k_ndcg: int = 10
) -> dict[str, float]: 
    """
    Computes Recall@20 and NDCG@10 with masking games already known to the user 
    """
    scores = user_embs @ all_item_embs.T # [N_eval, N_items]

    # Masking games from the user's history
    for row_idx, seen in enumerate(seen_histories):
        scores[row_idx, seen] = -np.inf

    top_k_indices = np.argsort(-scores, axis=1)[:, : max(k_recall, k_ndcg)]

    recalls = []
    ndcgs = []

    for row_idx, target in enumerate(target_items):
        preds = top_k_indices[row_idx]

        # Recall@20 
        recalls.append(1.0 if target in preds[:k_recall] else 0.0)

        # NDCG@10
        top10 = preds[:k_ndcg]

        if target in top10:
            rank = int(np.where(top10 == target)[0][0])
            ndcgs.append(1.0 / np.log2(rank + 2))

        else:
            ndcgs.append(0.0)

    return {
        f"recall_at_{k_recall}": float(np.mean(recalls)),
        f"ndcg_at_{k_ndcg}": float(np.mean(ndcgs))
    }

@torch.no_grad()
def evaluate_model(
    model: TwoTowerRecommender,
    val_dataset: TwoTowerDataset,
    all_item_features: torch.Tensor,
    device: torch.device
) -> dict[str, float]:
    """
    Evaluates the model on the validation dataset and computes ranking metrics
    """
    model.eval()
    all_items_embs = model.item_tower(all_item_features.to(device)).cpu().numpy()

    user_profiles = []
    targets = []
    seen_histories = []

    for context_items, target_item in val_dataset.samples:
        prof = all_item_features[context_items].mean(dim=0)

        user_profiles.append(prof)
        targets.append(target_item)
        seen_histories.append(context_items)

    user_profiles_tensor = torch.stack(user_profiles).to(device)
    user_embs = model.user_tower(user_profiles_tensor).cpu().numpy()

    return compute_ranking_matrics(
        user_embs=user_embs,
        all_item_embs=all_items_embs,
        target_items=np.array(targets),
        seen_histories=seen_histories
    )

def evaluate_content_baseline(
    val_dataset: TwoTowerDataset,
    item_features: np.ndarray
) -> dict[str, float]:
    """
    Baseline: recomendation based on content similarity (cosine similarity of item features)
    """

    norms = np.linalg.norm(item_features, axis=1, keepdims=True) + 1e-8
    norm_items = item_features / norms

    user_embs = []
    targets = []
    seen_histories = []

    for context_items, target_item in val_dataset.samples:
        prof = norm_items[context_items].mean(axis=0)
        prof /= np.linalg.norm(prof) + 1e-8

        user_embs.append(prof)
        targets.append(target_item)
        seen_histories.append(context_items)

    return compute_ranking_matrics(
        user_embs=np.array(user_embs),
        all_item_embs=norm_items,
        target_items=np.array(targets),
        seen_histories=seen_histories
    )

def run_training() -> Path:
    """
    Main training loop for the two-tower recommender system
    """
    torch.manual_seed(settings.RANDOM_SEED)
    np.random.seed(settings.RANDOM_SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # 1. Data Preparation
    features_file = settings.DATA_PROCESSED_DIR / "item_features.npy"
    interactions_file = settings.DATA_PROCESSED_DIR / "interactions.parquet"

    if not features_file.exists() or not interactions_file.exists():
        raw_path = download_steam_data()
        build_features_and_interactions(raw_path)

    item_features = np.load(features_file)
    iteraction_df = pd.read_parquet(interactions_file)
    histories = split_user_histories(iteraction_df)

    train_dataset = TwoTowerDataset(histories, item_features, is_train=True)
    val_dataset = TwoTowerDataset(histories, item_features, is_train=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=settings.BATCH_SIZE,
        shuffle=True,
        drop_last=True,
    )

    # MLflow setup 
    mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(settings.MLFLOW_EXPERIMENT_NAME)

    # 2. Run 1: Content-Based Baseline
    with mlflow.start_run(run_name="baseline-content-cosine"):
        mlflow.log_param("model_type", "content_cosine_baseline")
        mlflow.log_param("feature_dim", item_features.shape[1])

        baseline_metrics = evaluate_content_baseline(val_dataset, item_features)
        mlflow.log_metrics(baseline_metrics)

        logger.info(f"Baseline Contetn-Based -> %s", baseline_metrics)

    # 3. Run 2: Hybrid Two-Tower Neural Network 
    settings.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    best_checkpoint_path = settings.ARTIFACTS_DIR / "best_model.pth"
    best_ndcg = -1.0

    with mlflow.start_run(run_name="two-tower-neural-net"):
        mlflow.log_params(
            {
                "model_type": "two_tower_mlp",
                "feature_dim": item_features.shape[1],
                "hidden_dim": settings.HIDDEN_DIM,
                "embedding_dim": settings.EMBEDDING_DIM,
                "batch_size": settings.BATCH_SIZE,
                "learning_rate": settings.LEARNING_RATE,
                "epochs": settings.EPOCHS,
            }
        )

        model = TwoTowerRecommender(
            features_dim=item_features.shape[1],
            hidden_dim=settings.HIDDEN_DIM,
            embedding_dim=settings.EMBEDDING_DIM
        ).to(device)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=settings.LEARNING_RATE,
            weight_decay=1e-4
        )

        all_item_tensor = torch.tensor(item_features, dtype=torch.float32).to(device)

        for epoch in range(settings.EPOCHS):
            model.train()
            total_loss = 0.0 

            for user_prof, item_feat, _ in train_loader:
                user_prof = user_prof.to(device)
                item_feat = item_feat.to(device)

                optimizer.zero_grad()
                user_emb, item_emb = model(user_prof, item_feat)
                loss = model.compute_in_batch_loss(user_emb, item_emb)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()

            avg_loss = total_loss / len(train_loader)
            val_metrics = evaluate_model(model, val_dataset, all_item_tensor, device)

            mlflow.log_metric("train_loss", avg_loss, step=epoch)
            mlflow.log_metrics(val_metrics, step=epoch)

            logger.info(
                "Epoch %02d/%02d | Loss: %.4f | Val Recall@20: %.4f | Val NDCG@10: %.4f",
                epoch,
                settings.EPOCHS,
                avg_loss,
                val_metrics["recall_at_20"],
                val_metrics["ndcg_at_10"]
            )

            if val_metrics["ndcg_at_10"] > best_ndcg:
                best_ndcg = val_metrics["ndcg_at_10"]

                torch.save({
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "feature_dim": item_features.shape[1],
                    "hidden_dim": settings.HIDDEN_DIM,
                    "embedding_dim": settings.EMBEDDING_DIM,
                    "epoch": epoch,
                    "val_metrics": val_metrics
                }, best_checkpoint_path)

        mlflow.log_artifact(str(best_checkpoint_path))
        logger.info("Training completed. Best model saved at: %s with NDCG@10: %.4f", best_checkpoint_path, best_ndcg)

    return best_checkpoint_path

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        force=True,
    )
    run_training()
