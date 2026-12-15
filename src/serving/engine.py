import time 
from pathlib import Path 

import faiss 
import numpy as np
import pandas as pd
import onnxruntime as ort

from src.config import settings
from src.serving.schemas import RecommendRequest, RecommendResponse, GameItem

class RecommendationEngine:
    """
    RecommendationEngine is responsible for generating game recommendations based on user preferences.
    """

    def __init__(
        self,
        onnx_path: Path = settings.USER_TOWER_ONNX_PATH,
        faiss_path: Path = settings.FAISS_INDEX_PATH,
        metadata_path: Path = settings.METADATA_PATH,
        features_path: Path = settings.ARTIFACTS_DIR / "item_features.npy"
    ):
        self.ort_session = ort.InferenceSession(
            str(onnx_path),
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
        )

        self.index = faiss.read_index(str(faiss_path))
        self.metadata = pd.read_parquet(metadata_path)
        self.item_features = np.load(features_path).astype(np.float32)

        # Precompute uncertainty UCB for each game
        # sqrt(ln(N + 1) / (count + 1))

        total_interactions = float(self.metadata["interaction_count"].sum()) + 1.0
        counts = self.metadata["interaction_count"].to_numpy(dtype=np.float32)

        self.ucb_bonus = np.sqrt(np.log(total_interactions) / (counts + 1.0)).astype(np.float32)

        # Precompute starter indices for cold-start recommendations
        top_popular = self.metadata.sort_values("interaction_count", ascending=False).head(60)
        self.starter_indices = top_popular["item_idx"].tolist()



    def get_map_points(self, max_points:int = -1) -> list[dict]:
        """
        Returns a list of dictionaries containing the UMAP coordinates and metadata for each game.
        This is used for visualizing the games in a 2D space.

        Args:
            max_points (int): Maximum number of points to return. Defaults to -1 (all points).

        Returns:
            list[dict]: List of dictionaries with UMAP coordinates and metadata.
        """
        if max_points <= 0 or max_points > len(self.metadata):
            max_points = len(self.metadata)

        subset = self.metadata.head(max_points)

        return subset[
            ["item_idx", "name", "primary_tag","tags", "score", "price", "umap_x", "umap_y"]
        ].to_dict(orient="records")

    def get_starter_games(self, limit:int = 12) -> list[GameItem]:
        """
        Returns a list of starter games for cold-start recommendations.

        Args:
            limit (int): Number of starter games to return. Defaults to 12.
        """

        step = max(1, len(self.starter_indices) // limit)
        chosen = self.starter_indices[::step][:limit]

        return [self._row_to_game_item(self.metadata.iloc[idx]) for idx in chosen]

    def search_games(self, query: str, limit: int = 25) -> list[GameItem]:
        """
        Searches for games based on a query string.

        Args:
            query (str): The search query.
            limit (int): Maximum number of results to return. Defaults to 25.
        """
        q = query.strip().lower()

        if not q:
            return self.get_starter_games(limit=limit)

        # Simple substring search in game names
        name_match = self.metadata[self.metadata["name"].str.lower().str.contains(q, regex=False, na=False)]
        tag_match = self.metadata["tags"].str.lower().str.contains(q, regex=False, na=False)

        matched = self.metadata[name_match | tag_match].sort_values(
            "interaction_count", ascending=False
        ).head(limit)

        return [self._row_to_game_item(row) for _, row in matched.iterrows()]

    def _compute_user_profile(
        self,
        liked_indices: list[int],
        disliked_indices: list[int],
    ) -> np.ndarray:
        """
        Computes the user profile embedding based on liked and disliked game indices.

        Args:
            liked_indices (list[int]): List of indices of games that the user liked.
            disliked_indices (list[int]): List of indices of games that the user disliked.

        Returns:
            np.ndarray: The user profile embedding.
        """
        valid_likes = [idx for idx in liked_indices if 0 <= idx < len(self.item_features)]
        valid_dislikes = [idx for idx in disliked_indices if 0 <= idx < len(self.item_features)]

        if valid_likes:
            profile = self.item_features[valid_likes].mean(axis=0)

        else:
            profile = self.item_features.mean(axis=0)

        if valid_dislikes:
            dislike_vec = self.item_features[valid_dislikes].mean(axis=0)
            profile = profile - 0.5 * dislike_vec

        # # Normalize the user profile to unit length
        # profile /= np.linalg.norm(profile) + 1e-10

        return profile.reshape(1, -1).astype(np.float32)

    def recommend(
        self,
        request: RecommendRequest
    ) -> RecommendResponse:
        """
        Generates game recommendations based on the user's liked and disliked games.

        Args:
            request (RecommendRequest): The request containing liked and disliked game indices.
        Returns:
            RecommendResponse: The response containing recommended games and user UMAP coordinates.
        """
        t0 = time.perf_counter()

        # 1. Infer user profile embedding using ONNX model
        user_profile = self._compute_user_profile(
            request.liked_indices,
            request.disliked_indices
        )

        user_embedding = np.ascontiguousarray(
            self.ort_session.run(
                None,
                {"user_profile": user_profile}
            )[0],
            dtype=np.float32
        )

        faiss.normalize_L2(user_embedding)


        # 2. Retrive candidates from FAISS index
        candidate_k = min(500, self.index.ntotal)
        similarities, indices = self.index.search(user_embedding, candidate_k)

        sim_vec = similarities[0]
        idx_vec = indices[0]

        # 3. User's dot position in UMAP space
        top_neighbors = idx_vec[:15]
        weights = np.maximum(sim_vec[:15], 0.0) + 1e-6
        weights /= weights.sum()

        user_x = float(np.sum(self.metadata.iloc[top_neighbors]["umap_x"].values *weights))
        user_y = float(np.sum(self.metadata.iloc[top_neighbors]['umap_y'].values * weights))

        # 4. Re-ranking UCB (Exploration vs. Exploitation) and filtering already liked/disliked games
        seen_set = set(request.liked_indices) | set(request.disliked_indices)
        scored_candidates: list[tuple[float, float, int]] = []

        for sim, item_idx in zip(sim_vec, idx_vec, strict=True):
            item_id = int(item_idx)

            if item_id in seen_set or item_id < 0 or item_id >= len(self.metadata):
                continue 

            ucb_score = float(sim) + request.exploration_weight * float(self.ucb_bonus[item_id])
            scored_candidates.append((ucb_score, float(sim), item_id))

        # Sort candidates by UCB score in descending order
        scored_candidates.sort(reverse=True, key=lambda x: x[0])
        top_results = scored_candidates[:request.top_k]

        if top_results:
            rec_ids = [r[2] for r in top_results]
            weights = np.array([max(r[1], 0.0) + 1e-6 for r in top_results], dtype=np.float32)
            weights /= weights.sum()

            rec_x = np.array(self.metadata.iloc[rec_ids]["umap_x"], dtype=np.float32)
            rec_y = np.array(self.metadata.iloc[rec_ids]["umap_y"], dtype=np.float32)
            user_x = float(np.sum(rec_x * weights))
            user_y = float(np.sum(rec_y * weights))

        # 5. Prepare the response
        recommendations = [
            self._row_to_game_item(self.metadata.iloc[item_id], similarity=sim, ucb_score=ucb)
            for ucb, sim, item_id in top_results
        ]

        elapsed_time_ms = (time.perf_counter() - t0) * 1000.0

        return RecommendResponse(
            user_umap_x=round(user_x, 4),
            user_umap_y=round(user_y, 4),
            inference_time_ms=round(elapsed_time_ms, 2),
            recommendations=recommendations
        )

    @staticmethod
    def _row_to_game_item(
        row: pd.Series,
        similarity: float | None = None,
        ucb_score: float | None = None
    ) -> GameItem:
        """
        Converts a row from the metadata DataFrame to a GameItem object.

        Args:
            row (pd.Series): A row from the metadata DataFrame.
            similarity (float | None): Optional similarity score for the game.
            ucb_score (float | None): Optional UCB score for the game.
        """

        return GameItem(
            item_idx=int(row["item_idx"]),
            app_idx=int(row["app_id"]),
            name=str(row["name"]),
            tags=str(row["tags"]),
            primary_tag=str(row["primary_tag"]),
            price=float(row["price"]),
            score=float(row["score"]),
            image_url=str(row["image_url"]),
            umap_x=float(row["umap_x"]),
            umap_y=float(row["umap_y"]),
            similarity=round(similarity, 4) if similarity is not None else None,
            ucb_score=round(ucb_score, 4) if ucb_score is not None else None
        )

            