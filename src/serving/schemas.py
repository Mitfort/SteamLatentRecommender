from pydantic import BaseModel, Field

class RecommendRequest(BaseModel):
    liked_indices: list[int] = Field(
        default_factory=list,
        description="List of indices of games that the user liked."
    )

    disliked_indices: list[int] = Field(
        default_factory=list,
        description="List of indices of games that the user disliked."
    )

    exploration_weight: float = Field(
        default=0.2,
        ge=0.0,
        le=2.0,
        description="Exploration factor (0.0 = no exploration, 2.0 = maximum exploration)."
    )

    top_k: int = Field(default=10, ge=1, le=30, description="Number of top recommendations to return.")

class GameItem(BaseModel):
    item_idx: int
    app_idx: int
    name: str
    tags: str 
    primary_tag: str
    price: float
    score: float
    image_url: str
    umap_x: float
    umap_y: float
    similarity: float | None = None 
    ucb_score: float | None = None

class RecommendResponse(BaseModel):
    user_umap_x: float
    user_umap_y: float
    inference_time_ms: float
    recommendations: list[GameItem]
