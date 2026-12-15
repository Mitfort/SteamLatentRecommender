from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.serving.engine import RecommendationEngine
from src.serving.schemas import GameItem, RecommendRequest, RecommendResponse

STATIC_DIR = Path(__file__).resolve().parent / "static"

engine: RecommendationEngine | None = None 

@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine 
    engine = RecommendationEngine()
    yield 
    engine = None 

app = FastAPI(
    title="Game Recommendation API",
    description="Two-Tower Neural Recommender powered by ONNX Runtime, FAISS and UCB Exploration.",
    version="0.1.0",
    lifespan=lifespan
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

@app.get("/", include_in_schema=False)
async def serve_ui():
    """
    Serves the static HTML page for the recommendation UI.
    """
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="UI not found.")
    return FileResponse(index_path)

@app.get("/health")
async def health_check():
    if engine is None:
        raise HTTPException(status_code=503, detail="Recommendation engine not initialized.")
    return {
        "status": "healthy",
        "indexed_games": engine.index.ntotal,
        "embedding_dim": engine.index.d
    }

@app.get("/api/init")
async def get_initial_state() -> dict:
    """
    Returns the initial state for the recommendation UI, including UMAP points and starter indices.
    """
    if engine is None:
        raise HTTPException(status_code=503, detail="Recommendation engine not initialized.")

    return {
        "starter_games": [g.model_dump() for g in engine.get_starter_games(limit=12)],
        "umap_points": engine.get_map_points(max_points=1200)
    }

@app.get("/api/search")
async def search_games(q:str = Query(default="", max_length=100)) -> list[dict]:
    """
    Searches for games based on a query string.

    Args:
        q (str): Query string to search for games.
    Returns:
        list[dict]: List of matching games with their details.
    """
    if engine is None: 
        raise HTTPException(status_code=503, detail="Recommendation engine not initialized.")

    return [g.model_dump() for g in engine.search_games(query=q, limit=25)]

@app.post("/api/recommend", response_model=RecommendResponse)
async def recommend_games(payload: RecommendRequest) -> RecommendResponse:
    """
    Generates game recommendations based on user preferences.

    Args:
        payload (RecommendRequest): User preferences including liked and disliked game indices, exploration weight, and number of recommendations.

    Returns:
        RecommendResponse: Recommendations along with UMAP coordinates and inference time.
    """
    if engine is None:
        raise HTTPException(status_code=503, detail="Recommendation engine not initialized.")

    return engine.recommend(payload)