from pathlib import Path 
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Path settings 
    BASE_DIR: Path = Path(__file__).resolve().parent.parent
    DATA_RAW_DIR: Path = BASE_DIR / "data" / "raw"
    DATA_PROCESSED_DIR: Path = BASE_DIR / "data" / "processed"
    ARTIFACTS_DIR: Path = BASE_DIR / "artifacts"

    # Artifact settings
    USER_TOWER_ONNX_PATH: Path = ARTIFACTS_DIR / "user_tower.onnx"
    FAISS_INDEX_PATH: Path = ARTIFACTS_DIR / "games.index"
    METADATA_PATH: Path = ARTIFACTS_DIR / "games.metadata.parquet"

    # Two-tower architecture settings
    EMBEDDING_DIM: int = 64
    HIDDEN_DIM: int = 128
    NUM_TOP_TAGS: int = 150 # Number of top tags to consider for the user tower model

    # Training settings
    MLFLOW_TRACKING_URI: str = "sqlite:///mlflow.db"
    MLFLOW_EXPERIMENT_NAME: str = "steam-two-tower-recommender"
    BATCH_SIZE: int = 1024
    LEARNING_RATE: float = 1e-3
    EPOCHS: int = 10
    RANDOM_SEED: int = 42

settings = Settings()