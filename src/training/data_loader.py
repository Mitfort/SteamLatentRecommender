import json 
import logging
import urllib.request

from pathlib import Path

import numpy as np
import pandas as pd 
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler

from src.config import settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

PUBLIC_STEAM_MIRROR_URL = (
    "https://raw.githubusercontent.com/leinstay/steamdb/main/steamdb.json"
)

def download_steam_data(raw_dir:Path = settings.DATA_RAW_DIR) -> Path:
    """
    Download the raw steam data from the public mirror repository
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    target_file: Path = raw_dir / "steamdb.json"

    if target_file.exists():
        logger.info(f"Raw steam data already exists at {target_file}. Skipping download.")
        return target_file

    logger.info(f"Downloading raw steam data from {PUBLIC_STEAM_MIRROR_URL} to {target_file}...")

    try:
        urllib.request.urlretrieve(PUBLIC_STEAM_MIRROR_URL, target_file)
        logger.info(f"Successfully downloaded raw steam data to {target_file}.")
    except Exception as e:
        logger.error(f"Failed to download raw steam data: {e}")
        raise

    return target_file

def build_features_and_interactions(
    raw_file: Path, 
    processed_dir: Path = settings.DATA_PROCESSED_DIR,
    max_games:int = 10000,
    num_top_tags:int = settings.NUM_TOP_TAGS,
    seed:int = settings.RANDOM_SEED
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """
    Transform games metadata into features and generates 
    user-game interactions (based on coexistence of tags and reviews).
    """
    processed_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    with open(raw_file, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    df = pd.DataFrame(raw_data)

    # Cleaning and filtering games with full metadata
    df = df.dropna(subset=["sid", "name", "tags"]).copy()
    df['sid'] = df['sid'].astype(int)
    df = df.drop_duplicates(subset=["sid"])

    # Parse tags and genres 
    def parse_list(val) -> list[str]:
        if isinstance(val, list):
            return [str(x).strip() for x in val if x]

        elif isinstance(val, str):
            return [x.strip() for x in val.split(",") if x.strip()]

        return []

    df['tag_list'] = df['tags'].apply(parse_list)
    df["genre_list"] = df.get("genres", pd.Series([[]] * len(df))).apply(parse_list)

    df['combined_tags'] = df['tag_list'] + df['genre_list']

    # Sort by popularity (#reviews / #owners) and select top N games 
    df["review_count"] = pd.to_numeric(df.get('igdb_popularity', 10), errors="coerce").fillna(10)

    df = df[df['combined_tags'].map(len) >= 2].head(max_games).reset_index(drop=True)

    df['item_idx'] = np.arange(len(df))

    pass 