import gzip
import json 
import logging
import shutil
import urllib.request

from pathlib import Path

import numpy as np
import pandas as pd 
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler

from src.config import settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

PUBLIC_STEAM_MIRROR_URL = (
    "https://github.com/leinstay/steamdb/releases/latest/download/steamdb.min.json.gz"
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

    compressed_file = raw_dir / "steamdb.min.json.gz"
    logger.info(f"Downloading raw steam data from {PUBLIC_STEAM_MIRROR_URL} to {target_file}...")

    try:
        urllib.request.urlretrieve(PUBLIC_STEAM_MIRROR_URL, compressed_file)
        with gzip.open(compressed_file, "rb") as source, open(target_file, "wb") as target:
            shutil.copyfileobj(source, target)
        compressed_file.unlink(missing_ok=True)
        logger.info(f"Successfully downloaded raw steam data to {target_file}.")
    except Exception as e:
        compressed_file.unlink(missing_ok=True)
        target_file.unlink(missing_ok=True)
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

    # Compatibility aliases for current SteamDB release schema.
    if "sid" not in df:
        df["sid"] = df["steam_appid"] if "steam_appid" in df else np.nan

    if "igdb_popularity" not in df:
        df["igdb_popularity"] = (
            df["steam_reviews_count"] if "steam_reviews_count" in df else 10.0
        )

    if "current_price" not in df:
        if "price_final_usd" in df:
            df["current_price"] = pd.to_numeric(df["price_final_usd"], errors="coerce") / 100.0
        else:
            df["current_price"] = 30.0

    if "igdb_score" not in df:
        df["igdb_score"] = df["gg_score"] if "gg_score" in df else 50.0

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
    df["review_count"] = pd.to_numeric(
        df["igdb_popularity"] if "igdb_popularity" in df else pd.Series(10.0, index=df.index),
        errors="coerce",
    ).fillna(10.0)

    df = df[df['combined_tags'].map(len) >= 2].head(max_games).reset_index(drop=True)

    df['item_idx'] = np.arange(len(df))

    # 1. Multi-hot encode tags and genres
    all_tags = pd.Series([tag for tags in df["combined_tags"] for tag in tags])
    top_tags = all_tags.value_counts().head(num_top_tags).index.tolist()

    filtered_tags = df['combined_tags'].apply(lambda tags: [t for t in tags if t in top_tags])

    mlb = MultiLabelBinarizer(classes=top_tags, sparse_output=False)

    tag_matrix = np.asarray(mlb.fit_transform(filtered_tags), dtype=np.float32)

    # 2. Numerical features (price, review_count, release_year)

    price_series = pd.to_numeric(
        df["current_price"] if "current_price" in df else pd.Series(30.0, index=df.index),
        errors="coerce",
    ).fillna(30.0)
    score_series = pd.to_numeric(
        df["igdb_score"] if "igdb_score" in df else pd.Series(50.0, index=df.index),
        errors="coerce",
    ).fillna(50.0)

    price = price_series.to_numpy(dtype=np.float64)
    score = score_series.to_numpy(dtype=np.float64)
    num_features = np.column_stack([np.log1p(np.clip(price, 0, 400)), score / 100.0])

    scaler = StandardScaler()
    num_features_scaled = scaler.fit_transform(num_features).astype(np.float32)

    ## Merge features into a single DataFrame
    item_features = np.hstack([tag_matrix, num_features_scaled]).astype(np.float32)

    ## Prepare metadata for API / UI
    image_url = (
        df["image"]
        if "image" in df
        else df["sid"].apply(
            lambda sid: f"https://cdn.akamai.steamstatic.com/steam/apps/{sid}/header.jpg"
        )
    )
    
    metadata_df = pd.DataFrame({
        "item_idx": df["item_idx"],
        "app_id": df["sid"],
        "name": df["name"],
        "tags": df["combined_tags"].apply(lambda x: ", ".join(list(dict.fromkeys(x)))[:6]),
        "price": np.round(np.clip(price, 0, 400), 2),
        "score": np.round(score, 1),
        "image_url": image_url,
    })

    # 3. Generate user-game interactions based on tag co-occurrence
    # Simulate 4000 users 
    num_users = 4000
    interactions = []

    norm_tags = tag_matrix / (np.linalg.norm(tag_matrix, axis=1, keepdims=True) + 1e-10)

    for user_id in range(num_users):
        anchor_idx = rng.integers(0, len(df))

        sims = norm_tags @ norm_tags[anchor_idx]

        # The higher the similarity, the more likely the user has interacted with the game
        logits = sims * 6.0 + (score / 100.0) * 1.5 + rng.normal(0, 0.4, size=len(df))
        probs = np.exp(logits - np.max(logits))

        probs /= probs.sum()

        n_liked = int(rng.integers(6, 18))
        liked_items = rng.choice(len(df), size=n_liked, replace=False, p=probs)

        for item_idx in liked_items:
            interactions.append((user_id, int(item_idx)))
        
    interactions_df = pd.DataFrame(interactions, columns=["user_id", "item_idx"])

    # Save processed data
    np.save(processed_dir / "item_features.npy", item_features)
    metadata_df.to_parquet(processed_dir / "games_metadata.parquet", index=False)
    interactions_df.to_parquet(processed_dir / "interactions.parquet", index=False)

    logger.info(f"Processed data saved to {processed_dir}.")

    return metadata_df, item_features, interactions_df

if __name__ == "__main__":
    raw_path = download_steam_data()
    build_features_and_interactions(raw_path)