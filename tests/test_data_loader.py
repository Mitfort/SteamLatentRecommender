import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.training import data_loader

def test_download_steam_data_extracts_json_and_reuses_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    games = [{"steam_appid": 10, "name": "Wiedźmin", "tags": ["RPG"]}]
    archive = tmp_path / "mirror.json.gz"
    with gzip.open(archive, "wt", encoding="utf-8") as stream:
        json.dump(games, stream, ensure_ascii=False)
    monkeypatch.setattr(data_loader, "PUBLIC_STEAM_MIRROR_URL", archive.as_uri())
    raw_dir = tmp_path / "raw"

    # Act
    downloaded = data_loader.download_steam_data(raw_dir)
    archive.unlink()
    cached = data_loader.download_steam_data(raw_dir)

    # Assert
    assert cached == downloaded == raw_dir / "steamdb.json"
    assert json.loads(cached.read_text(encoding="utf-8")) == games
    assert not (raw_dir / "steamdb.min.json.gz").exists()


def test_build_features_and_interactions_matches_saved_catalog(tmp_path: Path) -> None:
    # Arrange
    games = [
        {
            "steam_appid": 100 + i,
            "name": f"Game {i}",
            "tags": ["Action" if i % 2 == 0 else "Puzzle"],
            "genres": ["Indie"],
            "price_final_usd": 299 + i * 100,
            "gg_score": 60 + i,
        }
        for i in range(20)
    ]
    raw_file = tmp_path / "games.json"
    records = [*games, games[0], {**games[0], "steam_appid": 999, "name": None}]
    raw_file.write_text(json.dumps(records), encoding="utf-8")
    processed = tmp_path / "processed"

    # Act
    catalog, features, interactions = data_loader.build_features_and_interactions(
        raw_file, processed_dir=processed, num_top_tags=3, seed=42
    )

    # Assert
    assert set(catalog.app_id) == set(range(100, 120))
    np.testing.assert_array_equal(catalog.item_idx, np.arange(20))
    game_row = catalog.loc[catalog["app_id"] == 100].iloc[0]
    assert float(game_row["price"]) == pytest.approx(2.99)
    assert float(game_row["score"]) == 60
    assert features.shape == (20, 5)  # Three tags, price and score.
    assert features.dtype == np.float32
    assert np.isfinite(features).all()
    tag_vectors = features[catalog.set_index("app_id").loc[[100, 101, 102], "item_idx"], :3]
    np.testing.assert_array_equal(tag_vectors.sum(axis=1), [2, 2, 2])
    np.testing.assert_array_equal(tag_vectors[0], tag_vectors[2])
    assert not np.array_equal(tag_vectors[0], tag_vectors[1])

    histories = interactions.groupby("user_id").size()
    assert len(histories) == 4000
    assert histories.between(6, 17).all()
    assert not interactions.duplicated(["user_id", "item_idx"]).any()
    assert interactions.item_idx.isin(catalog.item_idx).all()
    np.testing.assert_array_equal(np.load(processed / "item_features.npy"), features)
    pd.testing.assert_frame_equal(pd.read_parquet(processed / "games_metadata.parquet"), catalog)
    pd.testing.assert_frame_equal(pd.read_parquet(processed / "interactions.parquet"), interactions)
