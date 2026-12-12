"""Càrrega del dataset, split per partit i separació de penals."""

from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from pipeline.features import FEATURE_COLUMNS

DATA_PATH = Path("data/processed/shots.csv")

# El model de joc no usa is_penalty: seria sempre 0.
OPEN_PLAY_FEATURES = [c for c in FEATURE_COLUMNS if c != "is_penalty"]


def load_shots(path: Path = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def split_by_match(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42
                   ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Divideix train/test per match_id (xuts del mateix partit no es barregen)."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(df, groups=df["match_id"]))
    return df.iloc[train_idx].copy(), df.iloc[test_idx].copy()


def split_penalties(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Retorna (xuts de joc, penals)."""
    is_pen = df["is_penalty"] == 1
    return df[~is_pen].copy(), df[is_pen].copy()
