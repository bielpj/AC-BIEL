"""Grouped 60/20/20 split and training-set balancing.

Shots from the same match never cross partitions. Balancing is applied to the
training partition only, so validation and test keep the real goal rate.
"""

from typing import Optional, Tuple

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from pipeline.features import TARGET_COLUMN

GROUP_COLUMN = "match_id"
STRATEGIES = ("undersample", "class_weight", "none")


def split_60_20_20(
    df: pd.DataFrame, seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split shots into train, validation and test grouped by match.

    Args:
        df: Shot DataFrame with a ``match_id`` column.
        seed: Random seed for reproducibility.

    Returns:
        Tuple (train, val, test) with proportions close to 60/20/20.
    """
    outer = GroupShuffleSplit(n_splits=1, test_size=0.4, random_state=seed)
    train_idx, rest_idx = next(outer.split(df, groups=df[GROUP_COLUMN]))
    rest = df.iloc[rest_idx]

    inner = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
    val_idx, test_idx = next(inner.split(rest, groups=rest[GROUP_COLUMN]))
    return df.iloc[train_idx], rest.iloc[val_idx], rest.iloc[test_idx]


def balance_train(train: pd.DataFrame, strategy: str, seed: int = 42) -> pd.DataFrame:
    """Return the training set after applying a balancing strategy.

    Args:
        train: Training shots with a binary ``goal`` column.
        strategy: One of ``STRATEGIES``. ``"undersample"`` keeps all goals and
            an equal number of random misses. The other strategies return the
            data unchanged; class weights are handled by the models.
        seed: Random seed for the undersampling.

    Returns:
        The balanced (or unchanged) training DataFrame.

    Raises:
        ValueError: If the strategy is unknown.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown balancing strategy: {strategy}")
    if strategy != "undersample":
        return train

    goals = train.loc[train[TARGET_COLUMN] == 1]
    misses = train.loc[train[TARGET_COLUMN] == 0]
    misses_sampled = misses.sample(n=len(goals), random_state=seed)
    return pd.concat([goals, misses_sampled]).sample(frac=1, random_state=seed)


def class_weight_for(strategy: str) -> Optional[str]:
    """Map a balancing strategy to the ``class_weight`` argument of sklearn.

    Args:
        strategy: One of ``STRATEGIES``.

    Returns:
        ``"balanced"`` for the class-weight strategy, otherwise ``None``.
    """
    if strategy == "class_weight":
        return "balanced"
    return None
