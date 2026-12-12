"""Numeric design matrix for scikit-learn models.

The layout learned on the training data is stored, so validation and test
sets always get the same columns, in the same order.
"""

from typing import List

import numpy as np
import pandas as pd

CATEGORICAL_COLUMNS = ("body_part", "shot_type", "technique", "play_pattern")
BOOLEAN_COLUMNS = ("first_time", "one_on_one", "under_pressure")
BASE_NUMERIC_COLUMNS = ("x", "y", "distance", "angle_rad")


class FeatureMatrix:
    """Build model inputs from shot rows and keep the training column layout.

    Attributes:
        nonlinear: If True, adds non-linear geometry terms (used by logistic
            regression, which cannot model curvature on its own).
        columns_: Column order learned from the training data.
    """

    def __init__(self, nonlinear: bool = False) -> None:
        """Initialise the matrix builder.

        Args:
            nonlinear: Whether to add non-linear geometry terms.
        """
        self.nonlinear = nonlinear
        self.columns_: List[str] = []

    def _base(self, df: pd.DataFrame) -> pd.DataFrame:
        """Build the unaligned feature table for one DataFrame.

        Args:
            df: Shot DataFrame with the processed feature columns.

        Returns:
            DataFrame of numeric features, with one-hot categorical columns.
        """
        out = pd.DataFrame(index=df.index)
        for column in BASE_NUMERIC_COLUMNS:
            out[column] = df[column].astype(float)
        for column in BOOLEAN_COLUMNS:
            out[column] = df[column].astype(int)

        if self.nonlinear:
            out["log_distance"] = np.log1p(df["distance"])
            out["distance_sq"] = df["distance"] ** 2
            out["angle_sq"] = df["angle_rad"] ** 2
            out["distance_x_angle"] = df["distance"] * df["angle_rad"]

        dummies = pd.get_dummies(df[list(CATEGORICAL_COLUMNS)].astype(str), dtype=int)
        return pd.concat([out, dummies], axis=1)

    def fit(self, train: pd.DataFrame) -> "FeatureMatrix":
        """Learn the column layout from the training data.

        Args:
            train: Training shots.

        Returns:
            The fitted builder.
        """
        self.columns_ = list(self._base(train).columns)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return features aligned to the training layout.

        Categories unseen in training are dropped, and categories missing
        from ``df`` are filled with zeros.

        Args:
            df: Shot DataFrame to transform.

        Returns:
            Numeric DataFrame with columns in the training order.
        """
        return self._base(df).reindex(columns=self.columns_, fill_value=0)
