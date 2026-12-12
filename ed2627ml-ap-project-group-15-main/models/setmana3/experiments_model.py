"""Modelling experiment: noise filter, grouped split, grid search, calibration, tests and outputs."""

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss

from pipeline.config import PROJECT_ROOT
from pipeline.features import TARGET_COLUMN
from models.setmana3.evaluacio_models import PlattCalibrator, evaluate
from pipeline.modeling.matrix import FeatureMatrix
from models.setmana3.models import GRIDS, expand_grid
from pipeline.modeling.plots import (
    plot_abs_error,
    plot_by_competition,
    plot_by_distance,
    plot_calibration,
    plot_metric_bars,
    plot_prob_by_outcome,
    plot_roc_pr,
    plot_strategy_comparison,
)
from pipeline.modeling.splits import (
    STRATEGIES,
    balance_train,
    class_weight_for,
    split_60_20_20,
)

SEED = 42
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs"

# Logistic regression gets the non-linear geometry terms; trees and KNN do not need them.
FAMILY_FEATURES = {
    "logreg": "nonlinear",
    "knn": "plain",
    "random_forest": "plain",
    "gradient_boosting": "plain",
    "svm": "plain", 
    "decision_tree": "plain",
    "naive_bayes": "plain",
}


def fit_candidate(
    family: str,
    params: Dict[str, Any],
    strategy: str,
    train: pd.DataFrame,
    val: pd.DataFrame,
) -> Dict[str, Any]:
    """Fit one configuration on train and calibrate it on validation.

    Args:
        family: Key of ``GRIDS``.
        params: Hyperparameters for this family.
        strategy: Balancing strategy from ``STRATEGIES``.
        train: Training shots (unbalanced).
        val: Validation shots (unbalanced, real goal rate).

    Returns:
        Dictionary with the fitted ``model``, the ``calibrator`` and the
        fitted ``features`` builder.
    """
    feature_key = FAMILY_FEATURES[family]
    features = FeatureMatrix(nonlinear=(feature_key == "nonlinear")).fit(train)

    train_bal = balance_train(train, strategy, SEED)
    factory, _ = GRIDS[family]
    model = factory(params, class_weight_for(strategy))
    model.fit(features.transform(train_bal), train_bal[TARGET_COLUMN].to_numpy())

    p_val = model.predict_proba(features.transform(val))[:, 1]
    calibrator = PlattCalibrator().fit(p_val, val[TARGET_COLUMN].to_numpy())
    return {"model": model, "calibrator": calibrator, "features": features}


class ModellingExperiment:
    """Run the full modelling experiment on the processed shot dataset.

    Attributes:
        shots: Processed shot DataFrame, as written by ``ShotPipeline``.
        output_dir: Folder for tables, figures and the run summary.
    """

    def __init__(self, shots: pd.DataFrame, output_dir: Path = DEFAULT_OUTPUT) -> None:
        """Store the input data and the output location.

        Args:
            shots: Processed shot DataFrame.
            output_dir: Folder where results are written.
        """
        self.shots = shots
        self.output_dir = Path(output_dir)
        self.data = shots
        self.train = shots
        self.val = shots
        self.test = shots
        self.candidates: List[Dict[str, Any]] = []

    def prepare(self) -> None:
        """Remove penalties as noise and create the grouped 60/20/20 split."""
        self.penalties_removed = int((self.shots["is_penalty"] == 1).sum())
        self.data = self.shots.loc[self.shots["is_penalty"] == 0].copy()
        self.train, self.val, self.test = split_60_20_20(self.data, SEED)

    def search(self) -> pd.DataFrame:
        """Fit every family, balancing strategy and grid point on the training data.

        Selection uses calibrated validation log-loss. The calibrator is fitted
        on the same validation rows, which is slightly optimistic, but it has
        only two parameters.

        Returns:
            Table with one row per candidate, sorted by calibrated log-loss.
        """
        rows: List[Dict[str, Any]] = []
        candidates: List[Dict[str, Any]] = []
        y_val = self.val[TARGET_COLUMN].to_numpy()

        for strategy in STRATEGIES:
            for family in GRIDS:
                _, grid = GRIDS[family]
                for params in expand_grid(grid):
                    cand = fit_candidate(family, params, strategy, self.train, self.val)
                    p_raw = cand["model"].predict_proba(cand["features"].transform(self.val))[:, 1]
                    p_cal = cand["calibrator"].transform(p_raw)

                    cand.update({"family": family, "strategy": strategy, "params": params})
                    candidate_id = len(candidates)
                    candidates.append(cand)
                    rows.append(
                        {
                            "candidate": candidate_id,
                            "family": family,
                            "strategy": strategy,
                            "params": json.dumps(params),
                            "val_logloss_raw": log_loss(y_val, p_raw),
                            "val_logloss_cal": log_loss(y_val, p_cal),
                            "val_brier_cal": brier_score_loss(y_val, p_cal),
                        }
                    )

        self.candidates = candidates
        return pd.DataFrame(rows).sort_values("val_logloss_cal").reset_index(drop=True)

    def best_per_family(self, search_table: pd.DataFrame) -> Dict[str, int]:
        """Pick the best candidate id for each family from the search table.

        Args:
            search_table: Output of ``search``, sorted by calibrated log-loss.

        Returns:
            Mapping from family name to candidate id.
        """
        best: Dict[str, int] = {}
        for family in GRIDS:
            family_rows = search_table.loc[search_table["family"] == family]
            best[family] = int(family_rows.iloc[0]["candidate"])
        return best

    @staticmethod
    def _row(name: str, strategy: str, params: str, y: np.ndarray, p: np.ndarray) -> Dict[str, Any]:
        """Build one results row with metrics.

        Args:
            name: Model or baseline name.
            strategy: Balancing strategy, or ``"-"``.
            params: Serialised hyperparameters, or ``"-"``.
            y: True labels.
            p: Predicted probabilities.

        Returns:
            Dictionary with identifiers and metrics.
        """
        return {"model": name, "strategy": strategy, "params": params, **evaluate(y, p)}

    def evaluate_test(self, best_ids: Dict[str, int]) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
        """Score the best model of each family, plus two references, on the test set.

        References: a constant predictor (training goal rate) and StatsBomb's
        own xG, which is never used as a model input.

        Args:
            best_ids: Output of ``best_per_family``.

        Returns:
            Tuple (results table, mapping from name to calibrated probabilities).
        """
        y_test = self.test[TARGET_COLUMN].to_numpy()
        train_rate = float(self.train[TARGET_COLUMN].mean())
        rows: List[Dict[str, Any]] = []
        probs: Dict[str, np.ndarray] = {}

        constant = np.full(len(y_test), train_rate)
        rows.append(self._row("baseline_constant", "-", "-", y_test, constant))
        probs["baseline_constant"] = constant

        statsbomb = (
            pd.to_numeric(self.test["statsbomb_xg"], errors="coerce")
            .fillna(train_rate)
            .to_numpy()
        )
        rows.append(self._row("statsbomb_xg", "-", "-", y_test, statsbomb))
        probs["statsbomb_xg"] = statsbomb

        for family, candidate_id in best_ids.items():
            cand = self.candidates[candidate_id]
            p_raw = cand["model"].predict_proba(cand["features"].transform(self.test))[:, 1]
            p_cal = cand["calibrator"].transform(p_raw)
            rows.append(
                self._row(family, cand["strategy"], json.dumps(cand["params"]), y_test, p_cal)
            )
            probs[family] = p_cal

        return pd.DataFrame(rows), probs

    def out_of_distribution(
        self, best_ids: Dict[str, int]
    ) -> Tuple[pd.DataFrame, Dict[str, np.ndarray], pd.DataFrame]:
        """Train on La Liga only and test on every World Cup shot.

        Args:
            best_ids: Output of ``best_per_family``.

        Returns:
            Tuple (results table, probabilities, World Cup DataFrame).
        """
        is_world_cup = self.data["competition"].str.contains("World Cup")
        league = self.data.loc[~is_world_cup]
        world_cup = self.data.loc[is_world_cup]
        league_train, league_val, _ = split_60_20_20(league, SEED)

        y_wc = world_cup[TARGET_COLUMN].to_numpy()
        rows: List[Dict[str, Any]] = []
        probs: Dict[str, np.ndarray] = {}

        for family, candidate_id in best_ids.items():
            cand_config = self.candidates[candidate_id]
            cand = fit_candidate(
                family,
                cand_config["params"],
                cand_config["strategy"],
                league_train,
                league_val,
            )
            p_raw = cand["model"].predict_proba(cand["features"].transform(world_cup))[:, 1]
            p_cal = cand["calibrator"].transform(p_raw)
            rows.append(
                self._row(
                    family,
                    cand_config["strategy"],
                    json.dumps(cand_config["params"]),
                    y_wc,
                    p_cal,
                )
            )
            probs[family] = p_cal

        return pd.DataFrame(rows), probs, world_cup

    def per_competition(self, y: np.ndarray, p: np.ndarray) -> pd.DataFrame:
        """Break down test metrics by competition.

        Args:
            y: True labels of the test set.
            p: Calibrated probabilities of the chosen model on the test set.

        Returns:
            One row per competition with sizes, rates and metrics.
        """
        rows: List[Dict[str, Any]] = []
        competitions = self.test["competition"].to_numpy()
        for competition in sorted(set(competitions)):
            mask = competitions == competition
            rows.append(
                {
                    "competition": competition,
                    "n": int(mask.sum()),
                    "goal_rate": float(y[mask].mean()),
                    "mean_p": float(p[mask].mean()),
                    **evaluate(y[mask], p[mask]),
                }
            )
        return pd.DataFrame(rows)

    def write_outputs(
        self,
        search_table: pd.DataFrame,
        test_table: pd.DataFrame,
        ood_table: pd.DataFrame,
        competition_table: pd.DataFrame,
        best_family: str,
        best_ids: Dict[str, int],
    ) -> Dict[str, Any]:
        """Write result tables and the run summary to ``output_dir``.

        Args:
            search_table: Validation search results.
            test_table: In-distribution test results.
            ood_table: La Liga to World Cup results.
            competition_table: Per-competition breakdown.
            best_family: Family chosen on validation.
            best_ids: Best candidate id per family.

        Returns:
            The summary dictionary that was written.
        """
        self.output_dir.mkdir(parents=True, exist_ok=True)
        search_table.to_csv(self.output_dir / "search_validation.csv", index=False)
        test_table.to_csv(self.output_dir / "test_results.csv", index=False)
        ood_table.to_csv(self.output_dir / "ood_results.csv", index=False)
        competition_table.to_csv(self.output_dir / "per_competition.csv", index=False)

        summary = {
            "penalties_removed": self.penalties_removed,
            "rows_used": int(len(self.data)),
            "split_sizes": {
                "train": int(len(self.train)),
                "val": int(len(self.val)),
                "test": int(len(self.test)),
            },
            "best_family_validation": best_family,
            "best_params": self.candidates[best_ids[best_family]]["params"],
            "best_strategy": self.candidates[best_ids[best_family]]["strategy"],
        }
        with (self.output_dir / "run_summary.json").open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, ensure_ascii=False)
        return summary

    def write_figures(
        self,
        search_table: pd.DataFrame,
        test_table: pd.DataFrame,
        ood_table: pd.DataFrame,
        test_probs: Dict[str, np.ndarray],
        best_family: str,
        competition_table: pd.DataFrame,
    ) -> None:
        """Save every figure of the experiment to ``output_dir/figures``.

        Args:
            search_table: Validation search results.
            test_table: In-distribution test results.
            ood_table: La Liga to World Cup results.
            test_probs: Calibrated test probabilities per model.
            best_family: Family chosen on validation.
            competition_table: Per-competition breakdown.
        """
        figures = self.output_dir / "figures"
        figures.mkdir(parents=True, exist_ok=True)
        y_test = self.test[TARGET_COLUMN].to_numpy()
        p_best = test_probs[best_family]
        distance = self.test["distance"].to_numpy()

        plot_strategy_comparison(search_table, figures / "strategy_comparison.png")
        plot_calibration(y_test, test_probs, figures / "calibration_test.png")
        plot_roc_pr(y_test, test_probs, figures / "roc_pr_test.png")
        plot_metric_bars(test_table, figures / "metrics_test.png")
        plot_metric_bars(ood_table, figures / "metrics_ood.png")
        plot_prob_by_outcome(y_test, p_best, f"{best_family}: probabilitat per resultat", figures / "prob_by_outcome.png")
        plot_abs_error(y_test, p_best, f"{best_family}: error absolut", figures / "abs_error.png")
        plot_by_distance(distance, y_test, p_best, f"{best_family}: per distància", figures / "by_distance.png")
        plot_by_competition(competition_table, figures / "by_competition.png")

    def run(self) -> Dict[str, Any]:
        """Run the whole experiment and write all outputs.

        Returns:
            The run summary dictionary.
        """
        self.prepare()
        search_table = self.search()
        best_ids = self.best_per_family(search_table)
        best_family = str(search_table.iloc[0]["family"])

        test_table, test_probs = self.evaluate_test(best_ids)
        ood_table, _, _ = self.out_of_distribution(best_ids)
        y_test = self.test[TARGET_COLUMN].to_numpy()
        competition_table = self.per_competition(y_test, test_probs[best_family])

        summary = self.write_outputs(
            search_table, test_table, ood_table, competition_table, best_family, best_ids
        )
        self.write_figures(
            search_table, test_table, ood_table, test_probs, best_family, competition_table
        )
        return summary
