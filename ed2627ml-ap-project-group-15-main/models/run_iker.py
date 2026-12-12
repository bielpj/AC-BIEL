"""Avaluació independent dels models xG: validació creuada, taules i gràfics.

Ús (des de l'arrel del projecte):
    python run.py                        # usa CONFIG d'aquest fitxer
    python run.py --config exp.json      # un JSON sobreescriu CONFIG
    python run.py --out reports/exp1     # carpeta de sortida (per defecte reports/eval)

Sortides:
    <out>/summary.csv           mitjana i desviació de cada mètrica i gols esperats vs reals
    <out>/folds.csv             mètriques per model i fold
    <out>/oof_predictions.csv   probabilitats out-of-fold de cada model
    <out>/figures/*.png         calibratge, ROC, precisió-recall, per fold, coeficients

NOTA: CONFIG és la mateixa que a train_iker.py. Si la canvies allà, canvia-la
aquí també o passa-la amb --config.
"""

import argparse
import copy
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             log_loss, precision_recall_curve, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path("data/processed/shots.csv")
N_SPLITS = 5
METRIC_COLS = ["log_loss", "brier", "roc_auc", "avg_precision"]
MODEL_NAMES = ["constant rate (dummy)", "basic logistic",
               "configurable logistic", "StatsBomb (benchmark)"]

# ============================================================================
# CONFIG (mateixa que train_iker.py). Canvia els paràmetres aquí o amb --config.
#   use / weight / C / class_weight: vegeu train_iker.py
# ============================================================================
CONFIG = {
    "features": {
        "distance":       {"type": "numeric",     "use": True,  "weight": 1.0},
        "angle_rad":      {"type": "numeric",     "use": True,  "weight": 1.0},
        "x":              {"type": "numeric",     "use": False, "weight": 1.0},
        "y":              {"type": "numeric",     "use": False, "weight": 1.0},
        "first_time":     {"type": "boolean",     "use": False, "weight": 1.0},
        "one_on_one":     {"type": "boolean",     "use": False, "weight": 1.0},
        "under_pressure": {"type": "boolean",     "use": False, "weight": 1.0},
        "body_part":      {"type": "categorical", "use": False, "weight": 1.0},
        "shot_type":      {"type": "categorical", "use": False, "weight": 1.0},
        "technique":      {"type": "categorical", "use": False, "weight": 1.0},
        "play_pattern":   {"type": "categorical", "use": False, "weight": 1.0},
    },
    "C": 1.0,
    "class_weight": None,
    "max_iter": 2000,
}

BOOLEAN = ["first_time", "one_on_one", "under_pressure"]
BASIC_FEATURES = ["distance", "angle_rad"]


# ---------------------------------------------------------------------------
# Configuració i dades
# ---------------------------------------------------------------------------
def load_config(path=None) -> dict:
    cfg = copy.deepcopy(CONFIG)
    if path:
        for key, value in json.loads(Path(path).read_text()).items():
            if key == "features":
                for feat, spec in value.items():
                    if feat not in cfg["features"]:
                        raise KeyError(f"Variable desconeguda al config: {feat}")
                    cfg["features"][feat].update(spec)
            else:
                cfg[key] = value
    return cfg


def enabled_features(cfg: dict) -> list:
    return [n for n, s in cfg["features"].items() if s["use"] and s["weight"] != 0]


def load_open_play(cfg: dict) -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df = df[df["shot_type"] != "Penalty"].reset_index(drop=True)
    for col in BOOLEAN:
        df[col] = df[col].map(lambda v: int(str(v).strip().lower() in ("1", "1.0", "true")))

    assert "statsbomb_xg" not in enabled_features(cfg), "statsbomb_xg no pot ser feature"
    missing = [f for f in enabled_features(cfg) if f not in df.columns]
    assert not missing, f"Columnes que falten al CSV: {missing}"

    needed = enabled_features(cfg) + ["goal", "match_id", "statsbomb_xg"]
    return df.dropna(subset=needed).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
class FeatureWeight(BaseEstimator, TransformerMixin):
    def __init__(self, weight: float = 1.0):
        self.weight = weight

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float) * self.weight

    def get_feature_names_out(self, input_features=None):
        return input_features


def build_basic() -> Pipeline:
    prep = ColumnTransformer([("num", StandardScaler(), BASIC_FEATURES)])
    return Pipeline([("prep", prep), ("clf", LogisticRegression(max_iter=1000))])


def build_configurable(cfg: dict) -> Pipeline:
    transformers = []
    for name, spec in cfg["features"].items():
        if not spec["use"] or spec["weight"] == 0:
            continue
        enc = (OneHotEncoder(handle_unknown="ignore", sparse_output=False)
               if spec["type"] == "categorical" else StandardScaler())
        block = Pipeline([("enc", enc), ("weight", FeatureWeight(spec["weight"]))])
        transformers.append((name, block, [name]))
    if not transformers:
        raise ValueError("No hi ha cap variable activada al CONFIG.")
    prep = ColumnTransformer(transformers)
    clf = LogisticRegression(C=cfg["C"], class_weight=cfg["class_weight"],
                             max_iter=cfg["max_iter"])
    return Pipeline([("prep", prep), ("clf", clf)])


def scores(y_true, y_prob) -> dict:
    p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1 - 1e-6)
    return {"log_loss": log_loss(y_true, p),
            "brier": brier_score_loss(y_true, p),
            "roc_auc": roc_auc_score(y_true, p),
            "avg_precision": average_precision_score(y_true, p)}


def coefficient_table(model: Pipeline) -> pd.Series:
    names = model.named_steps["prep"].get_feature_names_out()
    coefs = pd.Series(model.named_steps["clf"].coef_[0], index=names)
    return coefs.reindex(coefs.abs().sort_values(ascending=False).index)


# ---------------------------------------------------------------------------
# Validació creuada
# ---------------------------------------------------------------------------
def run_cv(df: pd.DataFrame, cfg: dict):
    """Prediccions out-of-fold i mètriques per fold, agrupat per partit."""
    oof = pd.DataFrame(np.nan, index=df.index, columns=MODEL_NAMES)
    rows = []
    builders = {
        "constant rate (dummy)": lambda: DummyClassifier(strategy="prior"),
        "basic logistic": build_basic,
        "configurable logistic": lambda: build_configurable(cfg),
    }
    gkf = GroupKFold(n_splits=N_SPLITS)
    for fold, (tr, te) in enumerate(gkf.split(df, df["goal"], groups=df["match_id"])):
        train, test = df.iloc[tr], df.iloc[te]
        for name, make in builders.items():
            model = make().fit(train, train["goal"])
            p = model.predict_proba(test)[:, 1]
            oof.loc[test.index, name] = p
            rows.append({"model": name, "fold": fold, **scores(test["goal"], p)})

        # StatsBomb xG només com a benchmark, mai com a feature
        sb = test["statsbomb_xg"]
        oof.loc[test.index, "StatsBomb (benchmark)"] = sb
        rows.append({"model": "StatsBomb (benchmark)", "fold": fold,
                     **scores(test["goal"], sb)})

    assert not oof.isna().any().any(), "Falten prediccions out-of-fold"
    return oof, pd.DataFrame(rows)


def summarise(folds: pd.DataFrame, oof: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    summary = folds.groupby("model")[METRIC_COLS].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary["expected_goals"] = oof.sum()
    summary["actual_goals"] = int(df["goal"].sum())
    summary["expected_minus_actual"] = summary["expected_goals"] - summary["actual_goals"]
    return summary.sort_values("log_loss_mean").round(4)


# ---------------------------------------------------------------------------
# Gràfics
# ---------------------------------------------------------------------------
def plot_calibration(df, oof, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 0.8], [0, 0.8], "k--", label="Calibratge perfecte")
    for name in MODEL_NAMES:
        frac, mean_pred = calibration_curve(df["goal"], oof[name], n_bins=10, strategy="quantile")
        ax.plot(mean_pred, frac, marker="o", label=name)
    ax.set_xlabel("xG predit (mitjana per tram)")
    ax.set_ylabel("Fracció real de gols")
    ax.set_title("Calibratge (out-of-fold, sense penals)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_roc(df, oof, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", label="Atzar")
    for name in MODEL_NAMES:
        fpr, tpr, _ = roc_curve(df["goal"], oof[name])
        ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(df['goal'], oof[name]):.3f})")
    ax.set_xlabel("Taxa de falsos positius")
    ax.set_ylabel("Taxa de veritables positius")
    ax.set_title("Corba ROC (out-of-fold)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_precision_recall(df, oof, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    base = df["goal"].mean()
    ax.axhline(base, color="k", linestyle="--", label=f"Atzar ({base:.3f})")
    for name in MODEL_NAMES:
        prec, rec, _ = precision_recall_curve(df["goal"], oof[name])
        ap = average_precision_score(df["goal"], oof[name])
        ax.plot(rec, prec, label=f"{name} (AP={ap:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precisió")
    ax.set_title("Precisió-recall (out-of-fold)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_folds(folds: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, metric, title in zip(axes, ["log_loss", "avg_precision"],
                                 ["Log loss (més baix = millor)",
                                  "Average precision (més alt = millor)"]):
        for name in MODEL_NAMES:
            g = folds[folds["model"] == name].sort_values("fold")
            ax.plot(g["fold"], g[metric], marker="o", label=name)
        ax.set_xlabel("Fold")
        ax.set_xticks(range(N_SPLITS))
        ax.set_title(title)
    axes[0].legend(fontsize=8)
    fig.suptitle("Mètriques per fold (GroupKFold per partit)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_coefficients(model: Pipeline, path: Path, top: int = 15) -> None:
    coefs = coefficient_table(model).head(top)[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.4 * len(coefs) + 1.5))
    ax.barh(coefs.index, coefs.values,
            color=["#d62728" if v < 0 else "#2ca02c" for v in coefs.values])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Coeficient (verd: augmenta la probabilitat de gol)")
    ax.set_title("Model configurable: coeficients més grans")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Avalua els models xG.")
    parser.add_argument("--config", default=None, help="JSON que sobreescriu CONFIG")
    parser.add_argument("--out", default="reports/eval", help="Carpeta de sortida")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out = Path(args.out)
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    df = load_open_play(cfg)
    print(f"Xuts de joc: {len(df)} ({df['match_id'].nunique()} partits), "
          f"taxa de gol {df['goal'].mean():.2%}")
    print("Variables activades:", {k: v["weight"] for k, v in cfg["features"].items() if v["use"]}, "\n")

    oof, folds = run_cv(df, cfg)
    summary = summarise(folds, oof, df)

    print(f"=== CV {N_SPLITS} folds agrupada per partit ===")
    print(summary.to_string())

    summary.to_csv(out / "summary.csv")
    folds.round(4).to_csv(out / "folds.csv", index=False)
    oof.to_csv(out / "oof_predictions.csv")
    (out / "config_used.json").write_text(json.dumps(cfg, indent=2))

    plot_calibration(df, oof, figs / "calibracio.png")
    plot_roc(df, oof, figs / "roc.png")
    plot_precision_recall(df, oof, figs / "precision_recall.png")
    plot_folds(folds, figs / "metriques_per_fold.png")

    full = build_configurable(cfg).fit(df, df["goal"])
    plot_coefficients(full, figs / "coeficients.png")

    print(f"\nResultats a {out}/")


if __name__ == "__main__":
    main()
