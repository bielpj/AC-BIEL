"""Matrius de confusió dels models xG (prediccions out-of-fold).

Compara els models de train.py (baseline, logística completa, boosting) i de
train_iker.py (basic, configurable), amb StatsBomb com a referència.

Ús (des de l'arrel del projecte):
    python3 confusio.py
    python3 confusio.py --config exp_totes.json --threshold 0.2
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import GroupKFold

from models.data import OPEN_PLAY_FEATURES
from models.train import MODELS as OUR_MODELS
from models.train_iker import build_basic, build_configurable, load_config, load_open_play

N_SPLITS = 5
OUT_DIR = Path("reports/figures")


def out_of_fold(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Probabilitat out-of-fold de cada model (CV agrupada per partit)."""
    # (constructor, columnes que usa; None = tot el DataFrame)
    builders = {
        "baseline (model inicial)": (OUR_MODELS["baseline (dist+angle)"], OPEN_PLAY_FEATURES),
        "logística completa (model inicial)": (OUR_MODELS["logistica completa"], OPEN_PLAY_FEATURES),
        "gradient boosting (model inicial)": (OUR_MODELS["gradient boosting"], OPEN_PLAY_FEATURES),
        "basic (2n model)": (build_basic, None),
        "configurable (2n model)": (lambda: build_configurable(cfg), None),
    }
    oof = pd.DataFrame(np.nan, index=df.index, columns=list(builders))
    gkf = GroupKFold(n_splits=N_SPLITS)
    for tr, te in gkf.split(df, df["goal"], groups=df["match_id"]):
        train, test = df.iloc[tr], df.iloc[te]
        for name, (make, cols) in builders.items():
            X_tr = train if cols is None else train[cols]
            X_te = test if cols is None else test[cols]
            model = make().fit(X_tr, train["goal"])
            oof.loc[test.index, name] = model.predict_proba(X_te)[:, 1]
    oof["StatsBomb (benchmark)"] = df["statsbomb_xg"]   # només com a referència
    return oof


def confusion_table(df: pd.DataFrame, oof: pd.DataFrame, thr: float) -> pd.DataFrame:
    rows = []
    for name in oof.columns:
        pred = (oof[name] >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(df["goal"], pred, labels=[0, 1]).ravel()
        rows.append({
            "model": name, "TN": tn, "FP": fp, "FN": fn, "TP": tp,
            "accuracy": (tn + tp) / len(df),
            "precisio": precision_score(df["goal"], pred, zero_division=0),
            "recall": recall_score(df["goal"], pred, zero_division=0),
            "f1": f1_score(df["goal"], pred, zero_division=0),
        })
    return pd.DataFrame(rows).set_index("model").round(3)


def plot_confusions(df: pd.DataFrame, oof: pd.DataFrame, thr: float, path: Path) -> None:
    n = len(oof.columns)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 4 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax, name in zip(axes, oof.columns):
        pred = (oof[name] >= thr).astype(int)
        cm = confusion_matrix(df["goal"], pred, labels=[0, 1])
        ConfusionMatrixDisplay(cm, display_labels=["No gol", "Gol"]).plot(
            ax=ax, cmap="Blues", values_format="d", colorbar=False)
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("Predit")
        ax.set_ylabel("Real")
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle(f"Matrius de confusió (out-of-fold, sense penals) — llindar xG ≥ {thr}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Matrius de confusió dels models xG.")
    parser.add_argument("--config", default=None, help="JSON de CONFIG (p. ex. exp_totes.json)")
    parser.add_argument("--threshold", type=float, default=0.2, help="Llindar principal")
    args = parser.parse_args()

    cfg = load_config(args.config)
    df = load_open_play(cfg)
    df = df.dropna(subset=OPEN_PLAY_FEATURES + ["statsbomb_xg"]).reset_index(drop=True)
    print(f"Xuts de joc: {len(df)} | taxa de gol {df['goal'].mean():.2%}")
    print(f"Accuracy de 'mai gol': {1 - df['goal'].mean():.2%}\n")

    oof = out_of_fold(df, cfg)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for thr in sorted({0.5, args.threshold}):
        table = confusion_table(df, oof, thr)
        print(f"=== Llindar {thr} ===")
        print(table.to_string(), "\n")
        table.to_csv(f"reports/confusio_{thr}.csv")
        plot_confusions(df, oof, thr, OUT_DIR / f"confusio_{thr}.png")

    print("Gràfics a reports/figures/confusio_*.png")


if __name__ == "__main__":
    main()
