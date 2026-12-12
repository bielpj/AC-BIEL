"""Barrido de llindars: precisió, recall i F1 de cada model segons el llindar.

Ús (des de l'arrel del projecte):
    python3 llindars.py --config exp_totes.json
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

from confusio import out_of_fold
from models.data import OPEN_PLAY_FEATURES
from models.train_iker import load_config, load_open_play

OUT_DIR = Path("reports/figures")
THRESHOLDS = np.round(np.arange(0.02, 0.62, 0.02), 2)


def sweep(df: pd.DataFrame, oof: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name in oof.columns:
        for thr in THRESHOLDS:
            pred = (oof[name] >= thr).astype(int)
            rows.append({
                "model": name,
                "llindar": thr,
                "precisio": precision_score(df["goal"], pred, zero_division=0),
                "recall": recall_score(df["goal"], pred, zero_division=0),
                "f1": f1_score(df["goal"], pred, zero_division=0),
                "gols_predits": int(pred.sum()),
            })
    return pd.DataFrame(rows)


def plot_sweep(res: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, metric, title in zip(axes, ["precisio", "recall", "f1"],
                                 ["Precisió", "Recall", "F1"]):
        for name, g in res.groupby("model"):
            ax.plot(g["llindar"], g[metric], label=name)
        ax.set_xlabel("Llindar d'xG")
        ax.set_title(f"{title} segons el llindar")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Barrido de llindars.")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    df = load_open_play(cfg)
    df = df.dropna(subset=OPEN_PLAY_FEATURES + ["statsbomb_xg"]).reset_index(drop=True)

    oof = out_of_fold(df, cfg)
    res = sweep(df, oof)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res.round(3).to_csv("reports/llindars.csv", index=False)
    plot_sweep(res, OUT_DIR / "llindars.png")

    best = res.loc[res.groupby("model")["f1"].idxmax()].set_index("model")
    print("=== Llindar que maximitza l'F1 per model ===")
    print(best[["llindar", "precisio", "recall", "f1", "gols_predits"]].round(3).to_string())
    print("\nFitxers: reports/llindars.csv, reports/figures/llindars.png")


if __name__ == "__main__":
    main()
