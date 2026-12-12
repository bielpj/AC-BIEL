"""Gràfics de l'experiment de modelatge."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_strategy_comparison(search_table: pd.DataFrame, path: Path) -> None:
    """Millor log loss calibrat de cada família, per estratègia de balanceig."""
    best = (search_table.groupby(["family", "strategy"])["val_logloss_cal"]
            .min().unstack("strategy"))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    best.plot(kind="bar", ax=ax)
    ax.set_ylabel("Log loss de validació (calibrat)")
    ax.set_title("Estratègia de balanceig per família (més baix = millor)")
    ax.tick_params(axis="x", rotation=0)
    _save(fig, path)


def plot_calibration(y, probs: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 0.8], [0, 0.8], "k--", label="Calibratge perfecte")
    for name, p in probs.items():
        frac, mean_pred = calibration_curve(y, p, n_bins=8, strategy="quantile")
        ax.plot(mean_pred, frac, marker="o", label=name)
    ax.set_xlabel("xG predit")
    ax.set_ylabel("Fracció real de gols")
    ax.set_title("Calibratge (test)")
    ax.legend(fontsize=8)
    _save(fig, path)


def plot_roc_pr(y, probs: dict, path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.plot([0, 1], [0, 1], "k--")
    for name, p in probs.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax1.plot(fpr, tpr, label=name)
        prec, rec, _ = precision_recall_curve(y, p)
        ax2.plot(rec, prec, label=name)
    ax1.set_xlabel("Falsos positius"); ax1.set_ylabel("Veritables positius")
    ax1.set_title("ROC")
    ax2.axhline(np.mean(y), color="k", linestyle="--")
    ax2.set_xlabel("Recall"); ax2.set_ylabel("Precisió")
    ax2.set_title("Precisió-recall")
    ax1.legend(fontsize=8)
    _save(fig, path)


def plot_metric_bars(table: pd.DataFrame, path: Path) -> None:
    metrics = ["log_loss", "brier", "roc_auc", "pr_auc", "ece"]
    fig, axes = plt.subplots(1, len(metrics), figsize=(4 * len(metrics), 4))
    for ax, m in zip(axes, metrics):
        ax.bar(table["model"], table[m])
        ax.set_title(m)
        ax.tick_params(axis="x", rotation=60)
    _save(fig, path)


def plot_prob_by_outcome(y, p, title: str, path: Path) -> None:
    y, p = np.asarray(y), np.asarray(p)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bins = np.linspace(0, max(p.max(), 0.01), 30)
    ax.hist(p[y == 0], bins=bins, alpha=0.6, density=True, label="No gol")
    ax.hist(p[y == 1], bins=bins, alpha=0.6, density=True, label="Gol")
    ax.set_xlabel("xG predit"); ax.set_ylabel("Densitat")
    ax.set_title(title); ax.legend()
    _save(fig, path)


def plot_abs_error(y, p, title: str, path: Path) -> None:
    y, p = np.asarray(y), np.asarray(p)
    err = np.abs(y - p)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.boxplot([err[y == 0], err[y == 1]], tick_labels=["No gol", "Gol"])
    ax.set_ylabel("|resultat - xG|")
    ax.set_title(title)
    _save(fig, path)


def plot_by_distance(distance, y, p, title: str, path: Path) -> None:
    df = pd.DataFrame({"d": distance, "y": y, "p": p})
    df["bin"] = pd.cut(df["d"], [0, 8, 12, 16, 20, 25, 30, 90])
    g = df.groupby("bin", observed=True).agg(real=("y", "mean"), predit=("p", "mean"),
                                             n=("y", "size"))
    x = np.arange(len(g))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - 0.2, g["real"], 0.4, label="Taxa real")
    ax.bar(x + 0.2, g["predit"], 0.4, label="xG mitjà")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{i}\n(n={n})" for i, n in zip(g.index, g["n"])], fontsize=8)
    ax.set_xlabel("Distància"); ax.set_title(title); ax.legend()
    _save(fig, path)


def plot_by_competition(table: pd.DataFrame, path: Path) -> None:
    x = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - 0.2, table["goal_rate"], 0.4, label="Taxa real")
    ax.bar(x + 0.2, table["mean_p"], 0.4, label="xG mitjà")
    ax.set_xticks(x)
    ax.set_xticklabels(table["competition"], rotation=15)
    ax.set_title("Taxa real vs xG per competició"); ax.legend()
    _save(fig, path)
