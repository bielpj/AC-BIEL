"""Setmana 2: comparació de models xG amb validació creuada per partit.

Ús (des de l'arrel del projecte):
    python -m models.train

Sortides:
    reports/w2_metriques.csv      mètriques per model (mitjana i desv. entre folds)
    reports/w2_errors.csv         pitjors errors del millor model
    reports/figures/calibracio.png
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from models.data import OPEN_PLAY_FEATURES, load_shots, split_penalties

N_SPLITS = 5
REPORTS_DIR = Path("reports")
FIGURES_DIR = REPORTS_DIR / "figures"

CATEGORICAL = ["body_part", "shot_type", "technique", "play_pattern"]
BOOLEAN = ["first_time", "one_on_one", "under_pressure"]
NUMERIC = ["x", "y", "distance", "angle_rad", "is_open_play"]


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
def build_baseline() -> Pipeline:
    return Pipeline([
        ("prep", ColumnTransformer([("num", StandardScaler(), ["distance", "angle_rad"])])),
        ("clf", LogisticRegression(max_iter=1000)),
    ])


def build_logistic_full() -> Pipeline:
    prep = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC + BOOLEAN),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("prep", prep), ("clf", LogisticRegression(max_iter=2000))])


def build_gradient_boosting() -> Pipeline:
    prep = ColumnTransformer([
        ("num", "passthrough", NUMERIC + BOOLEAN),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])
    clf = HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=200, max_depth=4, random_state=42
    )
    return Pipeline([("prep", prep), ("clf", clf)])


MODELS = {
    "baseline (dist+angle)": build_baseline,
    "logistica completa": build_logistic_full,
    "gradient boosting": build_gradient_boosting,
}


# --------------------------------------------------------------------------
# Mètriques i validació
# --------------------------------------------------------------------------
def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in BOOLEAN:
        df[col] = df[col].astype(int)
    return df


def metrics(y_true, y_prob) -> dict:
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1 - 1e-6)
    return {
        "log_loss": log_loss(y_true, y_prob),
        "brier": brier_score_loss(y_true, y_prob),
        "auc": roc_auc_score(y_true, y_prob),
    }


def cross_validate(df_play: pd.DataFrame):
    """CV agrupada per partit. Retorna prediccions out-of-fold i mètriques per fold."""
    gkf = GroupKFold(n_splits=N_SPLITS)
    oof = pd.DataFrame(np.nan, index=df_play.index, columns=list(MODELS))
    fold_rows = []

    splits = gkf.split(df_play, df_play["goal"], groups=df_play["match_id"])
    for fold, (tr, te) in enumerate(splits):
        train, test = df_play.iloc[tr], df_play.iloc[te]
        for name, builder in MODELS.items():
            model = builder().fit(train[OPEN_PLAY_FEATURES], train["goal"])
            p = model.predict_proba(test[OPEN_PLAY_FEATURES])[:, 1]
            oof.loc[test.index, name] = p
            fold_rows.append({"model": name, "fold": fold, **metrics(test["goal"], p)})
        # Benchmark: xG de StatsBomb sobre els mateixos xuts (mai com a feature)
        fold_rows.append({"model": "StatsBomb (benchmark)", "fold": fold,
                          **metrics(test["goal"], test["statsbomb_xg"])})

    return oof, pd.DataFrame(fold_rows)


# --------------------------------------------------------------------------
# Evidència: calibratge i errors
# --------------------------------------------------------------------------
def plot_calibration(df_play: pd.DataFrame, oof: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 0.8], [0, 0.8], "k--", label="Calibratge perfecte")
    series = {name: oof[name] for name in oof.columns}
    series["StatsBomb (benchmark)"] = df_play["statsbomb_xg"]
    for name, p in series.items():
        frac, mean_pred = calibration_curve(
            df_play["goal"], p, n_bins=10, strategy="quantile"
        )
        ax.plot(mean_pred, frac, marker="o", label=name)
    ax.set_xlabel("xG predit (mitjana per tram)")
    ax.set_ylabel("Fracció real de gols")
    ax.set_title("Corba de calibratge (out-of-fold, sense penals)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)



def worst_errors(df_play: pd.DataFrame, oof: pd.DataFrame, model_name: str, k: int = 10):
    cols = ["shot_id", "match_id", "competition", "player", "x", "y",
            "distance", "angle_rad", "body_part", "play_pattern", "goal"]
    d = df_play[cols].copy()
    d["xg_model"] = oof[model_name]
    d["xg_statsbomb"] = df_play["statsbomb_xg"]
    goals_missed = d[d["goal"] == 1].nsmallest(k, "xg_model")      # gols "impossibles"
    false_alarms = d[d["goal"] == 0].nlargest(k, "xg_model")       # ocasions clares fallades
    return pd.concat([goals_missed, false_alarms])

def plot_metrics_by_fold(folds: pd.DataFrame, path: Path) -> None:
    """Log loss i AUC de cada model, fold a fold (comparació aparellada)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, metric, title in zip(axes, ["log_loss", "auc"],
                                 ["Log loss (més baix = millor)", "AUC (més alt = millor)"]):
        for name, g in folds.groupby("model"):
            g = g.sort_values("fold")
            ax.plot(g["fold"], g[metric], marker="o", label=name)
        ax.set_xlabel("Fold")
        ax.set_xticks(range(N_SPLITS))
        ax.set_title(title)
    axes[0].legend(fontsize=8)
    fig.suptitle("Mètriques per fold (CV agrupada per partit)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_roc(df_play: pd.DataFrame, oof: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", label="Atzar")
    series = {name: oof[name] for name in oof.columns}
    series["StatsBomb (benchmark)"] = df_play["statsbomb_xg"]
    for name, p in series.items():
        fpr, tpr, _ = roc_curve(df_play["goal"], p)
        ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(df_play['goal'], p):.3f})")
    ax.set_xlabel("Taxa de falsos positius")
    ax.set_ylabel("Taxa de veritables positius")
    ax.set_title("Corba ROC (out-of-fold, sense penals)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_coefficients(df_play: pd.DataFrame, path: Path, top: int = 15) -> None:
    """Coeficients de la logística completa: què fa pujar o baixar la probabilitat de gol."""
    model = build_logistic_full().fit(df_play[OPEN_PLAY_FEATURES], df_play["goal"])
    names = model.named_steps["prep"].get_feature_names_out()
    coefs = pd.Series(model.named_steps["clf"].coef_[0], index=names)
    coefs = coefs.reindex(coefs.abs().sort_values(ascending=False).index[:top])[::-1]

    fig, ax = plt.subplots(figsize=(8, 0.4 * len(coefs) + 1.5))
    ax.barh(coefs.index, coefs.values,
            color=["#d62728" if v < 0 else "#2ca02c" for v in coefs.values])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Coeficient (verd: augmenta la probabilitat de gol)")
    ax.set_title("Logística completa: variables més influents")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# Programa principal
# --------------------------------------------------------------------------
def main() -> None:
    df = prepare(load_shots())
    df_play, df_pen = split_penalties(df)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Xuts de joc: {len(df_play)} ({df_play['match_id'].nunique()} partits), "
          f"taxa de gol {df_play['goal'].mean():.2%}")
    print(f"Penals (apart, xG constant): {len(df_pen)}, taxa de gol {df_pen['goal'].mean():.2%}\n")

    oof, folds = cross_validate(df_play)

    # Taula resum: mitjana i desviació entre folds
    summary = folds.groupby("model")[["log_loss", "brier", "auc"]].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    # Suma d'xG vs gols reals (calibratge global)
    summary["xg_total"] = pd.Series({**{n: oof[n].sum() for n in oof.columns},
                                     "StatsBomb (benchmark)": df_play["statsbomb_xg"].sum()})
    summary["gols_reals"] = int(df_play["goal"].sum())
    summary = summary.round(4)

    print(f"=== CV {N_SPLITS} folds agrupada per partit (xuts sense penals) ===")
    print(summary.to_string())

    summary.to_csv(REPORTS_DIR / "w2_metriques.csv")
    plot_calibration(df_play, oof, FIGURES_DIR / "calibracio.png")
    plot_metrics_by_fold(folds, FIGURES_DIR / "metriques_per_fold.png")
    plot_roc(df_play, oof, FIGURES_DIR / "roc.png")
    plot_coefficients(df_play, FIGURES_DIR / "coeficients_logistica.png")


    best = summary.loc[list(MODELS), "log_loss_mean"].idxmin()
    errors = worst_errors(df_play, oof, best)
    errors.to_csv(REPORTS_DIR / "w2_errors.csv", index=False)

    print(f"\nMillor model per log loss: {best}")
    print("Fitxers: reports/w2_metriques.csv, reports/w2_errors.csv, "
          "reports/figures/calibracio.png")


if __name__ == "__main__":
    main()
