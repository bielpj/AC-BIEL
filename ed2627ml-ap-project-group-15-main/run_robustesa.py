"""Setmana 3: proves de robustesa dels resultats.

1. Partició aleatòria vs partició per partit: quant ens enganyaria una partició
   aleatòria? Mateixa validació creuada de 5 folds, sense penals, repetida amb
   10 llavors, amb dos models: la logística recomanada (C=0.01) i un random
   forest sense límit de profunditat, que pot memoritzar xuts concrets.
2. Intervals de confiança per bootstrap al test de run_setmana3.py: es
   tornen a mostrejar PARTITS (no xuts), perquè els xuts d'un mateix partit no
   són independents. També es calcula la diferència aparellada de log loss
   entre la logística i la resta de models.

Ús (des de l'arrel del projecte):
    python run_robustesa.py

Sortides a outputs/robustesa/:
    particio_aleatoria_vs_partit.csv   mètriques per tipus de partició i llavor
    particio_resum.csv                 mitjana i desviació per tipus de partició
    bootstrap_test.csv                 mètrica puntual i IC 95% per model
    bootstrap_diferencies.csv          diferència de log loss respecte a la logística, amb IC 95%
    figures/particio.png, figures/bootstrap_logloss.png
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from models.setmana3.experiments_model import ModellingExperiment
from pipeline.features import TARGET_COLUMN
from pipeline.modeling.matrix import FeatureMatrix

DATA_PATH = Path("data/processed/shots.csv")
OUT_DIR = Path("outputs/robustesa")
N_SEEDS = 10
N_BOOT = 2000
REFERENCE = "logreg"


# --------------------------------------------------------------------------
# 1. Partició aleatòria vs per partit
# --------------------------------------------------------------------------
def make_model(name: str):
    if name == "logística C=0,01":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000))
    return RandomForestClassifier(n_estimators=200, min_samples_leaf=1, n_jobs=-1, random_state=0)


MODELS = ("logística C=0,01", "random forest sense límit")


def cv_scores(data: pd.DataFrame, model_name: str, splitter, groups=None) -> dict:
    """Mètriques out-of-fold d'un model amb un splitter donat."""
    oof = np.zeros(len(data))
    for tr, te in splitter.split(data, groups=groups):
        train, test = data.iloc[tr], data.iloc[te]
        features = FeatureMatrix(nonlinear=True).fit(train)
        model = make_model(model_name)
        model.fit(features.transform(train), train[TARGET_COLUMN])
        oof[te] = model.predict_proba(features.transform(test))[:, 1]
    y = data[TARGET_COLUMN].to_numpy()
    oof = np.clip(oof, 1e-6, 1 - 1e-6)
    return {"log_loss": log_loss(y, oof), "brier": brier_score_loss(y, oof), "roc_auc": roc_auc_score(y, oof)}


def compare_splits(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model_name in MODELS:
        for seed in range(N_SEEDS):
            rows.append({"model": model_name, "particio": "aleatòria", "llavor": seed,
                         **cv_scores(data, model_name, KFold(5, shuffle=True, random_state=seed))})
            rows.append({"model": model_name, "particio": "per partit", "llavor": seed,
                         **cv_scores(data, model_name, GroupKFold(5, shuffle=True, random_state=seed),
                                     groups=data["match_id"])})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 2. Bootstrap per partits sobre el test
# --------------------------------------------------------------------------
def bootstrap_test(test: pd.DataFrame, probs: dict) -> tuple:
    y = test[TARGET_COLUMN].to_numpy()
    matches = test["match_id"].to_numpy()
    unique = np.unique(matches)
    index_by_match = {m: np.flatnonzero(matches == m) for m in unique}
    rng = np.random.default_rng(42)

    samples = {name: {"log_loss": [], "brier": [], "roc_auc": []} for name in probs}
    diffs = {name: [] for name in probs if name != REFERENCE}
    for _ in range(N_BOOT):
        chosen = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([index_by_match[m] for m in chosen])
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        ll = {}
        for name, p in probs.items():
            pb = np.clip(p[idx], 1e-6, 1 - 1e-6)
            ll[name] = log_loss(yb, pb, labels=[0, 1])
            samples[name]["log_loss"].append(ll[name])
            samples[name]["brier"].append(brier_score_loss(yb, pb))
            samples[name]["roc_auc"].append(roc_auc_score(yb, pb) if name != "baseline_constant" else 0.5)
        for name in diffs:
            # Positiu = el model és pitjor que la logística en aquesta mostra.
            diffs[name].append(ll[name] - ll[REFERENCE])

    rows = []
    for name, p in probs.items():
        point = {"log_loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)), "brier": brier_score_loss(y, p),
                 "roc_auc": roc_auc_score(y, p) if name != "baseline_constant" else 0.5}
        row = {"model": name}
        for metric, values in samples[name].items():
            lo, hi = np.percentile(values, [2.5, 97.5])
            row.update({metric: point[metric], f"{metric}_ic_baix": lo, f"{metric}_ic_alt": hi})
        rows.append(row)

    diff_rows = []
    for name, values in diffs.items():
        values = np.asarray(values)
        lo, hi = np.percentile(values, [2.5, 97.5])
        diff_rows.append({"model": name, "dif_log_loss_vs_logreg": values.mean(), "ic_baix": lo, "ic_alt": hi,
                          "prob_millor_que_logreg": float(np.mean(values < 0))})
    return pd.DataFrame(rows), pd.DataFrame(diff_rows)


# --------------------------------------------------------------------------
# Figures i programa principal
# --------------------------------------------------------------------------
def plot_splits(table: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric, title in [(axes[0], "log_loss", "Log loss (més baix = millor)"), (axes[1], "roc_auc", "AUC (més alt = millor)")]:
        labels, groups = [], []
        for (model_name, split), g in table.groupby(["model", "particio"]):
            labels.append(f"{model_name}\n{split}")
            groups.append(g[metric].to_numpy())
        ax.boxplot(groups, tick_labels=labels)
        ax.tick_params(axis="x", labelsize=7)
        ax.set_title(title)
    fig.suptitle(f"CV de 5 folds repetida amb {N_SEEDS} llavors")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_bootstrap(table: pd.DataFrame, path: Path) -> None:
    t = table.sort_values("log_loss")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    y = np.arange(len(t))
    ax.errorbar(t["log_loss"], y, xerr=[t["log_loss"] - t["log_loss_ic_baix"], t["log_loss_ic_alt"] - t["log_loss"]],
                fmt="o", capsize=3)
    ax.set_yticks(y, t["model"])
    ax.invert_yaxis()
    ax.set_xlabel("Log loss al test (IC 95%, bootstrap per partits)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    figs = OUT_DIR / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    shots = pd.read_csv(DATA_PATH)
    data = shots.loc[shots["is_penalty"] == 0].reset_index(drop=True)

    splits = compare_splits(data)
    splits.to_csv(OUT_DIR / "particio_aleatoria_vs_partit.csv", index=False)
    summary = splits.groupby(["model", "particio"])[["log_loss", "brier", "roc_auc"]].agg(["mean", "std"])
    summary.to_csv(OUT_DIR / "particio_resum.csv")
    plot_splits(splits, figs / "particio.png")
    print(summary.round(4))

    experiment = ModellingExperiment(shots)
    experiment.prepare()
    search = experiment.search()
    _, probs = experiment.evaluate_test(experiment.best_per_family(search))
    boot, diffs = bootstrap_test(experiment.test, probs)
    boot.to_csv(OUT_DIR / "bootstrap_test.csv", index=False)
    diffs.to_csv(OUT_DIR / "bootstrap_diferencies.csv", index=False)
    plot_bootstrap(boot, figs / "bootstrap_logloss.png")
    print(boot.round(4).to_string(index=False))
    print(diffs.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
