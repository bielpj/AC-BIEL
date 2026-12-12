"""Anàlisi dels porters: com influeixen en la probabilitat de gol?

    python run_porters.py

1. La col·locació del porter millora el model d'xG? (CV per partit + bootstrap)
2. On és el porter quan es marca més del que s'esperava?
3. Hi ha porters que aturen més del que s'espera, o és sort?

Sortides a ``outputs/porters/``. Els penals queden fora (vegeu D2a).
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pipeline.config import PROCESSED_DIR, PROJECT_ROOT
from pipeline.goalkeeper import DEF_FEATURES, GK_FEATURES, load_goalkeeper_data
from pipeline.modeling.matrix import FeatureMatrix

OUT = PROJECT_ROOT / "outputs" / "porters"
SEED = 42
N_BOOT = 2000
ON_TARGET = ("Goal", "Saved", "Saved to Post")
MIN_ON_TARGET = 50
BLUE, GREY, INK = "#2a78d6", "#8a8985", "#0b0b0b"
FEATURE_SETS = {"base": (), "defenses": DEF_FEATURES, "porter": GK_FEATURES,
                "porter_defenses": GK_FEATURES + DEF_FEATURES}


def design(train, test, extra, nonlinear):
    """Matrius de train i test: les variables del projecte més les ``extra``."""
    base = FeatureMatrix(nonlinear=nonlinear).fit(train)
    matrices = []
    for df in (train, test):
        x = base.transform(df)
        for column in extra:
            x[column] = df[column].astype(float)
        if nonlinear and "gk_dist_gol" in extra:
            # Els porters molt lluny de porteria són casos extrems: logaritmes i retall.
            x["gk_dist_gol"] = np.log1p(df["gk_dist_gol"])
            x["gk_desviament"] = np.log1p(df["gk_desviament"])
            x["gk_profunditat"] = df["gk_profunditat"].clip(upper=1.5)
            x["gk_profunditat_sq"] = x["gk_profunditat"] ** 2
            x["log_gk_dist_xut"] = np.log1p(df["gk_dist_xut"])
        matrices.append(x)
    return matrices


def make_model(kind):
    if kind == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(C=10.0, max_iter=5000))
    return HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.03, max_leaf_nodes=16,
        l2_regularization=1.0, early_stopping=False, random_state=SEED)


def fit_predict(train, test, kind, extra):
    x_train, x_test = design(train, test, extra, nonlinear=(kind == "logreg"))
    model = make_model(kind).fit(x_train, train["goal"])
    return model.predict_proba(x_test)[:, 1]


def out_of_fold(df, kind, extra):
    """Predicció de cada xut feta per un model que no ha vist el seu partit."""
    p = np.zeros(len(df))
    for tr, te in GroupKFold(n_splits=5).split(df, groups=df["match_id"]):
        p[te] = fit_predict(df.iloc[tr], df.iloc[te], kind, extra)
    return p


def metrics(y, p):
    return {"log_loss": log_loss(y, p), "brier": brier_score_loss(y, p),
            "auc": roc_auc_score(y, p), "xg_total": p.sum(), "gols": int(y.sum())}


def match_bootstrap(match_ids, *values, rng):
    """Sumes per partit remostrejades: una fila per remostreig, una columna per valor."""
    sums = pd.DataFrame(np.column_stack(values)).groupby(np.asarray(match_ids)).sum().to_numpy()
    n = len(sums)
    return np.array([sums[rng.integers(0, n, n)].sum(axis=0) for _ in range(N_BOOT)])


# ---------- 1. La col·locació del porter millora el model? ----------
def compare_models(df, rng):
    y = df["goal"].to_numpy()
    probs = {(kind, name): out_of_fold(df, kind, extra)
             for kind in ("logreg", "gradient_boosting")
             for name, extra in FEATURE_SETS.items()}

    def loss(p):
        p = np.clip(p, 1e-15, 1 - 1e-15)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))

    rows = []
    for (kind, name), p in probs.items():
        boot = match_bootstrap(df["match_id"], loss(p) - loss(probs[(kind, "base")]),
                               np.ones(len(df)), rng=rng)
        diff = boot[:, 0] / boot[:, 1]
        extra_row = {}
        if name == "porter_defenses":  # què aporta el porter un cop ja hi ha els defenses
            b = match_bootstrap(df["match_id"], loss(p) - loss(probs[(kind, "defenses")]),
                                np.ones(len(df)), rng=rng)
            d = b[:, 0] / b[:, 1]
            extra_row = {"dif_vs_defenses": loss(p).mean() - loss(probs[(kind, "defenses")]).mean(),
                         "dif_vs_defenses_ic95_baix": np.percentile(d, 2.5),
                         "dif_vs_defenses_ic95_alt": np.percentile(d, 97.5)}
        rows.append({"model": kind, "variables": name, **metrics(y, p), **extra_row,
                     "dif_logloss_vs_base": loss(p).mean() - loss(probs[(kind, "base")]).mean(),
                     "ic95_baix": np.percentile(diff, 2.5), "ic95_alt": np.percentile(diff, 97.5)})
    sb = df["statsbomb_xg"].to_numpy()
    rows.append({"model": "statsbomb_xg", "variables": "referència", **metrics(y, sb)})
    pd.DataFrame(rows).to_csv(OUT / "comparacio_models.csv", index=False)

    # Fora de distribució: entrenar amb les lligues, provar amb els Mundials.
    wc = df["competition"].str.contains("World Cup")
    ood = [{"model": kind, "variables": name,
            **metrics(df.loc[wc, "goal"].to_numpy(),
                      fit_predict(df.loc[~wc], df.loc[wc], kind, extra))}
           for kind in ("logreg", "gradient_boosting")
           for name, extra in FEATURE_SETS.items()]
    pd.DataFrame(ood).to_csv(OUT / "ood_mundials.csv", index=False)
    return probs


# ---------- 2. Quina col·locació dona més o menys gols? ----------
def positioning_effect(df, p_base, rng):
    """Gols reals / xG sense informació del porter, per tipus de col·locació."""
    groups = {
        "Separació de la línia xut-porteria": pd.cut(
            df["gk_desviament"], [-0.01, 0.25, 0.5, 1, 2, np.inf],
            labels=["0–0,25", "0,25–0,5", "0,5–1", "1–2", ">2"]),
        "Profunditat (dist. porter-gol / dist. xut)": pd.cut(
            df["gk_profunditat"], [-0.01, 0.1, 0.2, 0.3, 0.5, np.inf],
            labels=["<0,1", "0,1–0,2", "0,2–0,3", "0,3–0,5", ">0,5"]),
        "Porter dins del triangle xut-pals": df["gk_al_con"].map({1: "Sí", 0: "No"}),
    }
    rows = []
    for variable, bins in groups.items():
        order = bins.cat.categories if hasattr(bins, "cat") else ["Sí", "No"]
        for level in order:
            mask = (bins == level).to_numpy()
            sub = df.loc[mask]
            boot = match_bootstrap(sub["match_id"], sub["goal"], p_base[mask], rng=rng)
            ratio = boot[:, 0] / boot[:, 1]
            rows.append({"variable": variable, "tram": level, "xuts": int(mask.sum()),
                         "taxa_gol": sub["goal"].mean(), "xg_base": p_base[mask].mean(),
                         "gols_entre_xg": sub["goal"].sum() / p_base[mask].sum(),
                         "ic95_baix": np.percentile(ratio, 2.5),
                         "ic95_alt": np.percentile(ratio, 97.5)})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "efecte_collocacio.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True,
                             gridspec_kw={"width_ratios": [5, 5, 2.4]})
    for ax, (variable, g) in zip(axes, table.groupby("variable", sort=False)):
        x = np.arange(len(g))
        ax.axhline(1, color=GREY, lw=1, ls="--")
        ax.errorbar(x, g["gols_entre_xg"],
                    yerr=[g["gols_entre_xg"] - g["ic95_baix"], g["ic95_alt"] - g["gols_entre_xg"]],
                    fmt="o", color=BLUE, ms=8, lw=2)
        ax.set_xticks(x, [f"{t}\nn={n:,}".replace(",", ".") for t, n in zip(g["tram"], g["xuts"])],
                      fontsize=9)
        ax.set_xlim(-0.5, len(g) - 0.5)
        ax.set_title(variable, fontsize=10, color=INK)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Gols reals / xG sense el porter")
    fig.suptitle("Per sobre d'1 es marca més del que indica la posició del xut", color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "efecte_collocacio.png", dpi=150)
    plt.close(fig)


# ---------- 3. Porters que aturen més (o menys) del que s'espera ----------
def keeper_ratings(df, rng):
    """Gols evitats en els xuts a porta: xG(a porta) - gols encaixats."""
    on = df.loc[df["outcome"].isin(ON_TARGET)].reset_index(drop=True)
    # Model propi: la probabilitat de gol d'un xut que ja sabem que va a porta.
    on["p"] = out_of_fold(on, "logreg", GK_FEATURES + DEF_FEATURES)
    on["evitats"] = on["p"] - on["goal"]
    on["var"] = on["p"] * (1 - on["p"])

    table = on.groupby("gk_id").agg(
        porter=("gk_nom", "first"), xuts_a_porta=("goal", "size"), gols=("goal", "sum"),
        xg=("p", "sum"), evitats=("evitats", "sum"), var=("var", "sum"))
    table = table.loc[table["xuts_a_porta"] >= MIN_ON_TARGET].copy()
    table["evitats_per_100"] = 100 * table["evitats"] / table["xuts_a_porta"]
    table["z"] = table["evitats"] / np.sqrt(table["var"])

    # Quanta variació entre porters va més enllà de la sort? (Bayes empíric)
    rate = table["evitats"] / table["xuts_a_porta"]
    noise = table["var"] / table["xuts_a_porta"] ** 2
    weight = table["xuts_a_porta"]
    mean = np.average(rate, weights=weight)
    tau2 = max(np.average((rate - mean) ** 2, weights=weight) - np.average(noise, weights=weight), 0)
    table["evitats_per_100_ajustat"] = 100 * (mean + tau2 / (tau2 + noise) * (rate - mean))

    # Efecte de la col·locació: quant canvia l'xG (tots els xuts) en saber on és el porter.
    pos = df.assign(delta=df["p_porter"] - df["p_base"]).groupby("gk_id")["delta"].mean()
    table["collocacio_per_100_xuts"] = -100 * pos.reindex(table.index)
    table = table.drop(columns="var").sort_values("evitats_per_100_ajustat", ascending=False)
    table.round(3).to_csv(OUT / "porters.csv", index_label="gk_id")

    # Fiabilitat: es repeteix el resultat d'un porter en dues meitats de partits?
    matches = df["match_id"].unique()
    correlations = {"aturades": [], "collocacio": []}
    all_shots = df.assign(delta=df["p_porter"] - df["p_base"])
    for _ in range(200):
        half_a = set(rng.choice(matches, len(matches) // 2, replace=False))
        for key, data, column in (("aturades", on, "evitats"), ("collocacio", all_shots, "delta")):
            data = data.loc[data["gk_id"].isin(table.index)]
            in_a = data["match_id"].isin(half_a)
            a, b = (data.loc[m].groupby("gk_id")[column].mean() for m in (in_a, ~in_a))
            correlations[key].append(a.corr(b))
    expected = 0.05 * len(table)
    summary = pd.DataFrame([
        {"mesura": "porters amb >= %d xuts a porta" % MIN_ON_TARGET, "valor": len(table)},
        {"mesura": "porters amb |z| > 1,96", "valor": int((table["z"].abs() > 1.96).sum())},
        {"mesura": "esperats només per atzar", "valor": expected},
        {"mesura": "desviació real entre porters (gols evitats per 100 xuts a porta)",
         "valor": 100 * np.sqrt(tau2)},
        *({"mesura": f"correlació entre meitats: {k}", "valor": np.mean(v)}
          for k, v in correlations.items()),
    ])
    summary.round(3).to_csv(OUT / "porters_resum.csv", index=False)

    # Funnel plot: fora de les corbes = difícil d'explicar només per sort.
    fig, ax = plt.subplots(figsize=(9, 5.5))
    n = np.linspace(MIN_ON_TARGET, table["xuts_a_porta"].max() * 1.03, 200)
    per_shot_var = on["var"].mean()
    for k, ls in ((1.96, "--"), (3.0, ":")):
        for sign in (1, -1):
            ax.plot(n, 100 * sign * k * np.sqrt(per_shot_var / n), color=GREY, lw=1, ls=ls,
                    label=f"±{k:g} desviacions d'atzar".replace(".", ",") if sign == 1 else None)
    ax.axhline(0, color=GREY, lw=1)
    ax.scatter(table["xuts_a_porta"], table["evitats_per_100"], s=45, color=BLUE,
               edgecolor="white", linewidth=1)
    for _, row in table.loc[(table["z"].abs() > 1.96) |
                            (table["xuts_a_porta"] >= table["xuts_a_porta"].nlargest(4).min())].iterrows():
        words = row["porter"].split()
        ax.annotate(" ".join(words[-2:]), (row["xuts_a_porta"], row["evitats_per_100"]),
                    xytext=(-5, 6) if row["porter"].startswith("Jaume") else (5, 3),
                    ha="right" if row["porter"].startswith("Jaume") else "left",
                    textcoords="offset points", fontsize=8, color=INK)
    ax.set_xlabel("Xuts a porta rebuts")
    ax.set_ylabel("Gols evitats per 100 xuts a porta")
    ax.set_title("Porters: rendiment d'aturada i marge de l'atzar", color=INK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "porters_funnel.png", dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    shots = load_goalkeeper_data(pd.read_csv(PROCESSED_DIR / "shots.csv"))
    open_shots = shots.loc[shots["is_penalty"] == 0]
    df = open_shots.dropna(subset=list(GK_FEATURES)).reset_index(drop=True)
    print(f"Xuts sense penals: {len(open_shots)}; amb porter al freeze frame: {len(df)}")

    probs = compare_models(df, rng)
    df["p_base"] = probs[("logreg", "base")]
    df["p_porter"] = probs[("logreg", "porter")]
    positioning_effect(df, df["p_base"].to_numpy(), rng)
    keeper_ratings(df, rng)

    for name in ("comparacio_models", "ood_mundials", "efecte_collocacio", "porters_resum"):
        print(f"\n== {name}\n", pd.read_csv(OUT / f"{name}.csv").round(4).to_string(index=False))
    table = pd.read_csv(OUT / "porters.csv")
    print("\n== porters\n", table.head(8).to_string(index=False), "\n...\n",
          table.tail(5).to_string(index=False))


if __name__ == "__main__":
    main()
