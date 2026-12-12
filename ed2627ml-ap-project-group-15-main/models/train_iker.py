"""Model xG bàsic i configurable amb scikit-learn (script autònom).

Ús (des de l'arrel del projecte):
    python train_iker.py                    # usa CONFIG d'aquest fitxer
    python train_iker.py --config exp.json  # un JSON sobreescriu CONFIG

Sortides (carpeta artifacts/):
    basic.pkl, configurable.pkl, config_used.json
"""

import argparse
import copy
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path("data/processed/shots.csv")
OUT_DIR = Path("artifacts")

# ============================================================================
# CONFIG: AQUÍ ES CANVIEN ELS PARÀMETRES
#   use:    True inclou la variable, False l'exclou.
#   weight: multiplicador del bloc DESPRÉS d'escalar/codificar.
#           1.0 neutral; >1 menys penalitzada (més influència);
#           <1 més penalitzada (menys influència); 0 = use False.
#   C:            força de regularització inversa (més petit = més regularització).
#   class_weight: None o "balanced" (dóna més pes als gols, que són rars).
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
    "test_size": 0.2,
    "seed": 42,
}

BOOLEAN = ["first_time", "one_on_one", "under_pressure"]
BASIC_FEATURES = ["distance", "angle_rad"]


# ---------------------------------------------------------------------------
# Configuració i dades
# ---------------------------------------------------------------------------
def load_config(path=None) -> dict:
    """Retorna una còpia de CONFIG, sobreescrita pel JSON si n'hi ha."""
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
    """Variables que usa el model configurable."""
    return [n for n, s in cfg["features"].items() if s["use"] and s["weight"] != 0]


def load_open_play(cfg: dict) -> pd.DataFrame:
    """Carrega shots.csv, treu els penals i elimina files amb valors buits."""
    df = pd.read_csv(DATA_PATH)
    df = df[df["shot_type"] != "Penalty"].reset_index(drop=True)  # penals: fora del model
    for col in BOOLEAN:
        df[col] = df[col].map(lambda v: int(str(v).strip().lower() in ("1", "1.0", "true")))

    assert "statsbomb_xg" not in enabled_features(cfg), "statsbomb_xg no pot ser feature"
    missing = [f for f in enabled_features(cfg) if f not in df.columns]
    assert not missing, f"Columnes que falten al CSV: {missing}"

    needed = enabled_features(cfg) + ["goal", "match_id"]
    before = len(df)
    df = df.dropna(subset=needed).reset_index(drop=True)
    print(f"Files eliminades per valors buits: {before - len(df)}")
    return df


def holdout(df: pd.DataFrame, cfg: dict):
    """Separa per partit: cap partit apareix a train i test alhora."""
    gss = GroupShuffleSplit(n_splits=1, test_size=cfg["test_size"], random_state=cfg["seed"])
    tr, te = next(gss.split(df, groups=df["match_id"]))
    return df.iloc[tr], df.iloc[te]


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
class FeatureWeight(BaseEstimator, TransformerMixin):
    """Multiplica un bloc de variables per un pes fix. No aprèn res."""

    def __init__(self, weight: float = 1.0):
        self.weight = weight

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float) * self.weight

    def get_feature_names_out(self, input_features=None):
        return input_features


def build_basic() -> Pipeline:
    """Regressió logística bàsica: només distància i angle."""
    prep = ColumnTransformer([("num", StandardScaler(), BASIC_FEATURES)])
    return Pipeline([("prep", prep), ("clf", LogisticRegression(max_iter=1000))])


def build_configurable(cfg: dict) -> Pipeline:
    """Regressió logística amb variables activables i ponderables."""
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
    """Mètriques probabilístiques (probabilitats retallades per evitar log(0))."""
    p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1 - 1e-6)
    return {"log_loss": log_loss(y_true, p),
            "brier": brier_score_loss(y_true, p),
            "roc_auc": roc_auc_score(y_true, p)}


def coefficient_table(model: Pipeline) -> pd.Series:
    """Coeficients del model, de més a menys grans en valor absolut."""
    names = model.named_steps["prep"].get_feature_names_out()
    coefs = pd.Series(model.named_steps["clf"].coef_[0], index=names)
    return coefs.reindex(coefs.abs().sort_values(ascending=False).index)


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Entrena els models xG.")
    parser.add_argument("--config", default=None, help="JSON que sobreescriu CONFIG")
    args = parser.parse_args()

    cfg = load_config(args.config)
    df = load_open_play(cfg)
    train, test = holdout(df, cfg)

    print(f"Train: {len(train)} xuts | Test: {len(test)} xuts (separats per partit)")
    print(f"Taxa de gol train {train['goal'].mean():.2%} | test {test['goal'].mean():.2%}\n")

    models = {"basic": build_basic(), "configurable": build_configurable(cfg)}
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for name, model in models.items():
        model.fit(train, train["goal"])
        p = model.predict_proba(test)[:, 1]
        m = scores(test["goal"], p)
        print(f"[{name}] holdout: " + ", ".join(f"{k}={v:.4f}" for k, v in m.items()))
        with open(OUT_DIR / f"{name}.pkl", "wb") as f:
            pickle.dump(model, f)

    (OUT_DIR / "config_used.json").write_text(json.dumps(cfg, indent=2))

    print("\nCoeficients del model configurable (de més a menys):")
    print(coefficient_table(models["configurable"]).round(3).to_string())
    print(f"\nModels guardats a {OUT_DIR}/")


if __name__ == "__main__":
    main()
