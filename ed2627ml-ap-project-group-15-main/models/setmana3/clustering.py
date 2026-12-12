"""Part no supervisada (setmana 3): perfils de jugador, clustering i cercador de jugadors semblants.

Idea: cada jugador es descriu amb el seu "estil de xut" (des d'on xuta, amb què,
en quines situacions i amb quina qualitat d'ocasió). Amb aquests perfils:

    1. agrupem els jugadors en clústers (KMeans, comparat amb clustering jeràrquic);
    2. busquem els jugadors més semblants a un de donat (veïns més propers).

La qualitat de l'ocasió (xG mitjà per xut) surt del NOSTRE model, calculada
out-of-fold per partit, de manera que cap xut rep una predicció d'un model que
l'ha vist entrenant. No fem servir l'xG de StatsBomb com a entrada.

El cercador s'avalua sense etiquetes amb una prova de "meitats": partim els
partits de cada jugador en dues meitats, fem un perfil amb cada meitat i
mirem si el perfil de la meitat A troba el mateix jugador entre els perfils de
la meitat B. Si el perfil captura un estil estable, el jugador s'hauria de
trobar a si mateix molt més sovint que a l'atzar.
"""

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pipeline.features import TARGET_COLUMN
from pipeline.modeling.matrix import FeatureMatrix

SEED = 42
MIN_SHOTS = 10
N_FOLDS = 5

# Límits de l'àrea gran en coordenades StatsBomb (120 x 80).
BOX_X = 102.0
BOX_Y_LOW = 18.0
BOX_Y_HIGH = 62.0
SET_PIECES = ("From Corner", "From Free Kick", "From Throw In")

# Variables d'estil que entren al clustering i al cercador.
GEOMETRY_FEATURES = ["dist_mitjana", "angle_mitja", "pct_fora_area"]
STYLE_FEATURES = GEOMETRY_FEATURES + [
    "pct_cap",
    "pct_esquerra",
    "pct_primer_toc",
    "pct_pressio",
    "pct_un_contra_un",
    "pct_pilota_aturada",
    "xg_per_xut",
]
# Es mostren als resums però NO entren al clustering (soroll amb pocs xuts).
REPORT_ONLY = ["xuts", "gols", "xg_total", "gols_menys_xg"]


# --------------------------------------------------------------------------
# 1. xG out-of-fold amb el model recomanat (logística C=0.01)
# --------------------------------------------------------------------------
def out_of_fold_xg(shots: pd.DataFrame, c: float = 0.01) -> np.ndarray:
    """Probabilitat de gol de cada xut predita per un model que no l'ha vist.

    Args:
        shots: Xuts sense penals, amb les columnes processades.
        c: Regularització de la logística (C=0.01 és la recomanada a la setmana 3).

    Returns:
        Vector amb l'xG out-of-fold de cada fila, en el mateix ordre.
    """
    oof = np.zeros(len(shots))
    folds = GroupKFold(n_splits=N_FOLDS)
    for train_idx, test_idx in folds.split(shots, groups=shots["match_id"]):
        train = shots.iloc[train_idx]
        test = shots.iloc[test_idx]
        features = FeatureMatrix(nonlinear=True).fit(train)
        model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000))
        model.fit(features.transform(train), train[TARGET_COLUMN].to_numpy())
        oof[test_idx] = model.predict_proba(features.transform(test))[:, 1]
    return oof


# --------------------------------------------------------------------------
# 2. Perfils de jugador
# --------------------------------------------------------------------------
def _shot_flags(shots: pd.DataFrame) -> pd.DataFrame:
    """Columnes 0/1 per xut que després es fan mitjana per jugador."""
    out = pd.DataFrame(index=shots.index)
    out["player"] = shots["player"]
    out["dist_mitjana"] = shots["distance"]
    out["angle_mitja"] = shots["angle_rad"]
    outside = (shots["x"] < BOX_X) | (shots["y"] < BOX_Y_LOW) | (shots["y"] > BOX_Y_HIGH)
    out["pct_fora_area"] = outside.astype(float)
    out["pct_cap"] = (shots["body_part"] == "Head").astype(float)
    # Peu esquerre sobre els xuts amb el peu (no sobre tots), perquè els caps no la diluïsquin.
    foot = shots["body_part"].isin(["Left Foot", "Right Foot"])
    out["pct_esquerra"] = np.where(foot, (shots["body_part"] == "Left Foot").astype(float), np.nan)
    out["pct_primer_toc"] = shots["first_time"].astype(bool).astype(float)
    out["pct_pressio"] = shots["under_pressure"].astype(bool).astype(float)
    out["pct_un_contra_un"] = shots["one_on_one"].astype(bool).astype(float)
    out["pct_pilota_aturada"] = shots["play_pattern"].isin(SET_PIECES).astype(float)
    out["xg_per_xut"] = shots["xg"]
    out["gols"] = shots[TARGET_COLUMN]
    out["xg_total"] = shots["xg"]
    return out


def build_profiles(shots: pd.DataFrame, min_shots: int = MIN_SHOTS) -> pd.DataFrame:
    """Un perfil per jugador amb com a mínim ``min_shots`` xuts.

    Args:
        shots: Xuts sense penals amb una columna ``xg`` (out-of-fold).
        min_shots: Mínim de xuts perquè el perfil no sigui pur soroll.

    Returns:
        DataFrame indexat per jugador amb STYLE_FEATURES i REPORT_ONLY.
    """
    flags = _shot_flags(shots)
    grouped = flags.groupby("player")
    profiles = grouped[STYLE_FEATURES].mean()
    profiles["xuts"] = grouped.size()
    profiles["gols"] = grouped["gols"].sum()
    profiles["xg_total"] = grouped["xg_total"].sum()
    profiles["gols_menys_xg"] = profiles["gols"] - profiles["xg_total"]
    # Jugadors que només xuten de cap: sense xuts amb el peu, posem el valor neutre 0.5.
    profiles["pct_esquerra"] = profiles["pct_esquerra"].fillna(0.5)
    teams = shots.groupby("player")["team"].agg(lambda s: s.value_counts().index[0])
    profiles["equip"] = teams
    return profiles.loc[profiles["xuts"] >= min_shots].copy()


# --------------------------------------------------------------------------
# 3. Clustering
# --------------------------------------------------------------------------
def scan_k(X: np.ndarray, ks: Sequence[int] = range(2, 9)) -> pd.DataFrame:
    """Silueta i inèrcia de KMeans i silueta del clustering jeràrquic (Ward) per a cada k.

    També mesura l'estabilitat de KMeans: ARI mitjà entre 10 llavors diferents
    (1 = sempre surten els mateixos grups).
    """
    rows = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(X)
        ward = AgglomerativeClustering(n_clusters=k, linkage="ward").fit(X)
        seeds = [KMeans(n_clusters=k, n_init=1, random_state=s).fit_predict(X) for s in range(10)]
        aris = [adjusted_rand_score(seeds[i], seeds[j]) for i in range(10) for j in range(i + 1, 10)]
        rows.append(
            {
                "k": k,
                "inercia_kmeans": km.inertia_,
                "silueta_kmeans": silhouette_score(X, km.labels_),
                "silueta_ward": silhouette_score(X, ward.labels_),
                "estabilitat_ari": float(np.mean(aris)),
                "mida_min_cluster": int(np.bincount(km.labels_).min()),
            }
        )
    return pd.DataFrame(rows)


def fit_clusters(X: np.ndarray, k: int) -> np.ndarray:
    """Etiquetes finals de KMeans amb k clústers."""
    return KMeans(n_clusters=k, n_init=50, random_state=SEED).fit_predict(X)


def cluster_summary(profiles: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Mitjana de cada variable per clúster, més mida i jugadors amb més xuts."""
    table = profiles.assign(cluster=labels)
    summary = table.groupby("cluster")[STYLE_FEATURES + ["gols_menys_xg"]].mean()
    summary.insert(0, "jugadors", table.groupby("cluster").size())
    summary["exemples"] = table.groupby("cluster").apply(
        lambda g: ", ".join(g.sort_values("xuts", ascending=False).index[:5])
    )
    return summary


def pca_2d(X: np.ndarray) -> Tuple[np.ndarray, PCA]:
    """Projecció a 2D per dibuixar els clústers."""
    pca = PCA(n_components=2, random_state=SEED).fit(X)
    return pca.transform(X), pca


# --------------------------------------------------------------------------
# 4. Cercador de jugadors semblants
# --------------------------------------------------------------------------
class SimilarPlayers:
    """Cercador de veïns més propers sobre perfils estandarditzats."""

    def __init__(self, profiles: pd.DataFrame, features: Sequence[str] = STYLE_FEATURES) -> None:
        self.profiles = profiles
        self.features = list(features)
        self.scaler = StandardScaler().fit(profiles[self.features])
        self.X = self.scaler.transform(profiles[self.features])
        self.nn = NearestNeighbors().fit(self.X)

    def find(self, player: str, k: int = 5) -> pd.DataFrame:
        """Els ``k`` jugadors més semblants a ``player`` (ell mateix exclòs).

        Accepta una part del nom (p. ex. "Messi") si és única.
        """
        name = self.resolve(player)
        idx = self.profiles.index.get_loc(name)
        dist, nbrs = self.nn.kneighbors(self.X[idx : idx + 1], n_neighbors=k + 1)
        rows = []
        for d, j in zip(dist[0], nbrs[0]):
            if j == idx:
                continue
            row = self.profiles.iloc[j]
            rows.append({"jugador": self.profiles.index[j], "distancia": d, **row[["equip", "xuts"] + self.features].to_dict()})
        return pd.DataFrame(rows[:k])

    def resolve(self, player: str) -> str:
        """Nom complet a partir d'un nom exacte o d'un fragment únic."""
        if player in self.profiles.index:
            return player
        matches = [p for p in self.profiles.index if player.lower() in p.lower()]
        if len(matches) == 1:
            return matches[0]
        if not matches:
            raise KeyError(f"Cap jugador amb ≥{MIN_SHOTS} xuts conté '{player}'")
        raise KeyError(f"'{player}' és ambigu: {matches[:8]}")


# --------------------------------------------------------------------------
# 5. Avaluació del cercador: prova de meitats
# --------------------------------------------------------------------------
def split_half_profiles(
    shots: pd.DataFrame, players: Sequence[str], seed: int = SEED, min_half: int = 4
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Dos perfils per jugador fets amb partits disjunts.

    Els partits de cada jugador es reparteixen a l'atzar en dues meitats, de manera
    que cap partit aporta xuts als dos perfils (els xuts d'un mateix partit no són
    independents). Es descarten jugadors amb menys de ``min_half`` xuts en alguna meitat.
    """
    rng = np.random.default_rng(seed)
    half_a, half_b = [], []
    for player in players:
        own = shots.loc[shots["player"] == player]
        matches = own["match_id"].unique()
        if len(matches) < 2:
            continue
        rng.shuffle(matches)
        in_a = own["match_id"].isin(matches[: len(matches) // 2])
        a, b = own.loc[in_a], own.loc[~in_a]
        if len(a) < min_half or len(b) < min_half:
            continue
        half_a.append(a)
        half_b.append(b)
    if not half_a:
        return pd.DataFrame(), pd.DataFrame()
    pa = build_profiles(pd.concat(half_a), min_shots=1)
    pb = build_profiles(pd.concat(half_b), min_shots=1)
    common = pa.index.intersection(pb.index)
    return pa.loc[common], pb.loc[common]


def evaluate_retrieval(
    shots: pd.DataFrame,
    profiles: pd.DataFrame,
    feature_sets: Dict[str, List[str]],
    n_repeats: int = 20,
) -> pd.DataFrame:
    """Top-1, top-5 i rang mitjà de la prova de meitats per a cada conjunt de variables.

    Inclou una fila "atzar" amb el valor esperat d'un cercador aleatori.
    """
    rows = []
    for name, features in feature_sets.items():
        scaler = StandardScaler().fit(profiles[features])
        top1, top5, ranks, sizes = [], [], [], []
        for rep in range(n_repeats):
            pa, pb = split_half_profiles(shots, profiles.index, seed=SEED + rep)
            A = scaler.transform(pa[features])
            B = scaler.transform(pb[features])
            dist = ((A[:, None, :] - B[None, :, :]) ** 2).sum(axis=2)
            # Rang (0 = primer) del mateix jugador entre tots els perfils de la meitat B.
            own = np.diag(dist)
            rank = (dist < own[:, None]).sum(axis=1)
            top1.append(np.mean(rank == 0))
            top5.append(np.mean(rank < 5))
            ranks.append(np.mean(rank + 1))
            sizes.append(len(pa))
        rows.append(
            {
                "variables": name,
                "jugadors": int(np.mean(sizes)),
                "top1": float(np.mean(top1)),
                "top5": float(np.mean(top5)),
                "rang_mitja": float(np.mean(ranks)),
            }
        )
    n = int(np.mean(sizes))
    rows.append({"variables": "atzar (referència)", "jugadors": n, "top1": 1 / n, "top5": min(5, n) / n, "rang_mitja": (n + 1) / 2})
    return pd.DataFrame(rows)


def prepare_shots(shots: pd.DataFrame) -> pd.DataFrame:
    """Treu els penals (tenen un xG fix i no diuen res de l'estil) i afegeix l'xG out-of-fold."""
    data = shots.loc[shots["is_penalty"] == 0].reset_index(drop=True).copy()
    data["xg"] = out_of_fold_xg(data)
    return data


def all_feature_sets() -> Dict[str, List[str]]:
    """Conjunts de variables que es comparen al cercador."""
    return {
        "només geometria": GEOMETRY_FEATURES,
        "estil complet (sense xG)": [f for f in STYLE_FEATURES if f != "xg_per_xut"],
        "estil complet + xG per xut": STYLE_FEATURES,
    }


def label_examples(profiles: pd.DataFrame, n: Optional[int] = 12) -> List[str]:
    """Jugadors amb més xuts, per posar-ne el nom al gràfic."""
    return list(profiles.sort_values("xuts", ascending=False).index[:n])
