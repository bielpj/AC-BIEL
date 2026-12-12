"""Setmana 3, part no supervisada: clustering de jugadors i cercador de jugadors semblants.

Ús (des de l'arrel del projecte, després de python main.py):
    python run_clustering.py                      # tot l'experiment
    python run_clustering.py --k 4                # força el nombre de clústers
    python run_clustering.py --player Messi       # només el cercador per a un jugador

Sortides a outputs/clustering/:
    perfils_jugadors.csv     un perfil per jugador (≥10 xuts sense penals) amb el seu clúster
    seleccio_k.csv           silueta, inèrcia i estabilitat per a k = 2..8
    resum_clusters.csv       mitjana de cada variable per clúster i jugadors d'exemple
    avaluacio_cercador.csv   prova de meitats (top-1, top-5, rang) contra l'atzar
    exemples_cercador.csv    els 5 més semblants a alguns jugadors coneguts
    figures/*.png            selecció de k, mapa PCA dels clústers, perfils, cercador
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from models.setmana3.clustering import (
    MIN_SHOTS,
    STYLE_FEATURES,
    SimilarPlayers,
    all_feature_sets,
    build_profiles,
    cluster_summary,
    evaluate_retrieval,
    fit_clusters,
    label_examples,
    pca_2d,
    prepare_shots,
    scan_k,
)

DATA_PATH = Path("data/processed/shots.csv")
OUT_DIR = Path("outputs/clustering")
EXAMPLE_PLAYERS = ["Messi", "Kylian Mbappé", "Benzema", "Harry Kane", "Griezmann", "Luka Modrić"]


def plot_k_selection(scan: pd.DataFrame, chosen_k: int, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].plot(scan["k"], scan["inercia_kmeans"], "o-")
    axes[0].set_title("Inèrcia KMeans (colze)")
    axes[1].plot(scan["k"], scan["silueta_kmeans"], "o-", label="KMeans")
    axes[1].plot(scan["k"], scan["silueta_ward"], "s--", label="Jeràrquic (Ward)")
    axes[1].set_title("Silueta (més alt = grups més separats)")
    axes[1].legend()
    axes[2].plot(scan["k"], scan["estabilitat_ari"], "o-")
    axes[2].set_title("Estabilitat entre llavors (ARI)")
    axes[2].set_ylim(0, 1.05)
    for ax in axes:
        ax.axvline(chosen_k, color="grey", ls=":")
        ax.set_xlabel("k")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_pca(coords: np.ndarray, labels: np.ndarray, profiles: pd.DataFrame, pca, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 7))
    for c in sorted(set(labels)):
        m = labels == c
        ax.scatter(coords[m, 0], coords[m, 1], s=20 + 2 * profiles["xuts"][m], alpha=0.7, label=f"Clúster {c}")
    names = set(label_examples(profiles))
    for (x, y), name in zip(coords, profiles.index):
        if name in names:
            ax.annotate(name.split()[0] if len(name) > 18 else name, (x, y), fontsize=7)
    ev = pca.explained_variance_ratio_
    ax.set_xlabel(f"PC1 ({ev[0]:.0%} variància)")
    ax.set_ylabel(f"PC2 ({ev[1]:.0%} variància)")
    ax.set_title("Jugadors en l'espai d'estil de xut (mida = nombre de xuts)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_cluster_profiles(profiles: pd.DataFrame, labels: np.ndarray, path: Path) -> None:
    """Mitjana estandarditzada (z) de cada variable per clúster: què diferencia cada grup."""
    z = pd.DataFrame(StandardScaler().fit_transform(profiles[STYLE_FEATURES]), columns=STYLE_FEATURES)
    means = z.groupby(labels).mean()
    fig, ax = plt.subplots(figsize=(10, 0.6 * len(means) + 2.5))
    im = ax.imshow(means.to_numpy(), cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
    ax.set_xticks(range(len(STYLE_FEATURES)), STYLE_FEATURES, rotation=40, ha="right")
    ax.set_yticks(range(len(means)), [f"Clúster {c} (n={np.sum(labels == c)})" for c in means.index])
    for i in range(means.shape[0]):
        for j in range(means.shape[1]):
            ax.text(j, i, f"{means.iat[i, j]:+.1f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="desviacions respecte a la mitjana")
    ax.set_title("Perfil de cada clúster")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_retrieval(table: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    colors = ["#999999" if "atzar" in v else "#3b75af" for v in table["variables"]]
    for ax, col, title in [(axes[0], "top5", "Top-5: es troba a si mateix entre els 5 primers"),
                           (axes[1], "rang_mitja", "Rang mitjà (més baix = millor)")]:
        ax.barh(table["variables"], table[col], color=colors)
        ax.set_title(title, fontsize=10)
        ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(k: int = 0) -> None:
    figs = OUT_DIR / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    shots = prepare_shots(pd.read_csv(DATA_PATH))
    profiles = build_profiles(shots)
    X = StandardScaler().fit_transform(profiles[STYLE_FEATURES])
    print(f"{len(profiles)} jugadors amb ≥{MIN_SHOTS} xuts sense penals")

    scan = scan_k(X)
    scan.to_csv(OUT_DIR / "seleccio_k.csv", index=False)
    chosen_k = k or int(scan.loc[scan["silueta_kmeans"].idxmax(), "k"])
    print(scan.round(3).to_string(index=False))
    print(f"k escollit: {chosen_k}")

    labels = fit_clusters(X, chosen_k)
    profiles.assign(cluster=labels).to_csv(OUT_DIR / "perfils_jugadors.csv")
    summary = cluster_summary(profiles, labels)
    summary.to_csv(OUT_DIR / "resum_clusters.csv")

    coords, pca = pca_2d(X)
    plot_k_selection(scan, chosen_k, figs / "seleccio_k.png")
    plot_pca(coords, labels, profiles, pca, figs / "clusters_pca.png")
    plot_cluster_profiles(profiles, labels, figs / "perfil_clusters.png")

    retrieval = evaluate_retrieval(shots, profiles, all_feature_sets())
    retrieval.to_csv(OUT_DIR / "avaluacio_cercador.csv", index=False)
    plot_retrieval(retrieval, figs / "avaluacio_cercador.png")
    print(retrieval.round(3).to_string(index=False))

    search = SimilarPlayers(profiles)
    examples = []
    for player in EXAMPLE_PLAYERS:
        try:
            found = search.find(player)
        except KeyError as err:
            print(err)
            continue
        examples.append(found.assign(consulta=search.resolve(player)))
    if examples:
        pd.concat(examples).to_csv(OUT_DIR / "exemples_cercador.csv", index=False)

    with (OUT_DIR / "resum.json").open("w", encoding="utf-8") as fh:
        json.dump({"jugadors": len(profiles), "k": chosen_k, "variables": STYLE_FEATURES}, fh, indent=2, ensure_ascii=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--k", type=int, default=0, help="nombre de clústers (0 = el de millor silueta)")
    parser.add_argument("--player", help="només mostra els jugadors més semblants a aquest")
    parser.add_argument("--n", type=int, default=5, help="quants jugadors semblants mostrar")
    args = parser.parse_args()

    if args.player:
        profiles = build_profiles(prepare_shots(pd.read_csv(DATA_PATH)))
        search = SimilarPlayers(profiles)
        print(f"Més semblants a {search.resolve(args.player)}:")
        print(search.find(args.player, args.n).round(3).to_string(index=False))
    else:
        run(args.k)


if __name__ == "__main__":
    main()
