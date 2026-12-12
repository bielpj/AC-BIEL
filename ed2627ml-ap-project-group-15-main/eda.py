"""Exploració de dades (EDA) del dataset de xuts per al projecte xG.

Llegeix data/processed/shots.csv, imprimeix un resum per pantalla i desa
els gràfics a reports/figures/.

Ús (des de l'arrel del projecte):
    python eda.py
    python eda.py --input data/processed/shots.csv --output reports/figures
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # desa els gràfics a fitxer, sense obrir finestres

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DEFAULT_INPUT = Path("data/processed/shots.csv")
DEFAULT_OUTPUT = Path("reports/figures")

DISTANCE_BINS = [0, 5, 10, 15, 20, 25, 30, 40, 90]
ANGLE_BINS_DEG = [0, 10, 20, 30, 45, 60, 180]
MIN_SHOTS_PER_BIN = 20  # per sota d'aquest nombre, la taxa de gol és massa sorollosa


# --------------------------------------------------------------------------
# Càrrega i resum en text
# --------------------------------------------------------------------------
def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise SystemExit(
            f"No trobo {path}. Executa primer 'python main.py' des de l'arrel del projecte."
        )
    df = pd.read_csv(path)
    df["angle_deg"] = np.degrees(df["angle_rad"])
    return df


def print_summary(df: pd.DataFrame) -> None:
    open_df = df[df["is_penalty"] == 0]

    print("=" * 60)
    print("RESUM DEL DATASET")
    print("=" * 60)
    print(f"Xuts: {len(df)}  |  Partits: {df['match_id'].nunique()}  |  Gols: {int(df['goal'].sum())}")
    print(f"Taxa de gol (tots els xuts):      {df['goal'].mean():.2%}")
    print(f"Taxa de gol (sense penals):       {open_df['goal'].mean():.2%}")
    pens = df[df["is_penalty"] == 1]
    print(f"Penals: {len(pens)}  |  Taxa de gol als penals: {pens['goal'].mean():.2%}")

    print("\nXuts per competició:")
    print(df["competition"].value_counts().to_string())

    print("\nDistància i angle: mitjana per resultat (sense penals)")
    print(
        open_df.groupby("goal")[["distance", "angle_deg"]]
        .agg(["mean", "median"])
        .round(2)
        .to_string()
    )

    print("\nValors 'Unknown' per columna categòrica:")
    for col in ["body_part", "shot_type", "technique", "play_pattern"]:
        print(f"  {col}: {int((df[col] == 'Unknown').sum())}")

    print("\nBenchmark: gols reals vs xG de StatsBomb, per competició")
    bench = df.groupby("competition").agg(
        xuts=("goal", "size"),
        gols=("goal", "sum"),
        xg_statsbomb=("statsbomb_xg", "sum"),
    )
    bench["xg_statsbomb"] = bench["xg_statsbomb"].round(1)
    print(bench.to_string())
    print("=" * 60)


# --------------------------------------------------------------------------
# Utilitats de gràfics
# --------------------------------------------------------------------------
def goal_rate_by_bin(df: pd.DataFrame, column: str, bins: list) -> pd.DataFrame:
    """Taxa de gol, nombre de xuts i error estàndard per cada tram d'una variable."""
    binned = pd.cut(df[column], bins=bins, include_lowest=True)
    grouped = df.groupby(binned, observed=True)["goal"].agg(["mean", "count"])
    grouped["se"] = np.sqrt(grouped["mean"] * (1 - grouped["mean"]) / grouped["count"])
    return grouped


def plot_rate_by_bin(df, column, bins, xlabel, title, filename, out_dir):
    stats = goal_rate_by_bin(df, column, bins)
    labels = [f"{int(i.left)}-{int(i.right)}" for i in stats.index]
    x = np.arange(len(stats))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x, stats["mean"], yerr=stats["se"], capsize=4, color="#4c72b0")
    for xi, (rate, n) in enumerate(zip(stats["mean"], stats["count"])):
        flag = " *" if n < MIN_SHOTS_PER_BIN else ""
        ax.text(xi, rate + 0.01, f"n={n}{flag}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Taxa de gol")
    ax.set_title(title)
    ax.set_ylim(0, max(0.05, (stats["mean"] + stats["se"]).max() * 1.25))
    fig.text(0.01, 0.01, f"* menys de {MIN_SHOTS_PER_BIN} xuts: poc fiable. Barres d'error = error estàndard.",
             fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out_dir / filename, dpi=150)
    plt.close(fig)


def draw_half_pitch(ax):
    """Dibuixa la meitat ofensiva del camp (coordenades StatsBomb 120 x 80)."""
    line = {"color": "black", "linewidth": 1}
    ax.plot([60, 120, 120, 60, 60], [0, 0, 80, 80, 0], **line)             # contorn
    ax.plot([102, 120, 120, 102, 102], [18, 18, 62, 62, 18], **line)        # àrea gran
    ax.plot([114, 120, 120, 114, 114], [30, 30, 50, 50, 30], **line)        # àrea petita
    ax.plot([120, 122, 122, 120], [36, 36, 44, 44], **line)                 # porteria
    ax.scatter([108], [40], color="black", s=8)                              # punt de penal
    ax.set_xlim(58, 123)
    ax.set_ylim(81, -1)
    ax.set_aspect("equal")
    ax.axis("off")


def plot_shot_map(df, out_dir):
    open_df = df[df["is_penalty"] == 0]
    no_goals = open_df[open_df["goal"] == 0]
    goals = open_df[open_df["goal"] == 1]

    fig, ax = plt.subplots(figsize=(8, 6))
    draw_half_pitch(ax)
    ax.scatter(no_goals["x"], no_goals["y"], s=10, alpha=0.35, color="#7f7f7f", label="No gol")
    ax.scatter(goals["x"], goals["y"], s=28, alpha=0.9, color="#d62728",
               edgecolor="black", linewidth=0.4, label="Gol")
    ax.set_title("Mapa de xuts (sense penals)")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(out_dir / "mapa_xuts.png", dpi=150)
    plt.close(fig)


def plot_categorical(df, column, title, filename, out_dir):
    stats = df.groupby(column)["goal"].agg(["mean", "count"]).sort_values("mean")
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(stats) + 1.5))
    y = np.arange(len(stats))
    ax.barh(y, stats["mean"], color="#55a868")
    for yi, (rate, n) in enumerate(zip(stats["mean"], stats["count"])):
        ax.text(rate + 0.005, yi, f"{rate:.1%} (n={n})", va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(stats.index)
    ax.set_xlabel("Taxa de gol")
    ax.set_title(title)
    ax.set_xlim(0, max(0.05, stats["mean"].max() * 1.3))
    fig.tight_layout()
    fig.savefig(out_dir / filename, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# Programa principal
# --------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="EDA del dataset de xuts.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    df = load_data(args.input)
    args.output.mkdir(parents=True, exist_ok=True)

    print_summary(df)

    open_df = df[df["is_penalty"] == 0]  # els penals distorsionen distància i angle

    plot_rate_by_bin(open_df, "distance", DISTANCE_BINS, "Distància a la porteria (unitats del camp)",
                     "Taxa de gol segons la distància (sense penals)", "gol_per_distancia.png", args.output)
    plot_rate_by_bin(open_df, "angle_deg", ANGLE_BINS_DEG, "Angle de visió de la porteria (graus)",
                     "Taxa de gol segons l'angle (sense penals)", "gol_per_angle.png", args.output)
    plot_shot_map(df, args.output)
    plot_categorical(open_df, "body_part", "Taxa de gol segons la part del cos (sense penals)",
                     "gol_per_part_cos.png", args.output)
    plot_categorical(df, "shot_type", "Taxa de gol segons el tipus de xut",
                     "gol_per_tipus_xut.png", args.output)
    plot_categorical(open_df, "play_pattern", "Taxa de gol segons el patró de joc (sense penals)",
                     "gol_per_patro_joc.png", args.output)

    print(f"\nGràfics desats a: {args.output.resolve()}")


if __name__ == "__main__":
    main()
