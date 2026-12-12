""" Execució del pipeline de xuts de StatsBomb

Ús (des de l'arrel del projecte):
    python main.py                   # tots els partits de les competicions escollides
    python main.py --max-matches 5   # prova ràpida amb només 5 partits
"""

import argparse

from pipeline.pipeline import ShotPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Genera el dataset de xuts per al model xG.")
    parser.add_argument(
        "--max-matches",
        type=int,
        default=None,
        help="Limita el nombre de partits processats (útil per provar).",
    )
    args = parser.parse_args()

    df = ShotPipeline(max_matches=args.max_matches).run()

    print(f"Pipeline acabat: {len(df)} xuts, {df['match_id'].nunique()} partits.")
    print(f"Percentatge de gols: {df['goal'].mean():.2%}")
    print("Fitxers generats a data/processed/: shots.csv i run_report.json")


if __name__ == "__main__":
    main()
