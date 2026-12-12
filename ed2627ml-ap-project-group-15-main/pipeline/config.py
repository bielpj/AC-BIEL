"""Project-wide configuration: paths, data source URLs, selected competitions and pitch constants.

All other modules import their constants from here so that changing a path or
a competition only requires editing this file.
"""

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

STATSBOMB_RAW_BASE_URL = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
REQUEST_TIMEOUT_SECONDS = 30

# StatsBomb pitch coordinates: 120 x 80, always attacking left to right.
PITCH_LENGTH = 120.0
PITCH_WIDTH = 80.0
GOAL_X = 120.0
GOAL_CENTER_Y = 40.0
GOAL_POST_LOW_Y = 36.0
GOAL_POST_HIGH_Y = 44.0


@dataclass(frozen=True)
class CompetitionSeason:
    """A (competition, season) pair from the StatsBomb open-data catalogue.

    Attributes:
        competition_id: StatsBomb competition identifier.
        season_id: StatsBomb season identifier within the competition.
        label: Human-readable name used in reports.
    """

    competition_id: int
    season_id: int
    label: str


# IDs are resolved against competitions.json at runtime; the pipeline fails
# explicitly if a pair is not present in the catalogue.
# La Liga: totes les temporades modernes de l'open data (2004/05-2020/21). Només
# hi ha partits del Barça. La Premier League 2015/16 és l'única temporada
# completa (380 partits, tots els equips) i redueix el biaix cap al Barça.
# Els Mundials es mantenen com a conjunt fora de distribució (vegeu D2a).
LA_LIGA_SEASONS = (
    (37, "2004/05"), (38, "2005/06"), (39, "2006/07"), (40, "2007/08"),
    (41, "2008/09"), (21, "2009/10"), (22, "2010/11"), (23, "2011/12"),
    (24, "2012/13"), (25, "2013/14"), (26, "2014/15"), (27, "2015/16"),
    (2, "2016/17"), (1, "2017/18"), (4, "2018/19"), (42, "2019/20"),
    (90, "2020/21"),
)

SELECTED_COMPETITIONS = (
    *(CompetitionSeason(competition_id=11, season_id=sid, label=f"La Liga {name}")
      for sid, name in LA_LIGA_SEASONS),
    CompetitionSeason(competition_id=2, season_id=27, label="Premier League 2015/16"),
    CompetitionSeason(competition_id=43, season_id=3, label="FIFA World Cup 2018"),
    CompetitionSeason(competition_id=43, season_id=106, label="FIFA World Cup 2022"),
)

# Descàrregues de partits en paral·lel (cada partit és un fitxer JSON independent).
DOWNLOAD_WORKERS = 8
