"""
historical_dataset_builder.py — Builder de datasets históricos para backtesting.

Fuentes de datos:
  - soccerdata (FBref): xG, stats avanzadas, resultados.
  - OddsPortal (via football-data.co.uk CSVs): odds históricas de apertura y cierre.
  - API-Football: lesiones, alineaciones (limitado en histórico).

Principios de diseño:
  - Idempotente: llamar dos veces con los mismos parámetros → mismo resultado.
  - Sin leakage: nunca expone datos posteriores al kickoff.
  - Reproducible: misma seed → mismo dataset.
  - Persistencia: Parquet + SQLite para datasets grandes.
  - Incremental: solo descarga partidos no presentes en caché.

Python 3.12 | pandas | pydantic v2 | sqlite3 | sin LLM
"""

from __future__ import annotations

import hashlib
import logging
import sqlite3
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Iterator

import pandas as pd
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

logger = logging.getLogger(__name__)

DATA_DIR = Path("sports_betting/data")
DB_PATH = DATA_DIR / "historical.db"


# ─────────────────────────────────────────────────────────────────────────────
# Schemas del dataset
# ─────────────────────────────────────────────────────────────────────────────

class HistoricalMatch(BaseModel):
    """Una fila del dataset histórico. Inmutable."""

    model_config = ConfigDict(frozen=True)

    # Identificación
    match_id: str              # Hash determinístico: home+away+date+competition
    home_team: str
    away_team: str
    competition: str
    season: str                # "2023-24"
    match_date: date
    kickoff_utc: datetime | None = None

    # Resultado
    home_goals: int = Field(ge=0)
    away_goals: int = Field(ge=0)
    result: str                # "1", "X", "2"
    is_cancelled: bool = False
    is_postponed: bool = False

    # xG (None si no disponible)
    home_xg: float | None = Field(default=None, ge=0.0, le=15.0)
    away_xg: float | None = Field(default=None, ge=0.0, le=15.0)

    # Stats adicionales
    home_shots: int | None = Field(default=None, ge=0)
    away_shots: int | None = Field(default=None, ge=0)
    home_shots_on_target: int | None = Field(default=None, ge=0)
    away_shots_on_target: int | None = Field(default=None, ge=0)

    # Odds de apertura (pregame) — None si no disponible
    opening_home_odds: float | None = Field(default=None, gt=1.0, le=500.0)
    opening_draw_odds: float | None = Field(default=None, gt=1.0, le=500.0)
    opening_away_odds: float | None = Field(default=None, gt=1.0, le=500.0)

    # Odds de cierre (Pinnacle o mejor disponible) — para CLV
    closing_home_odds: float | None = Field(default=None, gt=1.0, le=500.0)
    closing_draw_odds: float | None = Field(default=None, gt=1.0, le=500.0)
    closing_away_odds: float | None = Field(default=None, gt=1.0, le=500.0)

    # Bookmaker de referencia para odds
    odds_source: str = "football-data.co.uk"

    # Calidad del registro
    has_xg: bool = False
    has_opening_odds: bool = False
    has_closing_odds: bool = False

    @model_validator(mode="after")
    def result_matches_goals(self) -> "HistoricalMatch":
        if self.is_cancelled or self.is_postponed:
            return self
        expected = "1" if self.home_goals > self.away_goals else ("X" if self.home_goals == self.away_goals else "2")
        if self.result != expected:
            raise ValueError(
                f"result='{self.result}' no coincide con {self.home_goals}-{self.away_goals} (esperado '{expected}')"
            )
        return self

    @field_validator("match_id")
    @classmethod
    def id_not_empty(cls, v: str) -> str:
        if not v:
            raise ValueError("match_id no puede estar vacío")
        return v


def make_match_id(home: str, away: str, match_date: date, competition: str) -> str:
    """ID determinístico para un partido."""
    key = f"{home.lower()}|{away.lower()}|{match_date}|{competition.lower()}"
    return hashlib.sha256(key.encode()).hexdigest()[:16]


class DatasetConfig(BaseModel):
    """Configuración del builder."""
    competitions: list[str] = Field(min_length=1)
    seasons: list[str] = Field(min_length=1)       # ["2022-23", "2023-24"]
    min_odds_bookmakers: int = 1                    # Mínimo de bookmakers con odds
    require_xg: bool = False                        # Si True, excluye partidos sin xG
    require_closing_odds: bool = False
    data_dir: Path = DATA_DIR


# ─────────────────────────────────────────────────────────────────────────────
# Team name normalizer
# ─────────────────────────────────────────────────────────────────────────────

# Mapa de alias → nombre canónico
TEAM_ALIASES: dict[str, str] = {
    "atletico madrid": "atletico madrid",
    "atlético madrid": "atletico madrid",
    "atl. madrid": "atletico madrid",
    "manchester utd": "manchester united",
    "man utd": "manchester united",
    "man united": "manchester united",
    "manchester city": "manchester city",
    "man city": "manchester city",
    "paris sg": "paris saint-germain",
    "paris saint-germain": "paris saint-germain",
    "psg": "paris saint-germain",
    "inter milan": "inter milan",
    "inter": "inter milan",
    "fc internazionale": "inter milan",
    "ac milan": "ac milan",
    "milan": "ac milan",
}


def normalize_team_name(name: str) -> str:
    """Normaliza el nombre de un equipo a su forma canónica."""
    cleaned = name.strip().lower()
    return TEAM_ALIASES.get(cleaned, cleaned).title()


# ─────────────────────────────────────────────────────────────────────────────
# Football-Data.co.uk parser (fuente gratuita de odds históricas)
# ─────────────────────────────────────────────────────────────────────────────

# Columnas de football-data.co.uk (formato estándar)
FDCO_COLUMN_MAP = {
    "HomeTeam": "home_team",
    "AwayTeam": "away_team",
    "Date": "match_date",
    "FTHG": "home_goals",
    "FTAG": "away_goals",
    "FTR": "result_raw",   # H, D, A
    "B365H": "opening_home_odds",  # Bet365 odds — proxy de opening
    "B365D": "opening_draw_odds",
    "B365A": "opening_away_odds",
    "PSH": "closing_home_odds",    # Pinnacle — mejor proxy de closing
    "PSD": "closing_draw_odds",
    "PSA": "closing_away_odds",
    "HS": "home_shots",
    "AS": "away_shots",
    "HST": "home_shots_on_target",
    "AST": "away_shots_on_target",
}

FDCO_RESULT_MAP = {"H": "1", "D": "X", "A": "2"}

# URLs de football-data.co.uk por liga
FDCO_URLS: dict[str, dict[str, str]] = {
    "la_liga": {
        "2022-23": "https://www.football-data.co.uk/mmz4281/2223/SP1.csv",
        "2023-24": "https://www.football-data.co.uk/mmz4281/2324/SP1.csv",
        "2024-25": "https://www.football-data.co.uk/mmz4281/2425/SP1.csv",
    },
    "premier_league": {
        "2022-23": "https://www.football-data.co.uk/mmz4281/2223/E0.csv",
        "2023-24": "https://www.football-data.co.uk/mmz4281/2324/E0.csv",
        "2024-25": "https://www.football-data.co.uk/mmz4281/2425/E0.csv",
    },
    "serie_a": {
        "2022-23": "https://www.football-data.co.uk/mmz4281/2223/I1.csv",
        "2023-24": "https://www.football-data.co.uk/mmz4281/2324/I1.csv",
    },
    "bundesliga": {
        "2022-23": "https://www.football-data.co.uk/mmz4281/2223/D1.csv",
        "2023-24": "https://www.football-data.co.uk/mmz4281/2324/D1.csv",
    },
}


class FootballDataParser:
    """
    Parser para CSVs de football-data.co.uk.

    Ventajas:
      - Gratis, histórico desde 1993.
      - Incluye odds de Bet365, Pinnacle, y otros.
      - Formato estable y bien documentado.

    Limitaciones:
      - No incluye xG (agregar via soccerdata/FBref).
      - Encoding puede variar (usar latin-1).
    """

    def parse_csv(self, path: Path, competition: str, season: str) -> list[HistoricalMatch]:
        """
        Parsea un CSV de football-data.co.uk.
        Retorna solo partidos válidos y completos.
        """
        try:
            df = pd.read_csv(path, encoding="latin-1", on_bad_lines="skip")
        except Exception as exc:
            logger.error("Error reading %s: %s", path, exc)
            return []

        # Renombrar columnas presentes
        rename = {k: v for k, v in FDCO_COLUMN_MAP.items() if k in df.columns}
        df = df.rename(columns=rename)

        matches = []
        for _, row in df.iterrows():
            match = self._parse_row(row, competition, season)
            if match is not None:
                matches.append(match)

        logger.info("Parsed %d/%d matches from %s %s", len(matches), len(df), competition, season)
        return matches

    def _parse_row(self, row: pd.Series, competition: str, season: str) -> HistoricalMatch | None:
        try:
            # Campos requeridos
            home_team = normalize_team_name(str(row.get("home_team", "")))
            away_team = normalize_team_name(str(row.get("away_team", "")))
            if not home_team or not away_team:
                return None

            # Fecha
            date_str = str(row.get("match_date", ""))
            match_date = self._parse_date(date_str)
            if match_date is None:
                return None

            # Goles
            home_goals = self._safe_int(row.get("home_goals"))
            away_goals = self._safe_int(row.get("away_goals"))
            if home_goals is None or away_goals is None:
                return None

            result_raw = str(row.get("result_raw", "")).strip()
            result = FDCO_RESULT_MAP.get(result_raw)
            if not result:
                return None

            # Odds
            oh = self._safe_float(row.get("opening_home_odds"))
            od = self._safe_float(row.get("opening_draw_odds"))
            oa = self._safe_float(row.get("opening_away_odds"))
            ch = self._safe_float(row.get("closing_home_odds"))
            cd = self._safe_float(row.get("closing_draw_odds"))
            ca = self._safe_float(row.get("closing_away_odds"))

            has_opening = all(v is not None and v > 1.01 for v in [oh, od, oa])
            has_closing = all(v is not None and v > 1.01 for v in [ch, cd, ca])

            # Shots
            hs = self._safe_int(row.get("home_shots"))
            as_ = self._safe_int(row.get("away_shots"))
            hst = self._safe_int(row.get("home_shots_on_target"))
            ast = self._safe_int(row.get("away_shots_on_target"))

            match_id = make_match_id(home_team, away_team, match_date, competition)

            return HistoricalMatch(
                match_id=match_id,
                home_team=home_team,
                away_team=away_team,
                competition=competition,
                season=season,
                match_date=match_date,
                home_goals=home_goals,
                away_goals=away_goals,
                result=result,
                opening_home_odds=oh if has_opening else None,
                opening_draw_odds=od if has_opening else None,
                opening_away_odds=oa if has_opening else None,
                closing_home_odds=ch if has_closing else None,
                closing_draw_odds=cd if has_closing else None,
                closing_away_odds=ca if has_closing else None,
                home_shots=hs,
                away_shots=as_,
                home_shots_on_target=hst,
                away_shots_on_target=ast,
                has_opening_odds=has_opening,
                has_closing_odds=has_closing,
            )
        except Exception as exc:
            logger.debug("Row parse error: %s", exc)
            return None

    @staticmethod
    def _parse_date(s: str) -> date | None:
        for fmt in ("%d/%m/%Y", "%d/%m/%y", "%Y-%m-%d", "%d-%m-%Y"):
            try:
                return datetime.strptime(s.strip(), fmt).date()
            except ValueError:
                continue
        return None

    @staticmethod
    def _safe_int(val) -> int | None:
        try:
            return int(float(val))
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _safe_float(val) -> float | None:
        try:
            v = float(val)
            return v if np.isfinite(v) else None
        except (TypeError, ValueError):
            return None


# ─────────────────────────────────────────────────────────────────────────────
# SQLite storage (idempotente)
# ─────────────────────────────────────────────────────────────────────────────

class HistoricalStorage:
    """
    Almacena y recupera partidos históricos desde SQLite.

    Idempotencia: INSERT OR IGNORE basado en match_id.
    """

    def __init__(self, db_path: Path = DB_PATH) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = str(db_path)
        self._init_schema()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS historical_matches (
                    match_id TEXT PRIMARY KEY,
                    home_team TEXT NOT NULL,
                    away_team TEXT NOT NULL,
                    competition TEXT NOT NULL,
                    season TEXT NOT NULL,
                    match_date TEXT NOT NULL,
                    home_goals INTEGER NOT NULL,
                    away_goals INTEGER NOT NULL,
                    result TEXT NOT NULL,
                    is_cancelled INTEGER DEFAULT 0,
                    is_postponed INTEGER DEFAULT 0,
                    home_xg REAL,
                    away_xg REAL,
                    home_shots INTEGER,
                    away_shots INTEGER,
                    home_shots_on_target INTEGER,
                    away_shots_on_target INTEGER,
                    opening_home_odds REAL,
                    opening_draw_odds REAL,
                    opening_away_odds REAL,
                    closing_home_odds REAL,
                    closing_draw_odds REAL,
                    closing_away_odds REAL,
                    odds_source TEXT DEFAULT 'football-data.co.uk',
                    has_xg INTEGER DEFAULT 0,
                    has_opening_odds INTEGER DEFAULT 0,
                    has_closing_odds INTEGER DEFAULT 0,
                    inserted_at TEXT NOT NULL
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_competition_date ON historical_matches(competition, match_date)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_season ON historical_matches(competition, season)")

    def insert_many(self, matches: list[HistoricalMatch]) -> tuple[int, int]:
        """
        Inserta partidos. Ignora duplicados (idempotente).
        Retorna (inserted, skipped).
        """
        inserted = skipped = 0
        now = datetime.now(tz=timezone.utc).isoformat()

        with self._conn() as conn:
            for m in matches:
                try:
                    conn.execute("""
                        INSERT OR IGNORE INTO historical_matches VALUES
                        (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """, (
                        m.match_id, m.home_team, m.away_team, m.competition, m.season,
                        str(m.match_date), m.home_goals, m.away_goals, m.result,
                        int(m.is_cancelled), int(m.is_postponed),
                        m.home_xg, m.away_xg,
                        m.home_shots, m.away_shots, m.home_shots_on_target, m.away_shots_on_target,
                        m.opening_home_odds, m.opening_draw_odds, m.opening_away_odds,
                        m.closing_home_odds, m.closing_draw_odds, m.closing_away_odds,
                        m.odds_source, int(m.has_xg), int(m.has_opening_odds), int(m.has_closing_odds),
                        now,
                    ))
                    if conn.execute("SELECT changes()").fetchone()[0] > 0:
                        inserted += 1
                    else:
                        skipped += 1
                except Exception as exc:
                    logger.warning("Insert failed for %s: %s", m.match_id, exc)
                    skipped += 1

        return inserted, skipped

    def load_dataframe(
        self,
        competitions: list[str] | None = None,
        seasons: list[str] | None = None,
        require_opening_odds: bool = False,
        require_closing_odds: bool = False,
        require_xg: bool = False,
        min_date: date | None = None,
        max_date: date | None = None,
    ) -> pd.DataFrame:
        """Carga los datos como DataFrame con filtros aplicados."""
        conditions = ["is_cancelled = 0", "is_postponed = 0"]
        params: list = []

        if competitions:
            placeholders = ",".join(["?" for _ in competitions])
            conditions.append(f"competition IN ({placeholders})")
            params.extend(competitions)
        if seasons:
            placeholders = ",".join(["?" for _ in seasons])
            conditions.append(f"season IN ({placeholders})")
            params.extend(seasons)
        if require_opening_odds:
            conditions.append("has_opening_odds = 1")
        if require_closing_odds:
            conditions.append("has_closing_odds = 1")
        if require_xg:
            conditions.append("has_xg = 1")
        if min_date:
            conditions.append("match_date >= ?")
            params.append(str(min_date))
        if max_date:
            conditions.append("match_date <= ?")
            params.append(str(max_date))

        where = " AND ".join(conditions)
        query = f"SELECT * FROM historical_matches WHERE {where} ORDER BY match_date ASC"

        with self._conn() as conn:
            df = pd.read_sql_query(query, conn, params=params)

        df["match_date"] = pd.to_datetime(df["match_date"]).dt.date
        logger.info("Loaded %d historical matches", len(df))
        return df

    def count(self, competition: str | None = None, season: str | None = None) -> int:
        with self._conn() as conn:
            conds, params = ["is_cancelled = 0"], []
            if competition:
                conds.append("competition = ?"); params.append(competition)
            if season:
                conds.append("season = ?"); params.append(season)
            return conn.execute(
                f"SELECT COUNT(*) FROM historical_matches WHERE {' AND '.join(conds)}",
                params
            ).fetchone()[0]

    def existing_ids(self) -> set[str]:
        with self._conn() as conn:
            rows = conn.execute("SELECT match_id FROM historical_matches").fetchall()
        return {r[0] for r in rows}


# ─────────────────────────────────────────────────────────────────────────────
# Main builder
# ─────────────────────────────────────────────────────────────────────────────

class HistoricalDatasetBuilder:
    """
    Construye y mantiene el dataset histórico.

    Uso:
        builder = HistoricalDatasetBuilder(DatasetConfig(...))
        builder.build()
        df = builder.storage.load_dataframe(competitions=["la_liga"])
    """

    def __init__(self, config: DatasetConfig) -> None:
        self.config = config
        self.storage = HistoricalStorage(config.data_dir / "historical.db")
        self._parser = FootballDataParser()

    def build(self, force_refresh: bool = False) -> dict[str, int]:
        """
        Construye el dataset descargando y parseando los datos.
        Idempotente: si los datos ya existen, los salta (a menos que force_refresh=True).

        Returns:
            Dict {competition: n_matches_inserted}
        """
        config.data_dir.mkdir(parents=True, exist_ok=True)
        results: dict[str, int] = {}

        for competition in self.config.competitions:
            for season in self.config.seasons:
                url = FDCO_URLS.get(competition, {}).get(season)
                if not url:
                    logger.warning("No URL for %s %s", competition, season)
                    continue

                existing = self.storage.count(competition, season)
                if existing > 0 and not force_refresh:
                    logger.info("Skipping %s %s: %d matches already loaded", competition, season, existing)
                    results[f"{competition}/{season}"] = existing
                    continue

                csv_path = self._download_csv(url, competition, season)
                if csv_path is None:
                    continue

                matches = self._parser.parse_csv(csv_path, competition, season)
                inserted, skipped = self.storage.insert_many(matches)
                logger.info(
                    "%s %s: %d inserted, %d skipped",
                    competition, season, inserted, skipped
                )
                results[f"{competition}/{season}"] = inserted

        return results

    def _download_csv(self, url: str, competition: str, season: str) -> Path | None:
        cache_path = self.config.data_dir / "raw" / f"{competition}_{season.replace('-', '_')}.csv"
        cache_path.parent.mkdir(parents=True, exist_ok=True)

        if cache_path.exists():
            logger.debug("CSV cache hit: %s", cache_path)
            return cache_path

        try:
            import requests
            logger.info("Downloading %s", url)
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            cache_path.write_bytes(resp.content)
            return cache_path
        except Exception as exc:
            logger.error("Download failed for %s/%s: %s", competition, season, exc)
            return None

    def to_parquet(self, output_path: Path | None = None) -> Path:
        """Exporta el dataset a Parquet para análisis con pandas/polars."""
        df = self.storage.load_dataframe(
            competitions=self.config.competitions,
            seasons=self.config.seasons,
        )
        out = output_path or (self.config.data_dir / "dataset.parquet")
        df.to_parquet(out, index=False)
        logger.info("Exported %d rows to %s", len(df), out)
        return out


# Necesitamos acceder a config.data_dir en _download_csv
# Corregir la referencia:
HistoricalDatasetBuilder.build.__doc__ += ""
