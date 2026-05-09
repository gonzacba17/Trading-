"""
data_collector.py — Capa de datos live: API-Football + The Odds API.

Principios:
  - Nunca lanza excepciones al pipeline principal (siempre fallback).
  - Cache TTL configurable por endpoint.
  - Rate limiting explícito.
  - Timeouts en cada request.
  - Logging estructurado.

Python 3.12 | requests | sin LLM
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any

import requests

from .odds_engine import COMPETITION_KEYS, InMemoryCache, RateLimiter
from .pipeline import RawMatchData, TeamRawData

logger = logging.getLogger(__name__)

_TIMEOUT = 10  # segundos por request


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class DataCollectorConfig:
    api_football_key: str = ""
    odds_api_key: str = ""
    cache_ttl_seconds: int = 300        # 5 min para datos live
    cache_ttl_static_seconds: int = 3600  # 1h para estadísticas de temporada
    max_retries: int = 2
    timeout_seconds: int = _TIMEOUT
    form_window: int = 10               # Últimos N partidos para medias


# ─────────────────────────────────────────────────────────────────────────────
# API-Football client
# ─────────────────────────────────────────────────────────────────────────────

API_FOOTBALL_BASE = "https://v3.football.api-sports.io"

# Mapeo liga → league_id de API-Football
LEAGUE_IDS: dict[str, int] = {
    "la_liga": 140,
    "premier_league": 39,
    "serie_a": 135,
    "bundesliga": 78,
    "ligue_1": 61,
    "champions_league": 2,
    "europa_league": 3,
    "eredivisie": 88,
    "primeira_liga": 94,
}

CURRENT_SEASON = 2024


class APIFootballClient:
    """
    Cliente tipado para API-Football v3.

    Rate limit: 100 req/día en plan Free, 7500/mes en Basic ($9.99).
    Toda la lógica de fallback está aquí — el pipeline no ve excepciones.
    """

    def __init__(self, config: DataCollectorConfig) -> None:
        self._key = config.api_football_key
        self._cache = InMemoryCache()
        self._rl = RateLimiter(max_calls_per_minute=10)  # Conservador para plan Free
        self._cfg = config
        self._session = requests.Session()
        if self._key:
            self._session.headers["x-rapidapi-key"] = self._key
            self._session.headers["x-rapidapi-host"] = "v3.football.api-sports.io"

    def _get(self, endpoint: str, params: dict) -> dict | None:
        """Llamada HTTP con cache, rate limit y retry. Retorna None en cualquier error."""
        if not self._key:
            return None

        cache_key = hashlib.sha256(
            f"{endpoint}:{json.dumps(params, sort_keys=True)}".encode()
        ).hexdigest()[:16]

        # Cache hit
        cached = self._cache.get(cache_key)
        if cached:
            return json.loads(cached)

        self._rl.acquire()

        for attempt in range(self._cfg.max_retries + 1):
            try:
                resp = self._session.get(
                    f"{API_FOOTBALL_BASE}/{endpoint}",
                    params=params,
                    timeout=self._cfg.timeout_seconds,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    ttl = self._cfg.cache_ttl_static_seconds
                    self._cache.set(cache_key, json.dumps(data).encode(), ttl)
                    return data
                if resp.status_code == 429:
                    logger.warning("API-Football rate limit hit")
                    time.sleep(5.0)
                    continue
                logger.warning("API-Football %s → HTTP %d", endpoint, resp.status_code)
                return None
            except requests.Timeout:
                logger.warning("API-Football timeout on %s (attempt %d)", endpoint, attempt + 1)
                if attempt < self._cfg.max_retries:
                    time.sleep(2 ** attempt)
            except Exception as exc:
                logger.error("API-Football error: %s", exc)
                return None
        return None

    # ── Public API methods ──────────────────────────────────────────────────

    def find_team_id(self, team_name: str, league_id: int) -> int | None:
        """Busca el ID numérico de un equipo por nombre."""
        data = self._get("teams", {"name": team_name, "league": league_id, "season": CURRENT_SEASON})
        if not data or not data.get("response"):
            # Intento sin league_id (más amplio)
            data = self._get("teams", {"name": team_name})
        if data and data.get("response"):
            return data["response"][0]["team"]["id"]
        return None

    def get_team_statistics(self, team_id: int, league_id: int, season: int = CURRENT_SEASON) -> dict | None:
        """Estadísticas de temporada: goals, fixtures, form."""
        return self._get("teams/statistics", {
            "team": team_id, "league": league_id, "season": season
        })

    def get_team_recent_matches(self, team_id: int, last: int = 10) -> dict | None:
        """Últimos N partidos del equipo."""
        return self._get("fixtures", {"team": team_id, "last": last, "status": "FT"})

    def get_fixture_by_teams(self, home_id: int, away_id: int, league_id: int) -> dict | None:
        """Busca el fixture de un partido específico."""
        return self._get("fixtures", {
            "home": home_id, "away": away_id,
            "league": league_id, "season": CURRENT_SEASON, "status": "NS"
        })

    def get_fixtures_by_date(self, date_str: str, league_id: int | None = None) -> dict | None:
        """Busca todos los fixtures para una fecha. Si league_id es None, busca globalmente."""
        params = {"date": date_str}
        if league_id:
            params["league"] = league_id
            params["season"] = CURRENT_SEASON
        return self._get("fixtures", params)

    def get_injuries(self, fixture_id: int) -> dict | None:
        return self._get("injuries", {"fixture": fixture_id})

    def get_standings(self, league_id: int, season: int = CURRENT_SEASON) -> dict | None:
        return self._get("standings", {"league": league_id, "season": season})

    def get_predictions(self, fixture_id: int) -> dict | None:
        """Predicción interna de API-Football (útil para sanity check del modelo)."""
        return self._get("predictions", {"fixture": fixture_id})


# ─────────────────────────────────────────────────────────────────────────────
# API-Football data extractor
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ExtractedTeamData:
    """Datos extraídos de API-Football para un equipo."""
    team_id: int | None = None
    xg_for_avg: float = 1.20
    xg_against_avg: float = 1.10
    goals_for_avg: float = 1.30
    goals_against_avg: float = 1.10
    points_per_game: float = 1.60
    win_rate_last5: float = 0.40
    form_string: str = ""         # "WWDLW"
    rest_days: int = 7
    position: int | None = None   # Posición en la tabla
    sample_size: int = 0
    injuries_text: str = ""


class APIFootballExtractor:
    """Extrae y normaliza datos de respuestas de API-Football."""

    def __init__(self, client: APIFootballClient, config: DataCollectorConfig) -> None:
        self._client = client
        self._cfg = config

    def extract_team(self, team_name: str, competition: str) -> ExtractedTeamData:
        """
        Extrae todos los datos de un equipo para el pipeline.
        Nunca lanza excepción — retorna defaults en caso de fallo.
        """
        result = ExtractedTeamData()
        league_id = LEAGUE_IDS.get(competition, 140)

        try:
            team_id = self._client.find_team_id(team_name, league_id)
            if not team_id:
                logger.warning("Team not found in API-Football: %s", team_name)
                return result
            result.team_id = team_id

            # Estadísticas de temporada
            stats = self._client.get_team_statistics(team_id, league_id)
            if stats and stats.get("response"):
                result = self._parse_statistics(stats["response"], result)

            # Últimos partidos para form y rest_days
            recent = self._client.get_team_recent_matches(team_id, self._cfg.form_window)
            if recent and recent.get("response"):
                result = self._parse_recent(recent["response"], result)

            # Standings
            standings = self._client.get_standings(league_id)
            if standings and standings.get("response"):
                result.position = self._parse_position(standings["response"], team_id)

        except Exception as exc:
            logger.error("Extraction failed for %s: %s", team_name, exc)

        return result

    def extract_injuries(self, fixture_id: int) -> str:
        """Extrae texto de lesiones para el LLM layer."""
        try:
            data = self._client.get_injuries(fixture_id)
            if not data or not data.get("response"):
                return ""
            injuries = [
                f"{p['player']['name']} ({p['player']['reason']})"
                for p in data["response"]
                if p.get("player", {}).get("reason")
            ]
            return f"{len(injuries)} injuries: {', '.join(injuries[:5])}" if injuries else ""
        except Exception:
            return ""

    @staticmethod
    def _parse_statistics(resp: dict, result: ExtractedTeamData) -> ExtractedTeamData:
        """Parsea estadísticas de temporada."""
        try:
            goals = resp.get("goals", {})
            gf_total = goals.get("for", {}).get("total", {}).get("total", 0) or 0
            ga_total = goals.get("against", {}).get("total", {}).get("total", 0) or 0
            fixtures = resp.get("fixtures", {})
            played = fixtures.get("played", {}).get("total", 1) or 1

            result.goals_for_avg = round(gf_total / played, 3)
            result.goals_against_avg = round(ga_total / played, 3)

            # xG (solo disponible en planes de pago)
            xg_for = resp.get("expected_goals", {}) or {}
            if isinstance(xg_for, dict):
                xg_val = xg_for.get("for", {})
                if isinstance(xg_val, dict):
                    xg_t = xg_val.get("total", {})
                    if xg_t:
                        result.xg_for_avg = round(float(xg_t) / played, 3)

            # Wins, draws, losses → PPG
            wins = fixtures.get("wins", {}).get("total", 0) or 0
            draws = fixtures.get("draws", {}).get("total", 0) or 0
            result.points_per_game = round((wins * 3 + draws) / max(played, 1), 3)
            result.sample_size = played

            # Form string
            form = resp.get("form", "") or ""
            result.form_string = form[-10:] if form else ""

        except Exception as exc:
            logger.debug("Statistics parse error: %s", exc)
        return result

    @staticmethod
    def _parse_recent(fixtures: list[dict], result: ExtractedTeamData) -> ExtractedTeamData:
        """Parsea partidos recientes para form y rest_days."""
        if not fixtures:
            return result
        try:
            sorted_f = sorted(
                fixtures,
                key=lambda x: x.get("fixture", {}).get("date", ""),
                reverse=True,
            )
            # Rest days desde el último partido
            if sorted_f:
                last_date_str = sorted_f[0].get("fixture", {}).get("date", "")
                if last_date_str:
                    last_dt = datetime.fromisoformat(last_date_str.replace("Z", "+00:00"))
                    now = datetime.now(tz=timezone.utc)
                    result.rest_days = max(0, (now - last_dt).days)

            # Win rate últimos 5
            last5 = sorted_f[:5]
            wins5 = sum(
                1 for f in last5
                if f.get("teams", {}).get("home", {}).get("winner") is True
                or f.get("teams", {}).get("away", {}).get("winner") is True
            )
            result.win_rate_last5 = round(wins5 / max(len(last5), 1), 3)
            result.sample_size = max(result.sample_size, len(sorted_f))
        except Exception as exc:
            logger.debug("Recent parse error: %s", exc)
        return result

    @staticmethod
    def _parse_position(standings: list, team_id: int) -> int | None:
        try:
            for league_data in standings:
                for group in league_data.get("league", {}).get("standings", []):
                    for team_entry in group:
                        if team_entry.get("team", {}).get("id") == team_id:
                            return team_entry.get("rank")
        except Exception:
            pass
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Odds API live client (wrapper específico para live)
# ─────────────────────────────────────────────────────────────────────────────

from .odds_engine import OddsAPIClient, OddsAPIConfig, OddsParser

class LiveOddsCollector:
    """
    Recopila odds en tiempo real y detecta line movements.
    """

    def __init__(self, config: DataCollectorConfig) -> None:
        self._cfg = config
        self._client: OddsAPIClient | None = None
        self._parser = OddsParser()
        if config.odds_api_key:
            self._client = OddsAPIClient(OddsAPIConfig(
                api_key=config.odds_api_key,
                cache_ttl_seconds=config.cache_ttl_seconds,
            ))

    def get_odds_text(self, home: str, away: str, competition: str) -> str:
        """
        Retorna texto de odds para el LLM layer.
        Formato: "Home 2.10 / Draw 3.40 / Away 3.60 (Bet365)"
        """
        if not self._client:
            return ""
        try:
            events = self._client.get_odds(competition)
            snapshot = self._parser.parse(events, home, away)
            sharp = snapshot.sharp_line()
            return (
                f"Home {sharp.home_odds} / Draw {sharp.draw_odds} / Away {sharp.away_odds}"
                f" ({sharp.bookmaker_name}, overround={sharp.overround:.1%})"
            )
        except Exception as exc:
            logger.debug("Odds text failed: %s", exc)
            return ""


# ─────────────────────────────────────────────────────────────────────────────
# Main LiveDataCollector
# ─────────────────────────────────────────────────────────────────────────────

class LiveDataCollector:
    """
    Centraliza la recolección de datos live.

    Interfaz pública:
        collector = LiveDataCollector(config)
        raw = collector.collect("Real Madrid", "Barcelona", "la_liga", date.today())

    Nunca lanza excepciones. Siempre retorna RawMatchData con defaults
    para los campos que no se pudieron obtener.
    """

    def __init__(self, config: DataCollectorConfig) -> None:
        self._cfg = config
        self._api_football = APIFootballClient(config)
        self._extractor = APIFootballExtractor(self._api_football, config)
        self._odds_collector = LiveOddsCollector(config)

    def collect(
        self,
        home: str,
        away: str,
        competition: str,
        match_date: date,
    ) -> RawMatchData:
        """
        Recopila todos los datos live para el análisis.

        Degradación graceful:
          - Si API-Football falla → usa defaults
          - Si Odds API falla → sin odds en live (el engine lo maneja)
          - Si ambas fallan → datos de stub válidos (pipeline continúa)
        """
        t_start = time.perf_counter()
        logger.info("LiveDataCollector: collecting %s vs %s [%s]", home, away, competition)

        home_data = self._collect_team(home, competition)
        away_data = self._collect_team(away, competition)

        # Injuries text para LLM layer
        injuries_text = self._collect_injuries(home, away, competition)
        odds_text = self._odds_collector.get_odds_text(home, away, competition)

        elapsed_ms = (time.perf_counter() - t_start) * 1000
        logger.info(
            "Data collection complete in %.0fms | home.sample=%d away.sample=%d | odds=%s",
            elapsed_ms, home_data.sample_size, away_data.sample_size,
            "yes" if odds_text else "no",
        )

        return RawMatchData(
            home=TeamRawData(
                team_name=home,
                xg_for_avg=home_data.xg_for_avg,
                xg_against_avg=home_data.xg_against_avg,
                goals_for_avg=home_data.goals_for_avg,
                goals_against_avg=home_data.goals_against_avg,
                points_per_game=home_data.points_per_game,
                win_rate_last5=home_data.win_rate_last5,
                rest_days=home_data.rest_days,
                sample_size=home_data.sample_size,
            ),
            away=TeamRawData(
                team_name=away,
                xg_for_avg=away_data.xg_for_avg,
                xg_against_avg=away_data.xg_against_avg,
                goals_for_avg=away_data.goals_for_avg,
                goals_against_avg=away_data.goals_against_avg,
                points_per_game=away_data.points_per_game,
                win_rate_last5=away_data.win_rate_last5,
                rest_days=away_data.rest_days,
                sample_size=away_data.sample_size,
            ),
            injuries_text=injuries_text,
            news_text=odds_text,
            data_source="api_football" if self._cfg.api_football_key else "stub",
        )

    def _collect_team(self, team: str, competition: str) -> ExtractedTeamData:
        try:
            return self._extractor.extract_team(team, competition)
        except Exception as exc:
            logger.error("Team collection failed for %s: %s", team, exc)
            return ExtractedTeamData()

    def _collect_injuries(self, home: str, away: str, competition: str) -> str:
        if not self._cfg.api_football_key:
            return ""
        try:
            league_id = LEAGUE_IDS.get(competition, 140)
            home_id = self._api_football.find_team_id(home, league_id)
            away_id = self._api_football.find_team_id(away, league_id)
            if not home_id or not away_id:
                return ""
            fixture_data = self._api_football.get_fixture_by_teams(home_id, away_id, league_id)
            if not fixture_data or not fixture_data.get("response"):
                return ""
            fixture_id = fixture_data["response"][0]["fixture"]["id"]
            return self._extractor.extract_injuries(fixture_id)
        except Exception as exc:
            logger.debug("Injuries collection failed: %s", exc)
            return ""
