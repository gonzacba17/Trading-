"""
odds_engine.py — Ingestión, normalización y análisis de odds.

Componentes:
  - OddsAPIClient: HTTP client con rate limiting y cache.
  - OddsParser: Convierte respuesta cruda de API a MarketSnapshot.
  - EdgeCalculator: Compara probabilidades del modelo contra odds.

Rate limiting: The Odds API tiene cuota mensual (no por segundo).
Cache: TTL en memoria (5 min default). Redis-ready via protocolo.

Python 3.12 | requests | sin LLM
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Protocol

import requests

from .schemas import (
    BookmakerLine,
    EdgeResult,
    Market,
    MarketSnapshot,
    ProbabilityResult,
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Exceptions
# ─────────────────────────────────────────────────────────────────────────────

class OddsEngineError(Exception):
    """Error base del odds engine."""


class APIAuthError(OddsEngineError):
    """API key inválida o expirada."""


class APIRateLimitError(OddsEngineError):
    """Cuota de la API excedida."""


class APIResponseError(OddsEngineError):
    """Respuesta de API inesperada (5xx, malformed JSON, etc.)."""


class MatchNotFoundError(OddsEngineError):
    """Partido no encontrado en los eventos disponibles."""


class NoOddsAvailableError(OddsEngineError):
    """Partido encontrado pero sin líneas de bookmakers."""


# ─────────────────────────────────────────────────────────────────────────────
# Cache protocol (permite inyectar Redis u otro backend)
# ─────────────────────────────────────────────────────────────────────────────

class CacheProtocol(Protocol):
    def get(self, key: str) -> bytes | None: ...
    def set(self, key: str, value: bytes, ttl_seconds: int) -> None: ...
    def delete(self, key: str) -> None: ...


class InMemoryCache:
    """
    Cache en memoria con TTL. Thread-safe.
    Uso en producción: reemplazar con RedisCache.
    """

    def __init__(self) -> None:
        self._store: dict[str, tuple[float, bytes]] = {}
        self._lock = threading.Lock()

    def get(self, key: str) -> bytes | None:
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            expires_at, value = entry
            if time.monotonic() > expires_at:
                del self._store[key]
                return None
            return value

    def set(self, key: str, value: bytes, ttl_seconds: int) -> None:
        with self._lock:
            self._store[key] = (time.monotonic() + ttl_seconds, value)

    def delete(self, key: str) -> None:
        with self._lock:
            self._store.pop(key, None)

    def clear_expired(self) -> int:
        """Elimina entradas expiradas. Llamar periódicamente."""
        now = time.monotonic()
        with self._lock:
            expired = [k for k, (exp, _) in self._store.items() if now > exp]
            for k in expired:
                del self._store[k]
        return len(expired)


# ─────────────────────────────────────────────────────────────────────────────
# Rate limiter (token bucket simple)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class RateLimiter:
    """
    Token bucket para rate limiting.

    The Odds API no tiene límite por segundo, sino mensual.
    Este rate limiter protege contra llamadas accidentalmente repetidas
    en loops sin cache.
    """
    max_calls_per_minute: int = 60
    _calls: list[float] = field(default_factory=list, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def acquire(self) -> None:
        """Bloquea si se excede el límite. No lanza excepción, solo espera."""
        with self._lock:
            now = time.monotonic()
            # Eliminar llamadas de más de 60 segundos atrás
            self._calls = [t for t in self._calls if now - t < 60.0]
            if len(self._calls) >= self.max_calls_per_minute:
                sleep_time = 60.0 - (now - self._calls[0])
                logger.warning(
                    "Rate limit: sleeping %.1fs before next API call", sleep_time
                )
                time.sleep(max(0.0, sleep_time))
                self._calls = []
            self._calls.append(time.monotonic())


# ─────────────────────────────────────────────────────────────────────────────
# The Odds API client
# ─────────────────────────────────────────────────────────────────────────────

COMPETITION_KEYS: dict[str, str] = {
    "la_liga": "soccer_spain_la_liga",
    "premier_league": "soccer_epl",
    "champions_league": "soccer_uefa_champs_league",
    "serie_a": "soccer_italy_serie_a",
    "bundesliga": "soccer_germany_bundesliga",
    "ligue_1": "soccer_france_ligue_one",
    "eredivisie": "soccer_netherlands_eredivisie",
    "primeira_liga": "soccer_portugal_primeira_liga",
}


@dataclass
class OddsAPIConfig:
    api_key: str
    base_url: str = "https://api.the-odds-api.com/v4"
    regions: str = "eu"         # "eu", "uk", "us", "au"
    odds_format: str = "decimal"
    timeout_seconds: int = 10
    cache_ttl_seconds: int = 300  # 5 minutos
    max_retries: int = 2


class OddsAPIClient:
    """
    HTTP client para The Odds API v4.

    Características:
      - Cache automático (InMemoryCache o inyectado via CacheProtocol).
      - Rate limiting via token bucket.
      - Retries en errores 5xx (no en 4xx).
      - Logging de cuota restante.
      - Raises tipados (APIAuthError, APIRateLimitError, APIResponseError).
    """

    def __init__(
        self,
        config: OddsAPIConfig,
        cache: CacheProtocol | None = None,
        rate_limiter: RateLimiter | None = None,
    ) -> None:
        self._cfg = config
        self._cache = cache or InMemoryCache()
        self._rate_limiter = rate_limiter or RateLimiter()
        self._session = requests.Session()
        self._session.headers["Accept"] = "application/json"
        self._session.headers["User-Agent"] = "SportsAnalysisSystem/1.0"

    def get_odds(
        self,
        competition: str,
        markets: str = "h2h",
    ) -> list[dict]:
        """
        Obtiene odds actuales para una competición.

        Args:
            competition: Key de la competición (ver COMPETITION_KEYS) o sport key directo.
            markets: Mercados a obtener: "h2h", "totals", "spreads".

        Returns:
            Lista de eventos con odds de bookmakers.

        Raises:
            APIAuthError: API key inválida.
            APIRateLimitError: Cuota mensual excedida.
            APIResponseError: Error de servidor o JSON malformado.
        """
        sport_key = COMPETITION_KEYS.get(competition, competition)
        cache_key = self._cache_key(sport_key=sport_key, markets=markets)

        # Cache hit
        cached = self._cache.get(cache_key)
        if cached:
            logger.debug("Cache hit: %s/%s", sport_key, markets)
            return json.loads(cached)

        # Rate limit + HTTP call
        self._rate_limiter.acquire()
        data = self._call_with_retry(
            endpoint=f"sports/{sport_key}/odds",
            params={
                "apiKey": self._cfg.api_key,
                "regions": self._cfg.regions,
                "markets": markets,
                "oddsFormat": self._cfg.odds_format,
            },
        )

        self._cache.set(cache_key, json.dumps(data).encode(), self._cfg.cache_ttl_seconds)
        return data

    def get_active_sports(self) -> list[dict]:
        """Obtiene la lista dinámica de deportes activos de Odds API."""
        cache_key = "odds:active_sports"
        cached = self._cache.get(cache_key)
        if cached:
            return json.loads(cached)
            
        self._rate_limiter.acquire()
        data = self._call_with_retry("sports", {"apiKey": self._cfg.api_key})
        self._cache.set(cache_key, json.dumps(data).encode(), 86400) # Cache de 24h
        return data

    def _call_with_retry(self, endpoint: str, params: dict) -> list[dict]:
        url = f"{self._cfg.base_url}/{endpoint}"
        last_exc: Exception | None = None

        for attempt in range(self._cfg.max_retries + 1):
            if attempt > 0:
                time.sleep(2 ** attempt)  # Exponential backoff: 2s, 4s, ...

            try:
                resp = self._session.get(url, params=params, timeout=self._cfg.timeout_seconds)
            except requests.Timeout as exc:
                last_exc = APIResponseError(f"Timeout after {self._cfg.timeout_seconds}s")
                logger.warning("Request timeout (attempt %d)", attempt + 1)
                continue
            except requests.ConnectionError as exc:
                last_exc = APIResponseError(f"Connection error: {exc}")
                logger.warning("Connection error (attempt %d): %s", attempt + 1, exc)
                continue

            # Log remaining quota
            self._log_quota(resp)

            if resp.status_code == 401:
                raise APIAuthError("Invalid or missing API key")
            if resp.status_code == 422:
                raise APIResponseError(f"Invalid request params: {resp.text[:200]}")
            if resp.status_code == 429:
                raise APIRateLimitError(
                    "Monthly quota exceeded. Check your plan at the-odds-api.com"
                )
            if resp.status_code >= 500:
                last_exc = APIResponseError(f"Server error {resp.status_code}")
                logger.warning("Server error %d (attempt %d)", resp.status_code, attempt + 1)
                continue
            if not resp.ok:
                raise APIResponseError(f"HTTP {resp.status_code}: {resp.text[:200]}")

            try:
                return resp.json()
            except ValueError as exc:
                raise APIResponseError(f"Invalid JSON response: {exc}") from exc

        raise last_exc or APIResponseError("Max retries exceeded")

    @staticmethod
    def _log_quota(resp: requests.Response) -> None:
        remaining = resp.headers.get("x-requests-remaining")
        used = resp.headers.get("x-requests-used")
        if remaining:
            level = logging.WARNING if int(remaining) < 50 else logging.INFO
            logger.log(level, "Odds API quota: used=%s remaining=%s", used, remaining)

    @staticmethod
    def _cache_key(**kwargs) -> str:
        payload = json.dumps(kwargs, sort_keys=True).encode()
        return f"odds:{hashlib.sha256(payload).hexdigest()[:16]}"


# ─────────────────────────────────────────────────────────────────────────────
# Odds parser
# ─────────────────────────────────────────────────────────────────────────────

class OddsParser:
    """
    Convierte la respuesta JSON de The Odds API en MarketSnapshot.

    Matching de equipos: tolerante a variaciones de nombre
    (e.g., "FC Barcelona" vs "Barcelona", "Real Madrid CF" vs "Real Madrid").
    """

    def parse(
        self,
        raw_events: list[dict],
        home_team: str,
        away_team: str,
    ) -> MarketSnapshot:
        """
        Encuentra el partido y extrae todas las líneas disponibles.

        Raises:
            MatchNotFoundError: Si el partido no está en los eventos.
            NoOddsAvailableError: Si el partido está pero sin líneas válidas.
        """
        event = self._find_event(raw_events, home_team, away_team)
        lines = self._extract_lines(event)

        if not lines:
            raise NoOddsAvailableError(
                f"No valid h2h lines for {home_team} vs {away_team}"
            )

        return MarketSnapshot(
            event_id=event.get("id", ""),
            home_team=event.get("home_team", home_team),
            away_team=event.get("away_team", away_team),
            competition=event.get("sport_key", ""),
            commence_time=datetime.fromisoformat(
                event.get("commence_time", datetime.now(tz=timezone.utc).isoformat())
            ),
            lines=lines,
            fetched_at=datetime.now(tz=timezone.utc),
        )

    def _find_event(
        self, events: list[dict], home: str, away: str
    ) -> dict:
        """Busca el partido por nombre de equipo con matching flexible."""
        from .entity_resolver import EntityResolver
        
        home_candidates = [e.get("home_team", "") for e in events]
        away_candidates = [e.get("away_team", "") for e in events]
        
        matched_home = EntityResolver.resolve_team(home, home_candidates)
        matched_away = EntityResolver.resolve_team(away, away_candidates)
        
        if matched_home and matched_away:
            for event in events:
                if event.get("home_team") == matched_home and event.get("away_team") == matched_away:
                    return event

        raise MatchNotFoundError(
            f"Match '{home} vs {away}' not found in {len(events)} events. "
            f"Resolved as: {matched_home} vs {matched_away}"
        )

    def _extract_lines(self, event: dict) -> list[BookmakerLine]:
        """Extrae líneas h2h de todos los bookmakers, descartando las inválidas."""
        lines: list[BookmakerLine] = []
        home_name = event.get("home_team", "")
        away_name = event.get("away_team", "")
        fetched_at = datetime.now(tz=timezone.utc)

        for bm_data in event.get("bookmakers", []):
            bm_key = bm_data.get("key", "")
            bm_name = bm_data.get("title", bm_key)

            for market_data in bm_data.get("markets", []):
                if market_data.get("key") != "h2h":
                    continue

                outcomes = {o["name"]: float(o["price"]) for o in market_data.get("outcomes", [])}
                home_odds = outcomes.get(home_name)
                draw_odds = outcomes.get("Draw")
                away_odds = outcomes.get(away_name)

                if not all(v and v > 1.01 for v in [home_odds, draw_odds, away_odds]):
                    logger.debug("Skipping incomplete/invalid line from %s", bm_key)
                    continue

                try:
                    line = BookmakerLine(
                        bookmaker_key=bm_key,
                        bookmaker_name=bm_name,
                        home_odds=home_odds,
                        draw_odds=draw_odds,
                        away_odds=away_odds,
                        fetched_at=fetched_at,
                    )
                    lines.append(line)
                except Exception as exc:
                    logger.debug("Invalid line from %s: %s", bm_key, exc)

        return lines


# ─────────────────────────────────────────────────────────────────────────────
# Edge calculator
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class EdgeConfig:
    min_edge: float = 0.02         # 2% mínimo para considerar value
    min_confidence: float = 0.60   # Confidence del modelo
    markets_to_analyze: tuple[Market, ...] = (
        Market.HOME_WIN, Market.DRAW, Market.AWAY_WIN
    )


class EdgeCalculator:
    """
    Compara probabilidades del modelo contra el mercado.

    El mercado "justo" (fair) es la probabilidad sin margen del libro.
    Usamos la línea sharp (menor overround) para la comparación.

    edge = model_prob - fair_implied_prob
    ev   = model_prob * best_odds - 1.0
    """

    def __init__(self, config: EdgeConfig | None = None) -> None:
        self._cfg = config or EdgeConfig()

    def analyze(
        self,
        model_probs: ProbabilityResult,
        market: MarketSnapshot,
    ) -> list[EdgeResult]:
        """
        Calcula EdgeResult para cada mercado configurado.

        Returns:
            Lista de EdgeResult ordenada por edge descendente.
            Vacía si no hay líneas válidas.
        """
        sharp = market.sharp_line()
        fair_home, fair_draw, fair_away = sharp.fair_probabilities()

        fair_probs: dict[Market, float] = {
            Market.HOME_WIN: fair_home,
            Market.DRAW: fair_draw,
            Market.AWAY_WIN: fair_away,
        }

        results: list[EdgeResult] = []

        for mkt in self._cfg.markets_to_analyze:
            if mkt not in fair_probs:
                continue

            model_p = model_probs.for_market(mkt)
            fair_p = fair_probs[mkt]

            best_odds_val, best_bm = market.best_odds_for(mkt)

            edge = model_p - fair_p
            ev = model_p * best_odds_val - 1.0

            try:
                result = EdgeResult(
                    market=mkt,
                    model_probability=round(model_p, 6),
                    fair_implied_prob=round(fair_p, 6),
                    raw_implied_prob=round(1.0 / getattr(sharp, f"{mkt.name.lower().replace('_', '_')[0:4]}_odds", best_odds_val), 6),
                    best_odds=best_odds_val,
                    best_bookmaker=best_bm,
                    sharp_odds=getattr(sharp, self._market_to_attr(mkt)),
                    sharp_bookmaker=sharp.bookmaker_key,
                    edge=edge,
                    expected_value=ev,
                    overround=sharp.overround,
                )
                results.append(result)

                flag = "✅" if result.has_value else "  "
                logger.info(
                    "%s %s: model=%.1f%% fair=%.1f%% edge=%+.1f%% EV=%+.1f%% odds=%.2f",
                    flag, mkt.value,
                    model_p * 100, fair_p * 100, edge * 100, ev * 100, best_odds_val,
                )
            except Exception as exc:
                logger.warning("EdgeResult validation failed for %s: %s", mkt, exc)

        results.sort(key=lambda r: r.edge, reverse=True)
        return results

    def top_value(
        self,
        results: list[EdgeResult],
        model_confidence: float,
    ) -> EdgeResult | None:
        """
        Retorna la mejor oportunidad de value, o None.

        Criterios:
          1. edge >= min_edge (2%)
          2. EV > 0
          3. model_confidence >= min_confidence
        """
        if model_confidence < self._cfg.min_confidence:
            logger.info(
                "Confidence %.0f%% below min %.0f%%. No value bet.",
                model_confidence * 100, self._cfg.min_confidence * 100,
            )
            return None

        value_bets = [r for r in results if r.has_value]
        if not value_bets:
            logger.info("No markets with edge >= %.0f%%", self._cfg.min_edge * 100)
            return None

        return value_bets[0]

    @staticmethod
    def _market_to_attr(market: Market) -> str:
        return {
            Market.HOME_WIN: "home_odds",
            Market.DRAW: "draw_odds",
            Market.AWAY_WIN: "away_odds",
        }.get(market, "home_odds")
