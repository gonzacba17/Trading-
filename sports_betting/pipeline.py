"""
pipeline.py — Orchestrador lineal del sistema.

7 pasos. Sin loops. Sin LangGraph. Sin multi-agent.
Determinístico dado el mismo input + mismo estado de APIs.

Flujo:
  1. Validate input         → MatchRequest (Pydantic)
  2. Collect data           → RawMatchData (APIs externas)
  3. Build features         → MatchFeatures (Python puro)
  4. Calculate probabilities → ProbabilityResult (Poisson + Elo)
  5. Fetch & analyze odds   → EdgeResult list (The Odds API)
  6. Calculate stake        → StakeResult (Kelly math)
  7. LLM context (optional) → QualitativeContext
  8. Build output           → AnalysisResult (Pydantic validated)

Cada paso es independiente y testeable en aislamiento.

Python 3.12 | sin LangGraph
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from .odds_engine import (
    EdgeCalculator,
    EdgeConfig,
    MatchNotFoundError,
    NoOddsAvailableError,
    OddsAPIClient,
    OddsAPIConfig,
    OddsParser,
)
from .probability_engine import ProbabilityEngine, ProbabilityEngineConfig
from .risk_engine import RiskEngine, closing_line_value, expected_value
from .schemas import (
    AnalysisResult,
    BankrollConfig,
    BettingAction,
    DataQuality,
    Market,
    MatchFeatures,
    MatchRequest,
    ProbabilityResult,
    QualitativeContext,
    RiskTier,
    StakeResult,
    TeamFeatures,
)

logger = logging.getLogger(__name__)

VERSION = "1.0.0"


# ─────────────────────────────────────────────────────────────────────────────
# Exceptions
# ─────────────────────────────────────────────────────────────────────────────

class PipelineError(Exception):
    """Error base del pipeline."""


class DataCollectionError(PipelineError):
    """Fallo en la recopilación de datos externos."""


class FeatureEngineeringError(PipelineError):
    """Fallo en la construcción de features."""


# ─────────────────────────────────────────────────────────────────────────────
# Raw data model
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TeamRawData:
    """Datos crudos de un equipo. Rellenados por DataCollector."""
    team_name: str
    xg_for_avg: float = 1.20
    xg_against_avg: float = 1.10
    goals_for_avg: float = 1.30
    goals_against_avg: float = 1.10
    elo_rating: float = 1500.0
    points_per_game: float = 1.60
    win_rate_last5: float = 0.40
    rest_days: int = 7
    sample_size: int = 10


@dataclass
class RawMatchData:
    """Datos crudos de un partido. Output de DataCollector."""
    home: TeamRawData
    away: TeamRawData
    is_neutral_venue: bool = False
    is_high_stakes: bool = False
    h2h_home_win_rate: float | None = None
    h2h_avg_goals: float | None = None
    injuries_text: str = ""
    news_text: str = ""
    data_source: str = "stub"  # "api_football", "fbref", "stub"


# ─────────────────────────────────────────────────────────────────────────────
# Data Collector (stub — implementar con APIs reales)
# ─────────────────────────────────────────────────────────────────────────────

class DataCollector:
    """
    Recopila datos de APIs externas.

    Implementar con:
      - API-Football (/fixtures, /teams/statistics, /injuries)
      - soccerdata (FBref) para xG histórico
      - Elo propio (calcular y almacenar en DB)

    El stub devuelve datos de ejemplo para desarrollo y testing.
    Reemplazar `_fetch_*` methods con llamadas reales a APIs.
    """

    def __init__(
        self,
        api_football_key: str = "",
        use_stub: bool = True,
    ) -> None:
        self._key = api_football_key
        self._use_stub = use_stub or not api_football_key

    def collect(
        self,
        home_team: str,
        away_team: str,
        competition: str,
        match_date: str,
    ) -> RawMatchData:
        """
        Recopila todos los datos necesarios.

        Raises:
            DataCollectionError: Si la API falla y no hay fallback.
        """
        if self._use_stub:
            logger.warning(
                "DataCollector en modo STUB. "
                "Configurar API_FOOTBALL_KEY para datos reales."
            )
            return self._stub_data(home_team, away_team)

        try:
            return self._fetch_from_api(home_team, away_team, competition, match_date)
        except Exception as exc:
            logger.error("API data collection failed: %s. Falling back to stub.", exc)
            raise DataCollectionError(str(exc)) from exc

    def _stub_data(self, home_team: str, away_team: str) -> RawMatchData:
        """Datos de ejemplo. Solo para desarrollo."""
        return RawMatchData(
            home=TeamRawData(team_name=home_team),
            away=TeamRawData(team_name=away_team),
            injuries_text=f"No injury data (stub mode)",
            news_text="No news data (stub mode)",
            data_source="stub",
        )

    def _fetch_from_api(
        self, home: str, away: str, competition: str, match_date: str
    ) -> RawMatchData:
        """
        TODO: Implementar con API-Football.

        Endpoints:
          GET /v3/fixtures?date={date}&league={league_id}&season={season}
          GET /v3/teams/statistics?team={id}&league={id}&season={season}
          GET /v3/injuries?fixture={id}
        """
        raise NotImplementedError("Implementar con API-Football")


# ─────────────────────────────────────────────────────────────────────────────
# Feature Engine
# ─────────────────────────────────────────────────────────────────────────────

class FeatureEngine:
    """
    Construye MatchFeatures a partir de RawMatchData.
    CERO LLM. Python puro.
    """

    def build(self, raw: RawMatchData, request: MatchRequest) -> MatchFeatures:
        """
        Convierte datos crudos a features normalizadas.

        Raises:
            FeatureEngineeringError: Si los datos son inválidos para construir features.
        """
        try:
            home = self._build_team(raw.home, is_home=True, neutral=raw.is_neutral_venue)
            away = self._build_team(raw.away, is_home=False, neutral=raw.is_neutral_venue)

            return MatchFeatures(
                home=home,
                away=away,
                competition=request.competition,
                match_date=request.match_date,
                is_high_stakes=raw.is_high_stakes,
                is_neutral_venue=raw.is_neutral_venue,
                h2h_home_win_rate=raw.h2h_home_win_rate,
                h2h_avg_goals=raw.h2h_avg_goals,
            )
        except Exception as exc:
            raise FeatureEngineeringError(f"Feature building failed: {exc}") from exc

    @staticmethod
    def _build_team(
        raw: TeamRawData, *, is_home: bool, neutral: bool
    ) -> TeamFeatures:
        return TeamFeatures(
            team_name=raw.team_name,
            is_home=is_home,
            xg_for_avg=max(0.05, raw.xg_for_avg),
            xg_against_avg=max(0.05, raw.xg_against_avg),
            goals_for_avg=max(0.0, raw.goals_for_avg),
            goals_against_avg=max(0.0, raw.goals_against_avg),
            elo_rating=max(500.0, min(2500.0, raw.elo_rating)),
            points_per_game=max(0.0, min(3.0, raw.points_per_game)),
            win_rate_last5=max(0.0, min(1.0, raw.win_rate_last5)),
            rest_days=max(0, min(365, raw.rest_days)),
            is_neutral_venue=neutral,
            sample_size=max(0, raw.sample_size),
            data_quality=(
                DataQuality.HIGH if raw.sample_size >= 10 and raw.xg_for_avg > 0
                else DataQuality.MEDIUM if raw.sample_size >= 5
                else DataQuality.LOW
            ),
        )


# ─────────────────────────────────────────────────────────────────────────────
# LLM Context Layer (facade — el LLM solo entra aquí)
# ─────────────────────────────────────────────────────────────────────────────

CONTEXT_PROMPT = """\
Analyze this match and provide qualitative context only.

Match: {home_team} vs {away_team} | {competition} | {match_date}

Mathematical analysis (DO NOT recalculate — provided for context only):
- Model probabilities: Home={p_home:.1%}, Draw={p_draw:.1%}, Away={p_away:.1%}
- Best value detected: {value_market} @ {value_edge:.1%} edge (if any)

Injury / squad news:
{injuries}

Recent news:
{news}

Provide ONLY:
1. injury_summary (max 3 sentences): Impact of absences on this specific match.
2. narrative_factors (max 3 items): Qualitative factors not in stats.
3. anomaly_flags (max 3 items): Inconsistencies between narrative and math signal. Empty if none.
4. confidence_adjustment [-0.20, +0.20]: Adjust only for strong qualitative evidence. 0.0 if neutral.
5. news_summary (max 2 sentences): Relevant recent news.

Rules:
- Do NOT recalculate probabilities.
- Do NOT suggest stake size.
- Do NOT override the math recommendation.
- Cite specific facts, not opinions.
"""


class LLMContextLayer:
    """
    Única capa del sistema que usa LLM.
    El LLM genera SOLO QualitativeContext.
    """

    def __init__(self, llm: Any, temperature: float = 0.1) -> None:
        self._llm = llm
        self._temperature = temperature
        self._structured = self._try_bind_structured()

    def _try_bind_structured(self) -> Any | None:
        try:
            return self._llm.with_structured_output(QualitativeContext)
        except Exception as exc:
            logger.warning("Structured output unavailable: %s. Using free-text fallback.", exc)
            return None

    def analyze(
        self,
        request: MatchRequest,
        raw: RawMatchData,
        probs: ProbabilityResult,
        value_market: Market | None,
        value_edge: float,
    ) -> QualitativeContext:
        prompt = CONTEXT_PROMPT.format(
            home_team=request.home_team,
            away_team=request.away_team,
            competition=request.competition,
            match_date=request.match_date,
            p_home=probs.home_win,
            p_draw=probs.draw,
            p_away=probs.away_win,
            value_market=value_market.value if value_market else "None",
            value_edge=value_edge,
            injuries=raw.injuries_text or "No data",
            news=raw.news_text or "No data",
        )

        if self._structured:
            try:
                result: QualitativeContext = self._structured.invoke(prompt)
                # Clamp el confidence_adjustment por seguridad
                adj = max(-0.20, min(0.20, result.confidence_adjustment))
                if adj != result.confidence_adjustment:
                    logger.warning(
                        "LLM confidence_adjustment clamped: %.3f → %.3f",
                        result.confidence_adjustment, adj,
                    )
                return result.model_copy(update={"confidence_adjustment": adj})
            except Exception as exc:
                logger.warning("Structured LLM failed: %s. Trying free-text.", exc)

        # Free-text fallback
        try:
            resp = self._llm.invoke(prompt)
            content = getattr(resp, "content", str(resp))
            return self._parse_freetext(content)
        except Exception as exc:
            logger.error("LLM context layer failed: %s. Returning neutral context.", exc)
            return QualitativeContext()

    @staticmethod
    def _parse_freetext(text: str) -> QualitativeContext:
        import json
        try:
            start, end = text.find("{"), text.rfind("}") + 1
            if start >= 0 < end:
                return QualitativeContext(**json.loads(text[start:end]))
        except Exception:
            pass
        return QualitativeContext(
            injury_summary=text[:300] if text else "",
        )


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline config
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class PipelineConfig:
    """Toda la configuración del sistema en un lugar."""
    # Data
    api_football_key: str = ""
    odds_api_key: str = ""
    competition_key: str = "la_liga"
    use_stub_data: bool = True

    # Probability model
    poisson_weight: float = 0.70
    elo_weight: float = 0.30

    # Risk
    bankroll: float = 1000.0
    kelly_fraction: float = 0.25
    max_stake_pct: float = 0.04
    min_stake_pct: float = 0.005
    min_edge: float = 0.02
    min_confidence: float = 0.60

    # LLM
    llm_temperature: float = 0.10
    enable_llm: bool = True

    def __post_init__(self) -> None:
        if self.use_stub_data and self.odds_api_key:
            self.use_stub_data = False


# ─────────────────────────────────────────────────────────────────────────────
# Main Pipeline
# ─────────────────────────────────────────────────────────────────────────────

class BettingAnalysisPipeline:
    """
    Pipeline principal de análisis de apuestas.

    Interfaz pública:
        pipeline = BettingAnalysisPipeline(config, llm=llm)
        result = pipeline.run(MatchRequest(...))
        print(result.to_report())

    El pipeline es stateless entre llamadas a run().
    El único estado compartido es el DailyExposureTracker del RiskEngine.
    """

    def __init__(
        self,
        config: PipelineConfig,
        llm: Any | None = None,
    ) -> None:
        self._cfg = config

        # Componentes matemáticos (sin LLM)
        self._collector = DataCollector(
            api_football_key=config.api_football_key,
            use_stub=config.use_stub_data,
        )
        self._feature_engine = FeatureEngine()
        self._prob_engine = ProbabilityEngine(
            ProbabilityEngineConfig(
                poisson_weight=config.poisson_weight,
                elo_weight=config.elo_weight,
            )
        )
        self._odds_client = (
            OddsAPIClient(OddsAPIConfig(api_key=config.odds_api_key))
            if config.odds_api_key
            else None
        )
        self._odds_parser = OddsParser()
        self._edge_calc = EdgeCalculator(
            EdgeConfig(
                min_edge=config.min_edge,
                min_confidence=config.min_confidence,
            )
        )
        self._risk_engine = RiskEngine(
            BankrollConfig(
                total_bankroll=config.bankroll,
                kelly_fraction=config.kelly_fraction,
                max_stake_pct=config.max_stake_pct,
                min_stake_pct=config.min_stake_pct,
                min_edge=config.min_edge,
                min_confidence=config.min_confidence,
            )
        )

        # LLM layer (opcional)
        self._llm_layer: LLMContextLayer | None = None
        if llm is not None and config.enable_llm:
            self._llm_layer = LLMContextLayer(llm, temperature=config.llm_temperature)

    def run(self, request: MatchRequest) -> AnalysisResult:
        """
        Ejecuta el pipeline completo.

        Nunca lanza excepción no controlada.
        Si un paso falla, degrada gracefully y retorna AnalysisResult con action=SKIP.
        """
        t_start = time.perf_counter()

        logger.info(
            "══ Pipeline start: %s vs %s [%s %s] ══",
            request.home_team, request.away_team,
            request.competition, request.match_date,
        )

        # Paso 1: Data collection
        raw = self._step_collect(request)
        if raw is None:
            return self._skip_result(
                request, "Data collection failed", t_start
            )

        # Paso 2: Feature engineering
        features = self._step_features(raw, request)
        if features is None:
            return self._skip_result(request, "Feature engineering failed", t_start)

        # Paso 3: Probabilities
        probs = self._step_probabilities(features)
        if probs is None or isinstance(probs, str):
            reason = "Insufficient historical data (sample size 0)" if probs == "insufficient_data" else "Probability calculation failed"
            return self._skip_result(request, reason, t_start)

        # Paso 4: Odds + Edge analysis
        edge_results = self._step_odds_and_edge(request, probs)

        # Paso 5: Value detection
        top_value = (
            self._edge_calc.top_value(edge_results, probs.confidence)
            if edge_results
            else None
        )

        # Paso 5.5: EV Layer (Crítico)
        ev_engine_skip_reason = None
        if top_value and top_value.has_value:
            from sports_betting.ev.ev_engine import EVEngine
            ev_eng = EVEngine()
            ev_res = ev_eng.calculate_ev(
                probability=top_value.model_probability,
                decimal_odds=top_value.best_odds,
                confidence=probs.confidence
            )
            if not ev_res.is_positive_ev:
                top_value = None # Discard top value
                ev_engine_skip_reason = f"EV <= 0 ({ev_res.ev_per_bet:.2%})"

        # Paso 6: Risk / stake sizing
        stake: StakeResult | None = None
        if top_value and top_value.has_value:
            stake = self._risk_engine.evaluate(
                model_probability=top_value.model_probability,
                decimal_odds=top_value.best_odds,
                edge=top_value.edge,
                model_confidence=probs.confidence,
            )

        # Paso 7: LLM context
        llm_context = self._step_llm(
            request, raw, probs,
            top_value.market if top_value else None,
            top_value.edge if top_value else 0.0,
        )

        # Ajustar confianza con el factor cualitativo del LLM
        adjusted_confidence = probs.confidence
        if llm_context and llm_context.confidence_adjustment != 0.0:
            adjusted_confidence = max(
                0.0,
                min(1.0, probs.confidence + llm_context.confidence_adjustment),
            )
            logger.info(
                "LLM confidence adjustment: %.2f + %.2f = %.2f",
                probs.confidence, llm_context.confidence_adjustment, adjusted_confidence,
            )

        # Paso 8: Build output
        return self._build_result(
            request=request,
            probs=probs,
            top_value=top_value,
            stake=stake,
            llm_context=llm_context,
            adjusted_confidence=adjusted_confidence,
            t_start=t_start,
        )

    # ── Pasos privados ────────────────────────────────────────────────────────

    def _step_collect(self, request: MatchRequest) -> RawMatchData | None:
        try:
            return self._collector.collect(
                home_team=request.home_team,
                away_team=request.away_team,
                competition=request.competition,
                match_date=str(request.match_date),
            )
        except Exception as exc:
            logger.error("Data collection failed: %s", exc)
            return None

    def _step_features(
        self, raw: RawMatchData, request: MatchRequest
    ) -> MatchFeatures | None:
        try:
            return self._feature_engine.build(raw, request)
        except Exception as exc:
            logger.error("Feature engineering failed: %s", exc)
            return None

    def _step_probabilities(self, features: MatchFeatures) -> ProbabilityResult | None | str:
        try:
            return self._prob_engine.calculate(features)
        except Exception as exc:
            if "insufficient_data" in str(exc):
                return "insufficient_data"
            logger.error("Probability calculation failed: %s", exc)
            return None

    def _step_odds_and_edge(
        self, request: MatchRequest, probs: ProbabilityResult
    ) -> list:
        if not self._odds_client:
            logger.info("No Odds API key configured. Skipping odds step.")
            return []
        try:
            raw_events = self._odds_client.get_odds(self._cfg.competition_key)
            snapshot = self._odds_parser.parse(
                raw_events, request.home_team, request.away_team
            )
            return self._edge_calc.analyze(probs, snapshot)
        except (MatchNotFoundError, NoOddsAvailableError) as exc:
            logger.warning("Odds: %s", exc)
            return []
        except Exception as exc:
            logger.warning("Odds step failed: %s", exc)
            return []

    def _step_llm(
        self,
        request: MatchRequest,
        raw: RawMatchData,
        probs: ProbabilityResult,
        value_market: Market | None,
        value_edge: float,
    ) -> QualitativeContext | None:
        if not self._llm_layer:
            return None
        try:
            return self._llm_layer.analyze(request, raw, probs, value_market, value_edge)
        except Exception as exc:
            logger.warning("LLM context failed: %s", exc)
            return None

    def _build_result(
        self,
        *,
        request: MatchRequest,
        probs: ProbabilityResult,
        top_value,
        stake: StakeResult | None,
        llm_context: QualitativeContext | None,
        adjusted_confidence: float,
        t_start: float,
    ) -> AnalysisResult:
        has_value_bet = (
            top_value is not None
            and top_value.has_value
            and stake is not None
            and stake.should_bet
        )
        action = BettingAction.BET if has_value_bet else BettingAction.SKIP

        skip_reason: str | None = None
        if not has_value_bet:
            if top_value is None:
                skip_reason = (
                    "No odds available" if not self._odds_client
                    else "No value detected in any 1X2 market"
                )
            elif not top_value.has_value:
                skip_reason = f"Best edge ({top_value.edge:.1%}) below 2% threshold"
            elif stake and not stake.should_bet:
                skip_reason = stake.skip_reason
            elif ev_engine_skip_reason:
                skip_reason = ev_engine_skip_reason

        selection = None
        if has_value_bet and top_value:
            home, away = request.home_team, request.away_team
            label = {
                Market.HOME_WIN: f"{home} to win",
                Market.DRAW: "Draw",
                Market.AWAY_WIN: f"{away} to win",
            }.get(top_value.market, top_value.market.value)
            selection = f"{label} @ {top_value.best_odds} ({top_value.best_bookmaker})"

        latency_ms = (time.perf_counter() - t_start) * 1000

        return AnalysisResult(
            home_team=request.home_team,
            away_team=request.away_team,
            competition=request.competition,
            match_date=request.match_date,
            action=action,
            market=top_value.market if has_value_bet else None,
            selection_description=selection,
            model_probs=probs,
            edge_result=top_value if has_value_bet else None,
            stake_result=stake if has_value_bet else None,
            qualitative_context=llm_context,
            skip_reason=skip_reason,
            analysis_timestamp=datetime.now(tz=timezone.utc),
            pipeline_version=VERSION,
            total_latency_ms=round(latency_ms, 1),
        )

    def _skip_result(
        self, request: MatchRequest, reason: str, t_start: float
    ) -> AnalysisResult:
        """Retorna un resultado SKIP cuando un paso crítico falla."""
        from .probability_engine import ProbabilityEngineConfig
        # Necesitamos un ProbabilityResult dummy para que el schema sea válido
        dummy_probs = ProbabilityResult(
            home_win=0.3334, draw=0.3333, away_win=0.3333,
            over_25=0.5, under_25=0.5, btts_yes=0.5, btts_no=0.5,
            lambda_home=1.0, lambda_away=1.0,
            model_version="error_fallback",
            poisson_weight=0.7, elo_weight=0.3,
            confidence=0.0, data_quality=DataQuality.LOW,
        )
        latency_ms = (time.perf_counter() - t_start) * 1000
        return AnalysisResult(
            home_team=request.home_team,
            away_team=request.away_team,
            competition=request.competition,
            match_date=request.match_date,
            action=BettingAction.SKIP,
            model_probs=dummy_probs,
            skip_reason=reason,
            analysis_timestamp=datetime.now(tz=timezone.utc),
            pipeline_version=VERSION,
            total_latency_ms=round(latency_ms, 1),
        )
