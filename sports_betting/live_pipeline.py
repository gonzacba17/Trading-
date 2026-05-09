"""
live_pipeline.py — Pipeline live end-to-end con tracing por paso.

Extiende pipeline.py usando LiveDataCollector en lugar del stub.
Agrega tracing estructurado y timing por paso.

Python 3.12 | sin LLM en cálculos | sin LangGraph
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any

from .data_collector import DataCollectorConfig, LiveDataCollector
from .pipeline import (
    BettingAnalysisPipeline,
    FeatureEngine,
    PipelineConfig,
)
from .schemas import AnalysisResult, BettingAction, MatchRequest
from .paper_trading import PaperTradingEngine, Pick, ResultSettlementEngine

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Step trace
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class StepTrace:
    name: str
    status: str        # "ok", "skipped", "failed", "degraded"
    latency_ms: float
    detail: str = ""


@dataclass
class ExecutionTrace:
    """Resumen de ejecución del pipeline live."""
    match: str
    steps: list[StepTrace] = field(default_factory=list)
    total_ms: float = 0.0
    data_source: str = "unknown"
    has_odds: bool = False
    has_llm: bool = False

    def log(self) -> None:
        logger.info("── Execution Trace: %s (%.0fms) ──", self.match, self.total_ms)
        for s in self.steps:
            icon = {"ok": "✓", "degraded": "~", "failed": "✗", "skipped": "-"}.get(s.status, "?")
            logger.info("  %s %-22s %6.0fms  %s", icon, s.name, s.latency_ms, s.detail)


# ─────────────────────────────────────────────────────────────────────────────
# Live Pipeline Config
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class LivePipelineConfig:
    api_football_key: str = ""
    odds_api_key: str = ""
    competition: str = "la_liga"
    bankroll: float = 1000.0
    kelly_fraction: float = 0.25
    max_stake_pct: float = 0.04
    min_edge: float = 0.02
    min_confidence: float = 0.60
    enable_llm: bool = True
    llm_provider: str = "openrouter"
    llm_model: str = "anthropic/claude-3-5-haiku"
    llm_temperature: float = 0.10
    paper_trading_db: str = "sports_betting/data/paper_trading.db"

    def to_pipeline_config(self) -> PipelineConfig:
        return PipelineConfig(
            api_football_key=self.api_football_key,
            odds_api_key=self.odds_api_key,
            competition_key=self.competition,
            bankroll=self.bankroll,
            kelly_fraction=self.kelly_fraction,
            max_stake_pct=self.max_stake_pct,
            min_edge=self.min_edge,
            min_confidence=self.min_confidence,
            enable_llm=self.enable_llm,
            llm_temperature=self.llm_temperature,
            use_stub_data=False,  # LIVE: siempre usar datos reales
        )

    def to_collector_config(self) -> DataCollectorConfig:
        return DataCollectorConfig(
            api_football_key=self.api_football_key,
            odds_api_key=self.odds_api_key,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Live Betting Pipeline
# ─────────────────────────────────────────────────────────────────────────────

class LiveBettingPipeline:
    """
    Pipeline live completo con datos reales.

    Diferencias vs BettingAnalysisPipeline:
      - Usa LiveDataCollector en lugar de DataCollector stub.
      - Cada paso tiene timing y trace estructurado.
      - Puede registrar picks en paper trading automáticamente.
      - Fallback explícito en cada paso.

    Uso:
        pipeline = LiveBettingPipeline(config, llm=llm)
        result, trace = pipeline.analyze_match("Real Madrid", "Barcelona", date.today())
        print(result.to_report())
    """

    def __init__(
        self,
        config: LivePipelineConfig,
        llm: Any | None = None,
    ) -> None:
        self._cfg = config
        self._collector = LiveDataCollector(config.to_collector_config())
        self._inner = BettingAnalysisPipeline(
            config=config.to_pipeline_config(),
            llm=llm,
        )
        # Reemplazar el DataCollector del inner pipeline con el Live collector
        self._inner._collector = self._LiveCollectorAdapter(self._collector)

        from pathlib import Path
        self._paper = PaperTradingEngine(
            Path(config.paper_trading_db),
            initial_bankroll=config.bankroll,
        )
        self._settler = ResultSettlementEngine(
            self._paper, api_football_key=config.api_football_key
        )

    class _LiveCollectorAdapter:
        """Adapta LiveDataCollector a la interfaz de DataCollector del inner pipeline."""

        def __init__(self, live: LiveDataCollector) -> None:
            self._live = live

        def collect(self, home_team, away_team, competition, match_date) -> Any:
            return self._live.collect(home_team, away_team, competition, match_date)

    def analyze_match(
        self,
        home_team: str,
        away_team: str,
        match_date: date,
        paper_trade: bool = False,
    ) -> tuple[AnalysisResult, ExecutionTrace]:
        """
        Ejecuta el pipeline live completo.

        Args:
            home_team: Equipo local.
            away_team: Equipo visitante.
            match_date: Fecha del partido.
            paper_trade: Si True, registra el pick en paper trading.

        Returns:
            (AnalysisResult, ExecutionTrace)
        """
        t_total = time.perf_counter()
        trace = ExecutionTrace(match=f"{home_team} vs {away_team}")
        steps: list[StepTrace] = []

        request = MatchRequest(
            home_team=home_team,
            away_team=away_team,
            competition=self._cfg.competition,
            match_date=match_date,
            bankroll=self._cfg.bankroll,
        )

        # Paso 1: Data collection (con timing)
        t = time.perf_counter()
        raw_data = self._timed_step(
            steps, "data_collection",
            lambda: self._collector.collect(home_team, away_team, self._cfg.competition, match_date),
            fallback=None,
        )
        trace.data_source = raw_data.data_source if raw_data else "failed"
        trace.has_odds = bool(self._cfg.odds_api_key)

        # Paso 2-8: Delegar al inner pipeline (ya tiene fallbacks internos)
        t2 = time.perf_counter()
        result = self._inner.run(request)
        steps.append(StepTrace(
            name="inner_pipeline",
            status="ok" if result.action != BettingAction.SKIP else "ok",
            latency_ms=(time.perf_counter() - t2) * 1000,
            detail=result.action.value,
        ))

        # Paso 9: Paper trading registration (guarda TODOS los picks si paper_trade es True)
        if paper_trade:
            self._timed_step(
                steps, "paper_trade_register",
                lambda: self._register_paper_trade(result),
                fallback=None,
            )

        trace.steps = steps
        trace.total_ms = (time.perf_counter() - t_total) * 1000
        trace.has_llm = result.qualitative_context is not None
        trace.log()

        return result, trace

    def settle_pending(self) -> list[dict]:
        """Liquida picks pendientes con resultados reales."""
        return self._settler.settle_finished_matches()

    def manual_settle(self, pick_id: int, result: str, closing_odds: float | None = None) -> dict:
        return self._settler.manual_settle(pick_id, result, closing_odds)

    def performance(self):
        return self._paper.performance_summary()

    def _register_paper_trade(self, result: AnalysisResult) -> int | None:
        # Bankroll actual desde performance summary
        summary = self._paper.performance_summary()
        current_bankroll = summary.current_bankroll

        market_key = result.market.value if result.market else "home_win"
        market_map = {"1": "home_win", "X": "draw", "2": "away_win"}
        market_key = market_map.get(market_key, market_key)

        is_bet = result.action.value == "Bet"
        status = "pending" if is_bet else "skipped"
        
        edge = result.edge_result.edge if result.edge_result else 0.0
        expected_value = result.edge_result.expected_value if result.edge_result else 0.0
        odds = result.edge_result.best_odds if result.edge_result else 1.0
        fair_prob = result.edge_result.fair_implied_prob if result.edge_result else 0.33
        prob = result.edge_result.model_probability if result.edge_result else result.model_probs.home_win
        stake_pct = result.stake_result.stake_pct if result.stake_result else 0.0
        stake_amt = result.stake_result.stake_amount if result.stake_result else 0.0

        pick = Pick(
            id=None,
            home_team=result.home_team,
            away_team=result.away_team,
            competition=result.competition,
            match_date=str(result.match_date),
            market=market_key,
            selection=result.selection_description or "Skipped",
            opening_odds=odds,
            model_probability=prob,
            fair_implied_prob=fair_prob,
            edge=edge,
            expected_value=expected_value,
            model_confidence=result.model_probs.confidence,
            stake_pct=stake_pct,
            stake_amount=stake_amt,
            bankroll_before=current_bankroll,
            status=status,
        )
        pick_id = self._paper.register_pick(pick)
        if status == "pending":
            logger.info("Paper trade registered: pick #%d", pick_id)
        return pick_id

    @staticmethod
    def _timed_step(
        steps: list[StepTrace],
        name: str,
        fn,
        fallback=None,
    ):
        t = time.perf_counter()
        try:
            result = fn()
            latency = (time.perf_counter() - t) * 1000
            status = "ok" if result is not None else "degraded"
            steps.append(StepTrace(name=name, status=status, latency_ms=latency))
            return result if result is not None else fallback
        except Exception as exc:
            latency = (time.perf_counter() - t) * 1000
            steps.append(StepTrace(name=name, status="failed", latency_ms=latency, detail=str(exc)[:60]))
            logger.warning("Step '%s' failed: %s", name, exc)
            return fallback
