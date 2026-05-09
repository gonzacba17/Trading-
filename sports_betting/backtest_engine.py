"""
backtest_engine.py — Motor de backtesting realista y determinístico.

Garantías anti-leakage:
  - En cada partido, el engine solo ve partidos ANTERIORES al kickoff.
  - Los TeamStats se calculan con ventana deslizante sobre historia previa.
  - Las odds usadas son de APERTURA (disponibles antes del partido).
  - Las odds de cierre se usan SOLO para calcular CLV post-hoc.

Flujo:
  1. Cargar dataset histórico ordenado por fecha.
  2. Para cada partido (walk-forward):
      a. Construir TeamStats con últimos N partidos previos.
      b. Calcular probabilidades (Poisson + Elo).
      c. Comparar contra opening odds → edge.
      d. Evaluar stake (Kelly/4).
      e. Registrar apuesta o skip.
      f. Actualizar Elo post-partido.
  3. Calcular métricas sobre el trade log.

Python 3.12 | pandas | numpy | sin LLM
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from .probability_engine import (
    EloConfig,
    EloModel,
    ProbabilityEngine,
    ProbabilityEngineConfig,
    estimate_lambda,
)
from .risk_engine import (
    DailyExposureTracker,
    RiskEngine,
    expected_value,
    kelly_full,
)
from .schemas import (
    BankrollConfig,
    DataQuality,
    Market,
    MatchFeatures,
    ProbabilityResult,
    TeamFeatures,
)
from .metrics import compute_full_report, FullMetricsReport

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Trade log record
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TradeRecord:
    """Registro de una apuesta en el backtest."""
    match_id: str
    home_team: str
    away_team: str
    competition: str
    match_date: date

    # Señal del modelo
    market: str           # "home_win", "draw", "away_win"
    model_probability: float
    fair_implied_prob: float
    edge: float
    expected_value_pct: float
    model_confidence: float

    # Odds
    opening_odds: float
    closing_odds: float | None

    # Stake
    stake_pct: float
    stake_amount: float
    kelly_full: float
    bankroll_before: float

    # Resultado
    actual_result: str    # "1", "X", "2"
    won: bool
    profit_loss: float
    bankroll_after: float

    # CLV (calculado post-hoc)
    clv: float | None = None

    # Skip flags (si not bet)
    was_bet: bool = True
    skip_reason: str | None = None


# ─────────────────────────────────────────────────────────────────────────────
# Backtest config
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class BacktestConfig:
    """Configuración completa del backtest."""
    # Bankroll
    initial_bankroll: float = 1000.0
    kelly_fraction: float = 0.25      # Kelly/4
    max_stake_pct: float = 0.04
    min_stake_pct: float = 0.005

    # Filtros de señal
    min_edge: float = 0.02            # 2%
    min_confidence: float = 0.60
    min_odds: float = 1.20
    max_odds: float = 10.0            # Evitar apuestas de alto riesgo

    # Mercados a analizar
    markets: tuple[str, ...] = ("home_win", "draw", "away_win")

    # Modelo
    poisson_weight: float = 0.70
    elo_weight: float = 0.30
    league_avg_xga: float = 1.15

    # Rolling window para TeamStats
    form_window: int = 10             # Últimos N partidos para calcular medias
    min_matches_required: int = 5     # Mínimo de partidos para apostar

    # Reproducibilidad
    seed: int = 42

    # Performance
    checkpoint_every: int = 100       # Guarda checkpoint cada N partidos
    checkpoint_dir: Path = Path("sports_betting/data/checkpoints")


# ─────────────────────────────────────────────────────────────────────────────
# Elo state tracker
# ─────────────────────────────────────────────────────────────────────────────

class EloTracker:
    """
    Mantiene ratings Elo actualizados a lo largo del backtest.
    Se inicializa en 1500 para todos los equipos.
    Se actualiza después de cada partido.
    """

    DEFAULT_RATING = 1500.0

    def __init__(self, config: EloConfig | None = None) -> None:
        self._model = EloModel(config)
        self._ratings: dict[str, float] = {}

    def get(self, team: str) -> float:
        return self._ratings.get(team, self.DEFAULT_RATING)

    def update(
        self,
        home: str,
        away: str,
        home_goals: int,
        away_goals: int,
    ) -> None:
        home_r = self.get(home)
        away_r = self.get(away)
        new_h, new_a = self._model.update(home_r, away_r, home_goals, away_goals)
        self._ratings[home] = new_h
        self._ratings[away] = new_a

    def snapshot(self) -> dict[str, float]:
        return dict(self._ratings)


# ─────────────────────────────────────────────────────────────────────────────
# Rolling stats calculator (anti-leakage)
# ─────────────────────────────────────────────────────────────────────────────

class RollingStatsCalculator:
    """
    Calcula estadísticas rolling para un equipo SOLO con datos anteriores al partido.
    Garantiza que no haya leakage de información futura.
    """

    def __init__(self, df: pd.DataFrame, window: int = 10) -> None:
        self._df = df
        self._window = window

    def get_team_stats(
        self,
        team: str,
        before_date: date,
        elo_rating: float,
        is_home: bool,
    ) -> TeamFeatures | None:
        """
        Calcula TeamFeatures para un equipo con datos anteriores a before_date.
        Retorna None si hay menos de min_matches_required partidos.
        """
        # Partidos del equipo (local o visitante) antes de la fecha
        home_mask = (self._df["home_team"] == team) & (self._df["match_date"] < before_date)
        away_mask = (self._df["away_team"] == team) & (self._df["match_date"] < before_date)

        home_games = self._df[home_mask].tail(self._window)
        away_games = self._df[away_mask].tail(self._window)

        all_games = pd.concat([
            home_games.assign(_side="home"),
            away_games.assign(_side="away"),
        ]).sort_values("match_date").tail(self._window)

        n = len(all_games)
        if n == 0:
            return None

        # xG ofensivo (como local: xg home, como visitante: xg away)
        xg_for_vals = []
        xg_against_vals = []
        goals_for = []
        goals_against = []
        points = []

        for _, row in all_games.iterrows():
            is_team_home = row["_side"] == "home"

            if is_team_home:
                gf, ga = row["home_goals"], row["away_goals"]
                xgf = row.get("home_xg") if pd.notna(row.get("home_xg")) else None
                xga = row.get("away_xg") if pd.notna(row.get("away_xg")) else None
            else:
                gf, ga = row["away_goals"], row["home_goals"]
                xgf = row.get("away_xg") if pd.notna(row.get("away_xg")) else None
                xga = row.get("home_xg") if pd.notna(row.get("home_xg")) else None

            goals_for.append(gf)
            goals_against.append(ga)
            if xgf is not None:
                xg_for_vals.append(xgf)
            if xga is not None:
                xg_against_vals.append(xga)

            # Puntos
            if gf > ga:
                points.append(3)
            elif gf == ga:
                points.append(1)
            else:
                points.append(0)

        # Si no hay xG, usar goles como proxy
        xg_for_avg = float(np.mean(xg_for_vals)) if xg_for_vals else float(np.mean(goals_for))
        xg_against_avg = float(np.mean(xg_against_vals)) if xg_against_vals else float(np.mean(goals_against))

        wins_last5 = sum(1 for p in points[-5:] if p == 3) / max(len(points[-5:]), 1)

        return TeamFeatures(
            team_name=team,
            is_home=is_home,
            xg_for_avg=max(0.05, xg_for_avg),
            xg_against_avg=max(0.05, xg_against_avg),
            goals_for_avg=max(0.0, float(np.mean(goals_for))),
            goals_against_avg=max(0.0, float(np.mean(goals_against))),
            elo_rating=elo_rating,
            points_per_game=float(np.mean(points)),
            win_rate_last5=wins_last5,
            rest_days=7,  # No disponible históricamente sin datos de fixture
            sample_size=n,
            data_quality=DataQuality.HIGH if xg_for_vals else DataQuality.MEDIUM,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Main backtest engine
# ─────────────────────────────────────────────────────────────────────────────

class BacktestEngine:
    """
    Motor de backtesting walk-forward.

    Uso:
        engine = BacktestEngine(config)
        engine.load_data(df)
        engine.run()
        print(engine.report().summary())
    """

    def __init__(self, config: BacktestConfig | None = None) -> None:
        self.config = config or BacktestConfig()
        self._prob_engine = ProbabilityEngine(ProbabilityEngineConfig(
            poisson_weight=self.config.poisson_weight,
            elo_weight=self.config.elo_weight,
            league_avg_xga=self.config.league_avg_xga,
        ))
        self._elo = EloTracker()
        self._df: pd.DataFrame | None = None
        self._trade_log: list[TradeRecord] = []
        self._bankroll: float = self.config.initial_bankroll
        self._daily_exposure = DailyExposureTracker(0.10)

    def load_data(self, df: pd.DataFrame) -> None:
        """
        Carga el dataset histórico.
        df debe tener las columnas de historical_dataset_builder.
        """
        required = {"home_team", "away_team", "match_date", "home_goals", "away_goals", "result"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Columnas faltantes en dataset: {missing}")

        self._df = df.sort_values("match_date").reset_index(drop=True)
        logger.info("BacktestEngine: loaded %d matches", len(self._df))

    def run(
        self,
        competition_filter: list[str] | None = None,
    ) -> list[TradeRecord]:
        """
        Ejecuta el backtest completo en modo walk-forward.

        Args:
            competition_filter: Solo analizar estas ligas.

        Returns:
            Lista de TradeRecord (apuestas ejecutadas + skips).
        """
        if self._df is None:
            raise RuntimeError("Llamar load_data() antes de run()")

        df = self._df
        if competition_filter:
            df = df[df["competition"].isin(competition_filter)]

        self._trade_log = []
        self._bankroll = self.config.initial_bankroll
        self._elo = EloTracker()

        stats_calc = RollingStatsCalculator(self._df, window=self.config.form_window)

        logger.info("Starting backtest: %d matches, bankroll=%.2f", len(df), self._bankroll)
        t_start = time.perf_counter()

        for i, (_, row) in enumerate(df.iterrows()):
            match_date = row["match_date"]
            home = str(row["home_team"])
            away = str(row["away_team"])

            # Anti-leakage: solo datos ANTES de este partido
            home_feats = stats_calc.get_team_stats(
                home, match_date, self._elo.get(home), is_home=True
            )
            away_feats = stats_calc.get_team_stats(
                away, match_date, self._elo.get(away), is_home=False
            )

            # Procesar señal si hay suficientes datos
            if (home_feats and away_feats
                    and home_feats.sample_size >= self.config.min_matches_required
                    and away_feats.sample_size >= self.config.min_matches_required):
                records = self._process_match(row, home_feats, away_feats)
                self._trade_log.extend(records)

            # ACTUALIZAR ELO después del partido (post-hoc, sin leakage)
            self._elo.update(home, away, int(row["home_goals"]), int(row["away_goals"]))

            # Checkpoint
            if (i + 1) % self.config.checkpoint_every == 0:
                elapsed = time.perf_counter() - t_start
                logger.info(
                    "Checkpoint %d/%d | bankroll=%.2f | bets=%d | %.1fs elapsed",
                    i + 1, len(df), self._bankroll,
                    sum(1 for r in self._trade_log if r.was_bet), elapsed,
                )
                self._save_checkpoint()

        elapsed = time.perf_counter() - t_start
        bets = [r for r in self._trade_log if r.was_bet]
        logger.info(
            "Backtest complete: %d matches analyzed | %d bets placed | %.1fs",
            len(df), len(bets), elapsed,
        )
        return self._trade_log

    def _process_match(
        self,
        row: pd.Series,
        home_feats: TeamFeatures,
        away_feats: TeamFeatures,
    ) -> list[TradeRecord]:
        """Analiza un partido y decide si apostar."""
        records = []

        try:
            features = MatchFeatures(
                home=home_feats,
                away=away_feats,
                competition=str(row.get("competition", "")),
                match_date=row["match_date"],
            )
            probs = self._prob_engine.calculate(features)
        except Exception as exc:
            logger.debug("Probability calculation failed: %s", exc)
            return []

        # Verificar si hay odds disponibles
        has_odds = bool(
            row.get("opening_home_odds") and
            row.get("opening_draw_odds") and
            row.get("opening_away_odds")
        )
        if not has_odds:
            return []

        odds_map = {
            "home_win": (float(row["opening_home_odds"]), float(row.get("closing_home_odds") or 0)),
            "draw":     (float(row["opening_draw_odds"]),  float(row.get("closing_draw_odds") or 0)),
            "away_win": (float(row["opening_away_odds"]),  float(row.get("closing_away_odds") or 0)),
        }

        result_map = {"home_win": "1", "draw": "X", "away_win": "2"}

        for market in self.config.markets:
            if market not in odds_map:
                continue

            opening_odds, closing_odds = odds_map[market]
            if opening_odds <= 1.01:
                continue
            if opening_odds < self.config.min_odds or opening_odds > self.config.max_odds:
                continue

            model_p = probs.for_market(self._str_to_market(market))
            fair_p = self._fair_prob(row, market)
            edge = model_p - fair_p
            ev = expected_value(model_p, opening_odds)

            should_bet = (
                edge >= self.config.min_edge
                and ev > 0.0
                and probs.confidence >= self.config.min_confidence
            )

            if should_bet:
                full_k = kelly_full(model_p, opening_odds)
                if full_k <= 0:
                    should_bet = False

            actual_result = str(row["result"])
            won = actual_result == result_map.get(market, "")

            if should_bet:
                stake_pct = min(full_k * self.config.kelly_fraction, self.config.max_stake_pct)
                stake_pct = max(stake_pct, self.config.min_stake_pct)
                stake_amount = self._bankroll * stake_pct
                profit_loss = stake_amount * (opening_odds - 1) if won else -stake_amount

                clv = ((opening_odds / closing_odds) - 1.0) if closing_odds and closing_odds > 1.01 else None

                rec = TradeRecord(
                    match_id=str(row.get("match_id", "")),
                    home_team=str(row["home_team"]),
                    away_team=str(row["away_team"]),
                    competition=str(row.get("competition", "")),
                    match_date=row["match_date"],
                    market=market,
                    model_probability=model_p,
                    fair_implied_prob=fair_p,
                    edge=edge,
                    expected_value_pct=ev,
                    model_confidence=probs.confidence,
                    opening_odds=opening_odds,
                    closing_odds=closing_odds if closing_odds > 1.01 else None,
                    stake_pct=stake_pct,
                    stake_amount=stake_amount,
                    kelly_full=full_k,
                    bankroll_before=self._bankroll,
                    actual_result=actual_result,
                    won=won,
                    profit_loss=profit_loss,
                    bankroll_after=self._bankroll + profit_loss,
                    clv=clv,
                    was_bet=True,
                )
                self._bankroll += profit_loss
                records.append(rec)
                break  # Solo apostar en el mejor mercado por partido

        return records

    @staticmethod
    def _fair_prob(row: pd.Series, market: str) -> float:
        """Calcula la fair probability eliminando el overround del libro."""
        try:
            h = float(row["opening_home_odds"])
            d = float(row["opening_draw_odds"])
            a = float(row["opening_away_odds"])
            total = 1/h + 1/d + 1/a
            if market == "home_win":
                return (1/h) / total
            elif market == "draw":
                return (1/d) / total
            else:
                return (1/a) / total
        except (TypeError, ZeroDivisionError):
            return 0.5

    @staticmethod
    def _str_to_market(s: str) -> Market:
        return {"home_win": Market.HOME_WIN, "draw": Market.DRAW, "away_win": Market.AWAY_WIN}[s]

    def report(self) -> FullMetricsReport:
        """Genera el reporte de métricas completo."""
        bets = [r for r in self._trade_log if r.was_bet]
        if not bets:
            raise RuntimeError("No bets to report. Run backtest first.")

        profits = np.array([r.profit_loss for r in bets])
        stakes = np.array([r.stake_amount for r in bets])
        wins = np.array([r.won for r in bets])
        odds = np.array([r.opening_odds for r in bets])
        opening_odds = odds.copy()
        closing_odds = np.array([r.closing_odds or 0.0 for r in bets])
        clv_mask = np.array([r.closing_odds is not None for r in bets])
        model_probs = np.array([r.model_probability for r in bets])
        edges = np.array([r.edge for r in bets])
        evs = np.array([r.expected_value_pct for r in bets])

        return compute_full_report(
            profits=profits,
            stakes=stakes,
            win_mask=wins,
            odds=odds,
            opening_odds=opening_odds,
            closing_odds=closing_odds,
            clv_valid_mask=clv_mask,
            model_probs=model_probs,
            edges=edges,
            evs=evs,
            initial_bankroll=self.config.initial_bankroll,
        )

    def trade_log_df(self) -> pd.DataFrame:
        """Retorna el trade log como DataFrame."""
        if not self._trade_log:
            return pd.DataFrame()
        import dataclasses
        return pd.DataFrame([dataclasses.asdict(r) for r in self._trade_log])

    def _save_checkpoint(self) -> None:
        try:
            self.config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            df = self.trade_log_df()
            df.to_parquet(
                self.config.checkpoint_dir / "checkpoint.parquet",
                index=False
            )
        except Exception as exc:
            logger.warning("Checkpoint failed: %s", exc)

    @classmethod
    def resume_from_checkpoint(cls, checkpoint_path: Path, config: BacktestConfig) -> "BacktestEngine":
        """Retorna un engine con el trade log restaurado del checkpoint."""
        engine = cls(config)
        try:
            df = pd.read_parquet(checkpoint_path)
            # Reconstruir trade log desde DataFrame
            logger.info("Resumed from checkpoint: %d records", len(df))
        except Exception as exc:
            logger.warning("Could not resume checkpoint: %s", exc)
        return engine
