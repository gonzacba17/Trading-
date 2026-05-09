"""
tests/test_engines.py — Test suite del sistema.

Estrategia de testing:
  1. Unit tests por engine (sin dependencias externas).
  2. Property-based invariants (probabilidades siempre suman 1.0).
  3. Contract tests de schemas (Pydantic validation).
  4. Integration tests del pipeline completo (con stubs).

Run: pytest sports_betting/tests/ -v

Python 3.12 | pytest
"""

from __future__ import annotations

import math
from datetime import date

import pytest

# Ajustar imports según tu estructura de proyecto
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent.parent))

from sports_betting.probability_engine import (
    ProbabilityEngine,
    ProbabilityEngineConfig,
    EloModel,
    EloConfig,
    _poisson_pmf,
    _compute_score_matrix,
    _extract_1x2,
    estimate_lambda,
)
from sports_betting.odds_engine import (
    EdgeCalculator,
    EdgeConfig,
    OddsParser,
)
from sports_betting.risk_engine import (
    RiskEngine,
    kelly_full,
    kelly_fractional,
    expected_value,
    closing_line_value,
    risk_tier_from_pct,
    InvalidKellyInputError,
)
from sports_betting.schemas import (
    BankrollConfig,
    BookmakerLine,
    BettingAction,
    DataQuality,
    Market,
    MarketSnapshot,
    MatchFeatures,
    MatchRequest,
    ProbabilityResult,
    RiskTier,
    StakeResult,
    TeamFeatures,
)
from sports_betting.pipeline import (
    BettingAnalysisPipeline,
    PipelineConfig,
    FeatureEngine,
    RawMatchData,
    TeamRawData,
)

from datetime import datetime, timezone


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

def make_team(
    name: str = "Team A",
    is_home: bool = True,
    xg_for: float = 1.40,
    xg_against: float = 1.10,
    elo: float = 1600.0,
) -> TeamFeatures:
    return TeamFeatures(
        team_name=name,
        is_home=is_home,
        xg_for_avg=xg_for,
        xg_against_avg=xg_against,
        goals_for_avg=xg_for * 0.9,
        goals_against_avg=xg_against * 1.0,
        elo_rating=elo,
        points_per_game=1.8,
        win_rate_last5=0.40,
        rest_days=7,
        sample_size=15,
    )


def make_features(
    home: TeamFeatures | None = None,
    away: TeamFeatures | None = None,
) -> MatchFeatures:
    return MatchFeatures(
        home=home or make_team("Home Team", is_home=True),
        away=away or make_team("Away Team", is_home=False, elo=1500.0),
        competition="la_liga",
        match_date=date(2024, 10, 26),
    )


def make_bookmaker_line(
    home: float = 2.10,
    draw: float = 3.40,
    away: float = 3.60,
    bm: str = "bet365",
) -> BookmakerLine:
    return BookmakerLine(
        bookmaker_key=bm,
        bookmaker_name=bm.title(),
        home_odds=home,
        draw_odds=draw,
        away_odds=away,
        fetched_at=datetime.now(tz=timezone.utc),
    )


def make_market_snapshot(lines: list[BookmakerLine] | None = None) -> MarketSnapshot:
    return MarketSnapshot(
        event_id="test_001",
        home_team="Home Team",
        away_team="Away Team",
        competition="soccer_spain_la_liga",
        commence_time=datetime.now(tz=timezone.utc),
        lines=lines or [make_bookmaker_line()],
        fetched_at=datetime.now(tz=timezone.utc),
    )


def make_probs(
    home: float = 0.45,
    draw: float = 0.28,
    away: float = 0.27,
) -> ProbabilityResult:
    """Crea un ProbabilityResult con valores coherentes."""
    total = home + draw + away
    home, draw, away = home/total, draw/total, away/total
    return ProbabilityResult(
        home_win=round(home, 6),
        draw=round(draw, 6),
        away_win=round(away, 6),
        over_25=0.60,
        under_25=0.40,
        btts_yes=0.55,
        btts_no=0.45,
        lambda_home=1.40,
        lambda_away=1.10,
        model_version="test",
        poisson_weight=0.70,
        elo_weight=0.30,
        confidence=0.75,
        data_quality=DataQuality.HIGH,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Test: Poisson math
# ─────────────────────────────────────────────────────────────────────────────

class TestPoissonMath:
    def test_pmf_at_zero(self):
        """P(X=0 | lambda=1.0) = e^-1 ≈ 0.368"""
        p = _poisson_pmf(0, 1000)  # lam_x1000=1000 → lambda=1.0
        assert abs(p - math.exp(-1.0)) < 1e-9

    def test_pmf_sums_to_one(self):
        """La suma de P(X=k) para k=0..N debe ser ≈ 1.0 para lambda moderada."""
        total = sum(_poisson_pmf(k, 1200) for k in range(20))  # lambda=1.2
        assert abs(total - 1.0) < 0.001

    def test_pmf_lambda_zero(self):
        assert _poisson_pmf(0, 0) == 1.0
        assert _poisson_pmf(1, 0) == 0.0

    def test_score_matrix_shape(self):
        matrix = _compute_score_matrix(1.4, 1.1, truncation=10)
        assert len(matrix) == 11
        assert all(len(row) == 11 for row in matrix)

    def test_score_matrix_sum(self):
        matrix = _compute_score_matrix(1.4, 1.1, truncation=12)
        total = sum(p for row in matrix for p in row)
        assert abs(total - 1.0) < 0.01  # Puede ser un poco menos por truncación

    def test_1x2_sum_to_one(self):
        matrix = _compute_score_matrix(1.4, 1.1, truncation=12)
        home, draw, away = _extract_1x2(matrix)
        assert abs(home + draw + away - 1.0) < 1e-6


# ─────────────────────────────────────────────────────────────────────────────
# Test: ProbabilityEngine
# ─────────────────────────────────────────────────────────────────────────────

class TestProbabilityEngine:
    def setup_method(self):
        self.engine = ProbabilityEngine()

    def test_output_is_valid(self):
        features = make_features()
        result = self.engine.calculate(features)
        # Pydantic lo valida, pero verificamos explícitamente
        assert abs(result.home_win + result.draw + result.away_win - 1.0) < 1e-5
        assert abs(result.over_25 + result.under_25 - 1.0) < 1e-5
        assert abs(result.btts_yes + result.btts_no - 1.0) < 1e-5

    def test_home_advantage_increases_home_prob(self):
        """El equipo local debe tener mayor probabilidad que como visitante en igualdad de stats."""
        features_home = make_features(
            home=make_team("A", is_home=True, xg_for=1.3, xg_against=1.2, elo=1550),
            away=make_team("B", is_home=False, xg_for=1.3, xg_against=1.2, elo=1550),
        )
        result = self.engine.calculate(features_home)
        assert result.home_win > result.away_win, (
            f"Home prob ({result.home_win:.3f}) should be > away prob ({result.away_win:.3f})"
        )

    def test_dominant_team_has_high_home_prob(self):
        """Un equipo muy superior (xG=2.5, Elo=1800) debe tener P>0.60 local."""
        features = make_features(
            home=make_team("Dominant", is_home=True, xg_for=2.5, xg_against=0.7, elo=1800),
            away=make_team("Weak", is_home=False, xg_for=0.8, xg_against=1.9, elo=1300),
        )
        result = self.engine.calculate(features)
        assert result.home_win > 0.60, f"Expected > 60%, got {result.home_win:.1%}"

    def test_confidence_is_zero_for_default_elo(self):
        """Equipo con Elo default (1500) debe tener confianza penalizada."""
        features = make_features(
            home=make_team(elo=1500.0),
            away=make_team(elo=1500.0),
        )
        result = self.engine.calculate(features)
        assert result.confidence < 0.85

    def test_determinism(self):
        """Mismo input → mismo output exacto."""
        features = make_features()
        r1 = self.engine.calculate(features)
        r2 = self.engine.calculate(features)
        assert r1.home_win == r2.home_win
        assert r1.draw == r2.draw


# ─────────────────────────────────────────────────────────────────────────────
# Test: Elo Model
# ─────────────────────────────────────────────────────────────────────────────

class TestEloModel:
    def setup_method(self):
        self.elo = EloModel()

    def test_equal_ratings_50pct(self):
        """Dos equipos iguales → P≈0.50."""
        p = self.elo.win_probability(1500, 1500)
        assert abs(p - 0.5) < 0.001

    def test_1x2_sum_to_one(self):
        h, d, a = self.elo.probabilities_1x2(1600, 1400)
        assert abs(h + d + a - 1.0) < 1e-6

    def test_home_advantage_applied(self):
        h1, _, a1 = self.elo.probabilities_1x2(1500, 1500, neutral_venue=False)
        h2, _, a2 = self.elo.probabilities_1x2(1500, 1500, neutral_venue=True)
        assert h1 > h2, "Home advantage should increase home win probability"

    def test_elo_update_after_upset(self):
        """Si el equipo débil gana, el vencedor sube y el perdedor baja."""
        new_h, new_a = self.elo.update(1400, 1600, home_goals=2, away_goals=1)
        assert new_h > 1400, "Underdog home winner should gain Elo"
        assert new_a < 1600, "Favorite away loser should lose Elo"


# ─────────────────────────────────────────────────────────────────────────────
# Test: BookmakerLine / MarketSnapshot
# ─────────────────────────────────────────────────────────────────────────────

class TestBookmakerLine:
    def test_overround_typical(self):
        line = make_bookmaker_line(2.10, 3.40, 3.60)
        assert 0.03 < line.overround < 0.12

    def test_overround_negative_raises(self):
        with pytest.raises(Exception):
            BookmakerLine(
                bookmaker_key="test", bookmaker_name="Test",
                home_odds=5.0, draw_odds=5.0, away_odds=5.0,  # sum < 1
                fetched_at=datetime.now(tz=timezone.utc),
            )

    def test_overround_excessive_raises(self):
        with pytest.raises(Exception):
            # Overround > 30%
            BookmakerLine(
                bookmaker_key="test", bookmaker_name="Test",
                home_odds=1.5, draw_odds=1.5, away_odds=1.5,
                fetched_at=datetime.now(tz=timezone.utc),
            )

    def test_fair_probabilities_sum_to_one(self):
        line = make_bookmaker_line()
        p_home, p_draw, p_away = line.fair_probabilities()
        assert abs(p_home + p_draw + p_away - 1.0) < 1e-9

    def test_sharp_line_preferred(self):
        """Pinnacle debe ser preferido sobre otros bookmakers."""
        pinnacle = make_bookmaker_line(2.05, 3.50, 3.55, bm="pinnacle")
        other = make_bookmaker_line(2.00, 3.30, 3.40, bm="bet365")
        snapshot = make_market_snapshot([other, pinnacle])
        assert snapshot.sharp_line().bookmaker_key == "pinnacle"


# ─────────────────────────────────────────────────────────────────────────────
# Test: EdgeCalculator
# ─────────────────────────────────────────────────────────────────────────────

class TestEdgeCalculator:
    def setup_method(self):
        self.calc = EdgeCalculator()

    def test_positive_edge_detected(self):
        """Si el modelo da 55% y el mercado implica 45%, hay value."""
        probs = make_probs(home=0.55, draw=0.25, away=0.20)
        # Odds implicando solo ~47% para home (overround incluido)
        snapshot = make_market_snapshot([make_bookmaker_line(home=2.10, draw=3.50, away=4.00)])
        results = self.calc.analyze(probs, snapshot)
        home_result = next(r for r in results if r.market == Market.HOME_WIN)
        assert home_result.edge > 0, f"Expected positive edge, got {home_result.edge:.3f}"

    def test_no_value_below_threshold(self):
        """Edge < 2% no debe ser considerado value."""
        probs = make_probs(home=0.476, draw=0.29, away=0.234)
        # Odds casi perfectas para el modelo
        snapshot = make_market_snapshot([make_bookmaker_line(home=2.10, draw=3.45, away=4.27)])
        results = self.calc.analyze(probs, snapshot)
        top = self.calc.top_value(results, model_confidence=0.75)
        # Con edge marginal, no debería haber value
        if top is not None:
            assert top.edge >= 0.02

    def test_low_confidence_returns_none(self):
        probs = make_probs(home=0.60, draw=0.25, away=0.15)
        snapshot = make_market_snapshot()
        results = self.calc.analyze(probs, snapshot)
        # Confidence muy baja
        top = self.calc.top_value(results, model_confidence=0.40)
        assert top is None, "Low confidence should return None"

    def test_results_sorted_by_edge(self):
        probs = make_probs(home=0.50, draw=0.30, away=0.20)
        snapshot = make_market_snapshot()
        results = self.calc.analyze(probs, snapshot)
        edges = [r.edge for r in results]
        assert edges == sorted(edges, reverse=True)


# ─────────────────────────────────────────────────────────────────────────────
# Test: Kelly math
# ─────────────────────────────────────────────────────────────────────────────

class TestKellyMath:
    def test_kelly_positive_edge(self):
        """Con P=0.55 y odds=2.0, Kelly debe ser positivo."""
        k = kelly_full(0.55, 2.0)
        # f* = (1*0.55 - 0.45) / 1 = 0.10
        assert abs(k - 0.10) < 1e-9

    def test_kelly_no_edge(self):
        """Con P=0.45 y odds=2.0, Kelly debe ser negativo."""
        k = kelly_full(0.45, 2.0)
        assert k < 0

    def test_kelly_fractional(self):
        full = kelly_full(0.55, 2.0)
        frac = kelly_fractional(full, 0.25)
        assert abs(frac - full * 0.25) < 1e-9

    def test_kelly_invalid_odds(self):
        with pytest.raises(InvalidKellyInputError):
            kelly_full(0.55, 0.9)

    def test_kelly_invalid_prob(self):
        with pytest.raises(InvalidKellyInputError):
            kelly_full(0.0, 2.0)

    def test_ev_positive(self):
        ev = expected_value(0.60, 2.0)
        assert ev == pytest.approx(0.20, abs=1e-9)

    def test_ev_negative(self):
        ev = expected_value(0.40, 2.0)
        assert ev == pytest.approx(-0.20, abs=1e-9)

    def test_clv_positive(self):
        """Apostamos a 2.20, cierre fue 1.95 → CLV positivo."""
        clv = closing_line_value(2.20, 1.95)
        assert clv > 0
        assert abs(clv - (2.20/1.95 - 1)) < 1e-9

    def test_risk_tier_classification(self):
        assert risk_tier_from_pct(0.010) == RiskTier.LOW
        assert risk_tier_from_pct(0.020) == RiskTier.MEDIUM
        assert risk_tier_from_pct(0.035) == RiskTier.HIGH


# ─────────────────────────────────────────────────────────────────────────────
# Test: RiskEngine
# ─────────────────────────────────────────────────────────────────────────────

class TestRiskEngine:
    def setup_method(self):
        config = BankrollConfig(
            total_bankroll=1000.0,
            kelly_fraction=0.25,
            max_stake_pct=0.04,
            min_stake_pct=0.005,
            min_edge=0.02,
            min_confidence=0.60,
        )
        self.engine = RiskEngine(config)

    def test_skip_low_edge(self):
        result = self.engine.evaluate(
            model_probability=0.47,
            decimal_odds=2.10,
            edge=0.01,   # < 2% mínimo
            model_confidence=0.75,
        )
        assert not result.should_bet
        assert "Edge" in result.skip_reason

    def test_skip_low_confidence(self):
        result = self.engine.evaluate(
            model_probability=0.55,
            decimal_odds=2.10,
            edge=0.05,
            model_confidence=0.50,  # < 60% mínimo
        )
        assert not result.should_bet
        assert "Confianza" in result.skip_reason

    def test_bet_valid_scenario(self):
        result = self.engine.evaluate(
            model_probability=0.55,
            decimal_odds=2.10,
            edge=0.05,
            model_confidence=0.75,
        )
        assert result.should_bet
        assert result.stake_pct <= 0.04
        assert result.stake_pct >= 0.005
        assert result.stake_amount > 0
        assert result.risk_tier is not None

    def test_stake_never_exceeds_max(self):
        """Incluso con Kelly muy alto, stake no supera max_stake_pct."""
        result = self.engine.evaluate(
            model_probability=0.90,
            decimal_odds=1.20,  # Odds muy bajas → Kelly teóricamente alto
            edge=0.075,
            model_confidence=0.90,
        )
        if result.should_bet:
            assert result.stake_pct <= 0.04

    def test_skip_impossible_odds(self):
        result = self.engine.evaluate(
            model_probability=0.80,
            decimal_odds=1.02,  # < 1.05
            edge=0.05,
            model_confidence=0.80,
        )
        assert not result.should_bet

    def test_drawdown_protection(self):
        """Con drawdown >15%, el stake debe reducirse 50%."""
        result_normal = self.engine.evaluate(
            model_probability=0.55,
            decimal_odds=2.10,
            edge=0.05,
            model_confidence=0.75,
            current_bankroll=1000.0,
            initial_bankroll=1000.0,
        )
        result_drawdown = self.engine.evaluate(
            model_probability=0.55,
            decimal_odds=2.10,
            edge=0.05,
            model_confidence=0.75,
            current_bankroll=800.0,  # 20% drawdown
            initial_bankroll=1000.0,
        )
        if result_normal.should_bet and result_drawdown.should_bet:
            assert result_drawdown.stake_pct <= result_normal.stake_pct * 0.55
            assert result_drawdown.drawdown_protection_active


# ─────────────────────────────────────────────────────────────────────────────
# Test: Pydantic Schemas — validation
# ─────────────────────────────────────────────────────────────────────────────

class TestSchemaValidation:
    def test_match_request_valid(self):
        req = MatchRequest(
            home_team="Real Madrid",
            away_team="Barcelona",
            competition="la_liga",
            match_date=date(2024, 10, 26),
        )
        assert req.home_team == "Real Madrid"

    def test_match_request_same_team_raises(self):
        with pytest.raises(Exception):
            MatchRequest(
                home_team="Barcelona",
                away_team="Barcelona",
                competition="la_liga",
                match_date=date(2024, 10, 26),
            )

    def test_probability_result_invalid_sum(self):
        with pytest.raises(Exception):
            ProbabilityResult(
                home_win=0.40, draw=0.30, away_win=0.40,  # Suma != 1
                over_25=0.60, under_25=0.40,
                btts_yes=0.55, btts_no=0.45,
                lambda_home=1.4, lambda_away=1.1,
                model_version="test",
                poisson_weight=0.70, elo_weight=0.30,
                confidence=0.75,
                data_quality=DataQuality.HIGH,
            )

    def test_stake_result_bet_requires_amount(self):
        with pytest.raises(Exception):
            StakeResult(
                should_bet=True,
                stake_pct=0.02,
                stake_amount=0.0,  # should_bet=True pero amount=0
                kelly_full=0.08,
                kelly_fractional=0.02,
                risk_tier=RiskTier.LOW,
                skip_reason=None,
                edge_check_passed=True,
                ev_check_passed=True,
                confidence_check_passed=True,
            )

    def test_analysis_result_bet_requires_edge(self):
        from sports_betting.pipeline import BettingAnalysisPipeline, PipelineConfig
        import datetime
        probs = make_probs()
        with pytest.raises(Exception):
            from sports_betting.schemas import AnalysisResult
            AnalysisResult(
                home_team="A", away_team="B",
                competition="test", match_date=date.today(),
                action=BettingAction.BET,
                market=Market.HOME_WIN,
                model_probs=probs,
                edge_result=None,    # BET sin edge_result → debe fallar
                stake_result=None,
                analysis_timestamp=datetime.datetime.now(tz=datetime.timezone.utc),
            )


# ─────────────────────────────────────────────────────────────────────────────
# Integration test: Pipeline completo (stub data)
# ─────────────────────────────────────────────────────────────────────────────

class TestPipelineIntegration:
    def setup_method(self):
        config = PipelineConfig(
            use_stub_data=True,
            enable_llm=False,
            bankroll=1000.0,
        )
        self.pipeline = BettingAnalysisPipeline(config, llm=None)

    def test_pipeline_runs_without_odds(self):
        req = MatchRequest(
            home_team="Real Madrid",
            away_team="Barcelona",
            competition="la_liga",
            match_date=date(2024, 10, 26),
        )
        result = self.pipeline.run(req)
        assert result is not None
        assert result.action in (BettingAction.BET, BettingAction.SKIP, BettingAction.WAIT)
        # Sin odds API, siempre debe ser SKIP
        assert result.action == BettingAction.SKIP
        assert result.skip_reason is not None

    def test_result_is_always_valid(self):
        """El pipeline nunca debe lanzar excepción no controlada."""
        req = MatchRequest(
            home_team="Team A",
            away_team="Team B",
            competition="premier_league",
            match_date=date(2024, 12, 1),
        )
        result = self.pipeline.run(req)
        # Verificar que el AnalysisResult pasó validación de Pydantic
        assert result.model_probs is not None
        assert 0 <= result.model_probs.confidence <= 1.0

    def test_determinism_across_runs(self):
        req = MatchRequest(
            home_team="Atletico Madrid",
            away_team="Sevilla",
            competition="la_liga",
            match_date=date(2024, 11, 15),
        )
        r1 = self.pipeline.run(req)
        r2 = self.pipeline.run(req)
        assert r1.model_probs.home_win == r2.model_probs.home_win
        assert r1.action == r2.action


# ─────────────────────────────────────────────────────────────────────────────
# Run
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
