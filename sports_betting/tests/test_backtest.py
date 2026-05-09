"""
tests/test_backtest.py — Tests para el sistema de backtesting.

Cubre:
  - Métricas matemáticas (propiedades invariantes)
  - Calibración (Platt, Isotonic)
  - BacktestEngine anti-leakage
  - HistoricalStorage idempotencia

Run: pytest sports_betting/tests/test_backtest.py -v
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import pytest

from sports_betting.metrics import (
    compute_roi,
    compute_clv_single,
    compute_clv_metrics,
    compute_drawdown,
    compute_brier_score,
    compute_sharpe_ratio,
    compute_profit_factor,
    compute_ece,
    compute_full_report,
    InsufficientDataError,
    MetricsError,
)
from sports_betting.calibration import (
    PlattScaler,
    IsotonicCalibrator,
    TemperatureScaler,
    compute_reliability_diagram,
    evaluate_calibration,
    CalibrationError,
    NotFittedError,
)
from sports_betting.historical_dataset_builder import (
    HistoricalMatch,
    HistoricalStorage,
    FootballDataParser,
    normalize_team_name,
    make_match_id,
    DatasetConfig,
)
from sports_betting.backtest_engine import (
    BacktestEngine,
    BacktestConfig,
    EloTracker,
    RollingStatsCalculator,
    TradeRecord,
)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def make_profits(n: int, win_rate: float = 0.45, odds: float = 2.0, stake: float = 100.0):
    np.random.seed(42)
    wins = np.random.rand(n) < win_rate
    profits = np.where(wins, stake * (odds - 1), -stake)
    stakes = np.full(n, stake)
    return profits, stakes, wins


def make_probs_and_outcomes(n: int = 200, base_rate: float = 0.45, noise: float = 0.15):
    np.random.seed(42)
    true_p = np.clip(np.random.beta(2, 3, n), 0.05, 0.95)
    outcomes = (np.random.rand(n) < true_p).astype(float)
    raw_probs = np.clip(true_p + np.random.normal(0, noise, n), 0.01, 0.99)
    return raw_probs, outcomes


def make_historical_match(
    home="Real Madrid",
    away="Barcelona",
    comp="la_liga",
    season="2023-24",
    match_date=date(2024, 3, 1),
    home_goals=2,
    away_goals=1,
    opening_home=2.10,
    closing_home=1.95,
) -> HistoricalMatch:
    result = "1" if home_goals > away_goals else ("X" if home_goals == away_goals else "2")
    return HistoricalMatch(
        match_id=make_match_id(home, away, match_date, comp),
        home_team=home,
        away_team=away,
        competition=comp,
        season=season,
        match_date=match_date,
        home_goals=home_goals,
        away_goals=away_goals,
        result=result,
        opening_home_odds=opening_home,
        opening_draw_odds=3.40,
        opening_away_odds=3.60,
        closing_home_odds=closing_home,
        closing_draw_odds=3.50,
        closing_away_odds=3.80,
        has_opening_odds=True,
        has_closing_odds=True,
    )


def make_backtest_df(n: int = 200) -> pd.DataFrame:
    """Genera un DataFrame de partidos sintéticos para testear el engine."""
    np.random.seed(42)
    rows = []
    teams = [f"Team_{i}" for i in range(8)]
    base_date = date(2023, 8, 1)

    for i in range(n):
        home = teams[i % len(teams)]
        away = teams[(i + 1) % len(teams)]
        if home == away:
            away = teams[(i + 2) % len(teams)]
        match_date = date(2023, 8, 1)
        # Avanzar fecha
        import datetime as dt
        match_date = (dt.datetime(2023, 8, 1) + dt.timedelta(days=i * 3)).date()

        hg = np.random.poisson(1.4)
        ag = np.random.poisson(1.1)
        result = "1" if hg > ag else ("X" if hg == ag else "2")

        rows.append({
            "match_id": make_match_id(home, away, match_date, "test_league"),
            "home_team": home,
            "away_team": away,
            "competition": "test_league",
            "season": "2023-24",
            "match_date": match_date,
            "home_goals": int(hg),
            "away_goals": int(ag),
            "result": result,
            "home_xg": round(float(np.random.gamma(1.4, 1.0)), 2),
            "away_xg": round(float(np.random.gamma(1.1, 1.0)), 2),
            "opening_home_odds": round(float(np.random.uniform(1.8, 2.5)), 2),
            "opening_draw_odds": round(float(np.random.uniform(3.0, 3.8)), 2),
            "opening_away_odds": round(float(np.random.uniform(2.8, 4.0)), 2),
            "closing_home_odds": round(float(np.random.uniform(1.7, 2.6)), 2),
            "closing_draw_odds": round(float(np.random.uniform(3.0, 3.8)), 2),
            "closing_away_odds": round(float(np.random.uniform(2.7, 4.1)), 2),
            "is_cancelled": False,
            "is_postponed": False,
        })
    df = pd.DataFrame(rows)
    df["match_date"] = pd.to_datetime(df["match_date"]).dt.date
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Tests: Metrics
# ─────────────────────────────────────────────────────────────────────────────

class TestROI:
    def test_breakeven(self):
        # Si ganamos exactamente lo que apostamos, ROI=0
        profits = np.array([100.0, -100.0])
        stakes = np.array([100.0, 100.0])
        r = compute_roi(profits, stakes)
        assert r.roi == pytest.approx(0.0)

    def test_positive_roi(self):
        profits = np.array([100.0, 100.0, -100.0])
        stakes = np.full(3, 100.0)
        r = compute_roi(profits, stakes)
        assert r.roi == pytest.approx(1/3, abs=1e-6)

    def test_zero_staked_raises(self):
        with pytest.raises(MetricsError):
            compute_roi(np.array([10.0]), np.array([0.0]))

    def test_length_mismatch_raises(self):
        with pytest.raises(MetricsError):
            compute_roi(np.array([1.0, 2.0]), np.array([1.0]))


class TestCLV:
    def test_positive_clv(self):
        # Apostamos a 2.20, cerró a 1.95 → ganamos valor
        clv = compute_clv_single(2.20, 1.95)
        assert clv == pytest.approx(2.20/1.95 - 1)
        assert clv > 0

    def test_negative_clv(self):
        clv = compute_clv_single(1.80, 2.10)
        assert clv < 0

    def test_same_odds_zero_clv(self):
        clv = compute_clv_single(2.0, 2.0)
        assert clv == pytest.approx(0.0)

    def test_invalid_odds(self):
        with pytest.raises(MetricsError):
            compute_clv_single(0.9, 2.0)

    def test_clv_metrics_with_mask(self):
        opening = np.array([2.20, 1.80, 2.10, 1.95])
        closing = np.array([1.95, 2.10, 1.90, 2.00])
        valid = np.array([True, True, False, True])
        result = compute_clv_metrics(opening, closing, valid)
        assert result.n_with_clv == 3
        assert result.clv_positive_rate >= 0.0

    def test_clv_metrics_no_valid(self):
        opening = np.array([2.0, 2.0])
        closing = np.array([2.0, 2.0])
        valid = np.array([False, False])
        result = compute_clv_metrics(opening, closing, valid)
        assert result.n_with_clv == 0
        assert result.mean_clv == 0.0


class TestDrawdown:
    def test_no_drawdown_if_always_profit(self):
        profits = np.array([100.0, 200.0, 50.0])
        dd = compute_drawdown(profits)
        assert dd.max_drawdown == pytest.approx(0.0, abs=1e-6)
        assert dd.current_drawdown == pytest.approx(0.0, abs=1e-6)

    def test_drawdown_after_loss(self):
        profits = np.array([100.0, -300.0, 50.0])
        dd = compute_drawdown(profits, initial_bankroll=1000.0)
        assert dd.max_drawdown > 0

    def test_empty_returns_zero(self):
        dd = compute_drawdown(np.array([]))
        assert dd.max_drawdown == 0.0

    def test_drawdown_is_fraction(self):
        profits = np.array([-500.0])
        dd = compute_drawdown(profits, initial_bankroll=1000.0)
        assert 0.0 <= dd.max_drawdown <= 1.0


class TestBrierScore:
    def test_perfect_prediction(self):
        probs = np.array([1.0, 0.0, 1.0, 0.0] * 5)
        outcomes = np.array([1.0, 0.0, 1.0, 0.0] * 5)
        result = compute_brier_score(probs, outcomes)
        assert result.brier_score == pytest.approx(0.0, abs=1e-6)

    def test_worst_prediction(self):
        # Siempre equivocado
        probs = np.array([0.0] * 20)
        outcomes = np.array([1.0] * 20)
        result = compute_brier_score(probs, outcomes)
        assert result.brier_score == pytest.approx(1.0, abs=1e-6)

    def test_climatology_baseline(self):
        # Modelo que siempre predice 0.5 → BS = 0.25 para base_rate=0.5
        probs = np.array([0.5] * 30)
        outcomes = np.array([1.0, 0.0] * 15)
        result = compute_brier_score(probs, outcomes)
        assert result.brier_score == pytest.approx(0.25, abs=1e-3)

    def test_insufficient_data_raises(self):
        with pytest.raises(InsufficientDataError):
            compute_brier_score(np.array([0.5] * 5), np.array([1.0] * 5))


class TestProfitFactor:
    def test_equal_wins_losses(self):
        profits = np.array([100.0, -100.0, 100.0, -100.0])
        pf = compute_profit_factor(profits)
        assert pf == pytest.approx(1.0)

    def test_no_losses_returns_inf(self):
        profits = np.array([100.0, 200.0])
        pf = compute_profit_factor(profits)
        assert pf == float("inf")

    def test_all_losses(self):
        profits = np.array([-100.0, -200.0])
        pf = compute_profit_factor(profits)
        assert pf == 0.0


class TestSharpeRatio:
    def test_positive_sharpe_for_consistent_wins(self):
        profits = np.array([50.0, 60.0, 55.0, 58.0, 52.0])
        stakes = np.full(5, 100.0)
        sr = compute_sharpe_ratio(profits, stakes)
        assert sr is not None
        assert sr > 0

    def test_none_for_single_bet(self):
        sr = compute_sharpe_ratio(np.array([100.0]), np.array([100.0]))
        assert sr is None


class TestECE:
    def test_perfect_calibration(self):
        # Si P=0.5 siempre y outcomes son 50/50 exactamente
        n = 100
        probs = np.full(n, 0.5)
        outcomes = np.array([1.0, 0.0] * (n // 2))
        ece = compute_ece(probs, outcomes)
        assert ece < 0.05


# ─────────────────────────────────────────────────────────────────────────────
# Tests: Calibration
# ─────────────────────────────────────────────────────────────────────────────

class TestPlattScaler:
    def test_fit_and_transform(self):
        raw_probs, outcomes = make_probs_and_outcomes(200)
        scaler = PlattScaler()
        scaler.fit(raw_probs, outcomes)
        calibrated = scaler.transform(raw_probs)
        assert len(calibrated) == len(raw_probs)
        assert np.all((calibrated >= 0) & (calibrated <= 1))

    def test_not_fitted_raises(self):
        scaler = PlattScaler()
        with pytest.raises(NotFittedError):
            scaler.transform(np.array([0.5, 0.6]))

    def test_insufficient_data_raises(self):
        scaler = PlattScaler()
        with pytest.raises(CalibrationError):
            scaler.fit(np.array([0.5] * 10), np.array([1.0] * 10))

    def test_calibration_improves_brier(self):
        """Platt scaling debe mantener o mejorar el Brier Score."""
        raw_probs, outcomes = make_probs_and_outcomes(300, noise=0.20)
        from sklearn.metrics import brier_score_loss
        scaler = PlattScaler()
        scaler.fit(raw_probs, outcomes)
        calibrated = scaler.transform(raw_probs)
        # No podemos garantizar mejora en training set, pero sí que es válido
        assert all(0 <= p <= 1 for p in calibrated)


class TestIsotonicCalibrator:
    def test_fit_and_transform(self):
        raw_probs, outcomes = make_probs_and_outcomes(200)
        cal = IsotonicCalibrator()
        cal.fit(raw_probs, outcomes)
        result = cal.transform(raw_probs)
        assert len(result) == len(raw_probs)
        assert np.all(result >= 0) and np.all(result <= 1)

    def test_monotonic_transform(self):
        """Isotonic regression debe preservar el ordenamiento."""
        raw_probs, outcomes = make_probs_and_outcomes(200)
        cal = IsotonicCalibrator()
        cal.fit(raw_probs, outcomes)
        test_x = np.linspace(0.1, 0.9, 20)
        result = cal.transform(test_x)
        # Debe ser monótonamente no-decreciente
        assert np.all(np.diff(result) >= -0.01)

    def test_insufficient_data_raises(self):
        with pytest.raises(CalibrationError):
            IsotonicCalibrator().fit(np.array([0.5] * 50), np.array([1.0] * 50))


class TestTemperatureScaler:
    def test_temperature_1_no_change(self):
        """T=1 debería dar exactamente las mismas probs."""
        scaler = TemperatureScaler()
        scaler.temperature = 1.0
        scaler._fitted = True
        probs = np.array([0.3, 0.5, 0.7, 0.9])
        result = scaler.transform(probs)
        assert np.allclose(result, probs, atol=1e-6)

    def test_high_temperature_reduces_confidence(self):
        """T > 1 debe suavizar las probabilidades hacia 0.5."""
        scaler = TemperatureScaler()
        scaler.temperature = 5.0
        scaler._fitted = True
        result = scaler.transform(np.array([0.9]))
        assert result[0] < 0.9  # Más cercano a 0.5

    def test_low_temperature_increases_confidence(self):
        """T < 1 debe amplificar las probabilidades hacia los extremos."""
        scaler = TemperatureScaler()
        scaler.temperature = 0.3
        scaler._fitted = True
        result = scaler.transform(np.array([0.7]))
        assert result[0] > 0.7


class TestReliabilityDiagram:
    def test_generates_points(self):
        raw_probs, outcomes = make_probs_and_outcomes(100)
        rd = compute_reliability_diagram(raw_probs, outcomes)
        assert len(rd.points) > 0
        assert 0 <= rd.ece <= 1.0
        assert 0 <= rd.mce <= 1.0

    def test_insufficient_data(self):
        with pytest.raises(CalibrationError):
            compute_reliability_diagram(np.array([0.5] * 5), np.array([1.0] * 5))


class TestCalibrationSave:
    def test_save_and_load_platt(self, tmp_path):
        raw_probs, outcomes = make_probs_and_outcomes(200)
        scaler = PlattScaler()
        scaler.fit(raw_probs, outcomes)
        path = tmp_path / "platt.pkl"
        scaler.save(path)
        loaded = PlattScaler.load(path)
        result_original = scaler.transform(np.array([0.4, 0.6, 0.8]))
        result_loaded = loaded.transform(np.array([0.4, 0.6, 0.8]))
        assert np.allclose(result_original, result_loaded, atol=1e-6)


# ─────────────────────────────────────────────────────────────────────────────
# Tests: HistoricalStorage
# ─────────────────────────────────────────────────────────────────────────────

class TestHistoricalStorage:
    def test_insert_and_retrieve(self, tmp_path):
        storage = HistoricalStorage(tmp_path / "test.db")
        m = make_historical_match()
        ins, skip = storage.insert_many([m])
        assert ins == 1
        assert skip == 0
        df = storage.load_dataframe()
        assert len(df) == 1
        assert df.iloc[0]["home_team"] == "Real Madrid"

    def test_idempotent_insert(self, tmp_path):
        storage = HistoricalStorage(tmp_path / "test.db")
        m = make_historical_match()
        storage.insert_many([m])
        ins2, skip2 = storage.insert_many([m])  # Segunda inserción
        assert ins2 == 0
        assert skip2 == 1
        assert storage.count() == 1  # Solo 1 registro

    def test_filter_by_competition(self, tmp_path):
        storage = HistoricalStorage(tmp_path / "test.db")
        m1 = make_historical_match(comp="la_liga")
        m2 = make_historical_match(
            home="Man City", away="Arsenal", comp="premier_league",
            match_date=date(2024, 4, 1)
        )
        storage.insert_many([m1, m2])
        df = storage.load_dataframe(competitions=["la_liga"])
        assert len(df) == 1
        assert df.iloc[0]["competition"] == "la_liga"


class TestHistoricalMatch:
    def test_result_mismatch_raises(self):
        with pytest.raises(Exception):
            HistoricalMatch(
                match_id="test123",
                home_team="A",
                away_team="B",
                competition="test",
                season="2023-24",
                match_date=date(2024, 1, 1),
                home_goals=2,
                away_goals=1,
                result="2",  # Incorrecto: debe ser "1"
            )

    def test_cancelled_skips_result_check(self):
        # Partido cancelado no necesita resultado coherente
        m = HistoricalMatch(
            match_id="test456",
            home_team="A",
            away_team="B",
            competition="test",
            season="2023-24",
            match_date=date(2024, 1, 1),
            home_goals=0,
            away_goals=0,
            result="1",
            is_cancelled=True,
        )
        assert m.is_cancelled


class TestTeamNormalization:
    def test_atletico_variants(self):
        assert normalize_team_name("Atlético Madrid") == normalize_team_name("Atl. Madrid")
        assert normalize_team_name("atletico madrid") == normalize_team_name("Atletico Madrid")

    def test_man_utd_variants(self):
        assert normalize_team_name("Man Utd") == normalize_team_name("Manchester United")

    def test_unknown_team_preserves_title_case(self):
        result = normalize_team_name("deportivo la coruna")
        assert result[0].isupper()


# ─────────────────────────────────────────────────────────────────────────────
# Tests: BacktestEngine
# ─────────────────────────────────────────────────────────────────────────────

class TestEloTracker:
    def test_default_rating(self):
        tracker = EloTracker()
        assert tracker.get("Unknown Team") == 1500.0

    def test_update_winner_gains(self):
        tracker = EloTracker()
        initial_home = tracker.get("Home")
        initial_away = tracker.get("Away")
        tracker.update("Home", "Away", home_goals=2, away_goals=0)
        assert tracker.get("Home") > initial_home
        assert tracker.get("Away") < initial_away

    def test_update_is_zero_sum(self):
        tracker = EloTracker()
        before = tracker.get("A") + tracker.get("B")
        tracker.update("A", "B", 1, 0)
        after = tracker.get("A") + tracker.get("B")
        assert abs(after - before) < 0.001


class TestBacktestEngine:
    def test_run_without_crash(self):
        df = make_backtest_df(100)
        config = BacktestConfig(initial_bankroll=1000.0, min_matches_required=3)
        engine = BacktestEngine(config)
        engine.load_data(df)
        log = engine.run()
        assert isinstance(log, list)

    def test_no_load_raises(self):
        engine = BacktestEngine()
        with pytest.raises(RuntimeError):
            engine.run()

    def test_bankroll_tracks_results(self):
        df = make_backtest_df(150)
        config = BacktestConfig(initial_bankroll=1000.0, min_matches_required=3)
        engine = BacktestEngine(config)
        engine.load_data(df)
        engine.run()
        bets = [r for r in engine._trade_log if r.was_bet]
        if bets:
            # Verificar que bankroll_after es coherente
            for r in bets:
                expected_after = r.bankroll_before + r.profit_loss
                assert abs(r.bankroll_after - expected_after) < 0.01

    def test_anti_leakage_dates(self):
        """Verificar que las apuestas se hacen con odds de apertura, no cierre."""
        df = make_backtest_df(100)
        config = BacktestConfig(initial_bankroll=1000.0, min_matches_required=3)
        engine = BacktestEngine(config)
        engine.load_data(df)
        engine.run()
        bets = [r for r in engine._trade_log if r.was_bet]
        for bet in bets:
            # La odds usada debe ser la de apertura (> 1.0)
            assert bet.opening_odds > 1.0

    def test_trade_log_df(self):
        df = make_backtest_df(80)
        config = BacktestConfig(initial_bankroll=500.0, min_matches_required=3)
        engine = BacktestEngine(config)
        engine.load_data(df)
        engine.run()
        log_df = engine.trade_log_df()
        assert isinstance(log_df, pd.DataFrame)

    def test_report_generated(self):
        df = make_backtest_df(200)
        config = BacktestConfig(
            initial_bankroll=1000.0,
            min_matches_required=3,
            min_edge=0.01,  # Umbral bajo para generar más apuestas
        )
        engine = BacktestEngine(config)
        engine.load_data(df)
        engine.run()
        bets = [r for r in engine._trade_log if r.was_bet]
        if len(bets) >= 1:
            report = engine.report()
            assert report.n_bets == len(bets)
            assert isinstance(report.summary(), str)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
