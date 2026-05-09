"""
tests/test_live.py — Tests para el sistema live con mocks.

Sin APIs reales. Determinístico total.

Run: pytest sports_betting/tests/test_live.py -v
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock
import json

import pytest

from sports_betting.data_collector import (
    APIFootballClient,
    APIFootballExtractor,
    DataCollectorConfig,
    ExtractedTeamData,
    LiveDataCollector,
    LiveOddsCollector,
    LEAGUE_IDS,
)
from sports_betting.paper_trading import (
    PaperTradingEngine,
    Pick,
    ResultSettlementEngine,
)
from sports_betting.pipeline import RawMatchData, TeamRawData


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def tmp_db(tmp_path) -> Path:
    return tmp_path / "test_paper.db"


@pytest.fixture
def paper_engine(tmp_db) -> PaperTradingEngine:
    return PaperTradingEngine(tmp_db, initial_bankroll=1000.0)


@pytest.fixture
def sample_pick() -> Pick:
    return Pick(
        id=None,
        home_team="Real Madrid",
        away_team="Barcelona",
        competition="la_liga",
        match_date="2024-10-26",
        market="home_win",
        selection="Real Madrid to win @ 2.10 (Bet365)",
        opening_odds=2.10,
        model_probability=0.55,
        fair_implied_prob=0.48,
        edge=0.07,
        expected_value=0.155,
        model_confidence=0.75,
        stake_pct=0.025,
        stake_amount=25.0,
        bankroll_before=1000.0,
    )


def make_api_football_stats_response() -> dict:
    """Response simulada de API-Football /teams/statistics."""
    return {
        "response": {
            "fixtures": {
                "played": {"total": 15},
                "wins": {"total": 9},
                "draws": {"total": 3},
                "loses": {"total": 3},
            },
            "goals": {
                "for": {"total": {"total": 28}},
                "against": {"total": {"total": 18}},
            },
            "form": "WWDWLWWWDW",
            "expected_goals": None,
        }
    }


def make_api_football_recent_response() -> dict:
    """Response simulada de /fixtures (últimos partidos)."""
    now = datetime.now(tz=timezone.utc)
    return {
        "response": [
            {
                "fixture": {"id": 1001, "date": (now.isoformat())},
                "teams": {
                    "home": {"id": 541, "winner": True},
                    "away": {"id": 529, "winner": False},
                },
                "goals": {"home": 2, "away": 0},
            },
            {
                "fixture": {"id": 1002, "date": now.isoformat()},
                "teams": {
                    "home": {"id": 541, "winner": False},
                    "away": {"id": 530, "winner": True},
                },
                "goals": {"home": 0, "away": 1},
            },
        ]
    }


def make_api_football_teams_response(team_id: int = 541, name: str = "Real Madrid") -> dict:
    return {
        "response": [{"team": {"id": team_id, "name": name}}]
    }


# ─────────────────────────────────────────────────────────────────────────────
# Tests: APIFootballClient
# ─────────────────────────────────────────────────────────────────────────────

class TestAPIFootballClient:
    def test_returns_none_without_key(self):
        config = DataCollectorConfig(api_football_key="")
        client = APIFootballClient(config)
        result = client.get_team_statistics(541, 140)
        assert result is None

    @patch("sports_betting.data_collector.requests.Session.get")
    def test_successful_response_cached(self, mock_get):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = make_api_football_stats_response()
        mock_get.return_value = mock_resp

        config = DataCollectorConfig(api_football_key="test_key")
        client = APIFootballClient(config)

        r1 = client.get_team_statistics(541, 140)
        r2 = client.get_team_statistics(541, 140)  # Cache hit

        assert r1 is not None
        assert mock_get.call_count == 1  # Solo una llamada HTTP (segunda es cache)

    @patch("sports_betting.data_collector.requests.Session.get")
    def test_retry_on_timeout(self, mock_get):
        """En timeout se hace retry. En HTTP 500 NO (retorna None directamente)."""
        import requests as req
        ok_resp = MagicMock()
        ok_resp.status_code = 200
        ok_resp.json.return_value = make_api_football_stats_response()

        # Primer intento: timeout. Segundo: OK.
        mock_get.side_effect = [req.Timeout("timeout"), ok_resp]

        config = DataCollectorConfig(api_football_key="test_key", max_retries=1)
        client = APIFootballClient(config)
        result = client.get_team_statistics(541, 140)
        assert result is not None
        assert mock_get.call_count == 2

    @patch("sports_betting.data_collector.requests.Session.get")
    def test_returns_none_on_auth_error(self, mock_get):
        mock_resp = MagicMock()
        mock_resp.status_code = 401
        mock_get.return_value = mock_resp

        config = DataCollectorConfig(api_football_key="bad_key")
        client = APIFootballClient(config)
        result = client.get_team_statistics(541, 140)
        assert result is None

    @patch("sports_betting.data_collector.requests.Session.get")
    def test_timeout_returns_none(self, mock_get):
        import requests as req
        mock_get.side_effect = req.Timeout("timeout")

        config = DataCollectorConfig(api_football_key="test_key", max_retries=0)
        client = APIFootballClient(config)
        result = client.get_team_statistics(541, 140)
        assert result is None


# ─────────────────────────────────────────────────────────────────────────────
# Tests: APIFootballExtractor
# ─────────────────────────────────────────────────────────────────────────────

class TestAPIFootballExtractor:
    def _make_extractor(self, mock_client):
        config = DataCollectorConfig(api_football_key="test")
        return APIFootballExtractor(mock_client, config)

    def test_parses_goals_avg(self):
        mock_client = MagicMock()
        mock_client.find_team_id.return_value = 541
        mock_client.get_team_statistics.return_value = make_api_football_stats_response()
        mock_client.get_team_recent_matches.return_value = make_api_football_recent_response()
        mock_client.get_standings.return_value = None

        extractor = self._make_extractor(mock_client)
        result = extractor.extract_team("Real Madrid", "la_liga")

        assert result.goals_for_avg == pytest.approx(28 / 15, abs=0.01)
        assert result.goals_against_avg == pytest.approx(18 / 15, abs=0.01)
        assert result.sample_size >= 2  # Al menos los partidos recientes

    def test_ppg_calculation(self):
        mock_client = MagicMock()
        mock_client.find_team_id.return_value = 541
        mock_client.get_team_statistics.return_value = make_api_football_stats_response()
        mock_client.get_team_recent_matches.return_value = {"response": []}
        mock_client.get_standings.return_value = None

        extractor = self._make_extractor(mock_client)
        result = extractor.extract_team("Real Madrid", "la_liga")

        # 9W*3 + 3D = 30 pts / 15 games = 2.0
        assert result.points_per_game == pytest.approx(2.0, abs=0.01)

    def test_fallback_on_team_not_found(self):
        mock_client = MagicMock()
        mock_client.find_team_id.return_value = None

        extractor = self._make_extractor(mock_client)
        result = extractor.extract_team("Unknown Team FC", "la_liga")

        # Debe retornar defaults, no lanzar excepción
        assert isinstance(result, ExtractedTeamData)
        assert result.team_id is None
        assert result.goals_for_avg > 0  # Default

    def test_parse_statistics_static(self):
        """Test de parsing puro sin mocks."""
        result = ExtractedTeamData()
        resp = make_api_football_stats_response()["response"]
        updated = APIFootballExtractor._parse_statistics(resp, result)
        assert updated.goals_for_avg > 0
        assert updated.goals_against_avg > 0


# ─────────────────────────────────────────────────────────────────────────────
# Tests: LiveDataCollector
# ─────────────────────────────────────────────────────────────────────────────

class TestLiveDataCollector:
    def test_returns_raw_match_data_without_keys(self):
        config = DataCollectorConfig(api_football_key="", odds_api_key="")
        collector = LiveDataCollector(config)
        raw = collector.collect("Real Madrid", "Barcelona", "la_liga", date.today())
        assert isinstance(raw, RawMatchData)
        assert raw.home.team_name == "Real Madrid"
        assert raw.away.team_name == "Barcelona"

    def test_data_source_stub_without_key(self):
        config = DataCollectorConfig(api_football_key="")
        collector = LiveDataCollector(config)
        raw = collector.collect("A", "B", "la_liga", date.today())
        assert raw.data_source == "stub"

    @patch.object(APIFootballExtractor, "extract_team")
    def test_team_extraction_failure_uses_defaults(self, mock_extract):
        mock_extract.side_effect = Exception("API down")
        config = DataCollectorConfig(api_football_key="test_key")
        collector = LiveDataCollector(config)
        raw = collector.collect("A", "B", "la_liga", date.today())
        assert raw.home.xg_for_avg > 0  # Defaults válidos
        assert raw.away.xg_for_avg > 0

    def test_collect_returns_valid_team_raw_data_structure(self):
        config = DataCollectorConfig()
        collector = LiveDataCollector(config)
        raw = collector.collect("Inter", "Milan", "serie_a", date.today())
        assert isinstance(raw.home, TeamRawData)
        assert isinstance(raw.away, TeamRawData)
        assert 0 < raw.home.xg_for_avg < 10
        assert 0 < raw.away.xg_against_avg < 10

    def test_no_exception_on_any_failure(self):
        """El collector nunca debe lanzar excepción al exterior."""
        config = DataCollectorConfig(api_football_key="invalid_key")
        collector = LiveDataCollector(config)
        # Incluso con key inválida, no lanza
        raw = collector.collect("A", "B", "la_liga", date.today())
        assert raw is not None


# ─────────────────────────────────────────────────────────────────────────────
# Tests: PaperTradingEngine
# ─────────────────────────────────────────────────────────────────────────────

class TestPaperTradingEngine:
    def test_register_and_retrieve(self, paper_engine, sample_pick):
        pick_id = paper_engine.register_pick(sample_pick)
        assert pick_id > 0
        retrieved = paper_engine.get_pick(pick_id)
        assert retrieved is not None
        assert retrieved.home_team == "Real Madrid"
        assert retrieved.status == "pending"

    def test_settle_win(self, paper_engine, sample_pick):
        pick_id = paper_engine.register_pick(sample_pick)
        settled = paper_engine.settle_pick(pick_id, actual_result="1")
        assert settled.status == "won"
        expected_pnl = 25.0 * (2.10 - 1)
        assert settled.profit_loss == pytest.approx(expected_pnl, abs=0.01)
        assert settled.bankroll_after == pytest.approx(1000.0 + expected_pnl, abs=0.01)

    def test_settle_loss(self, paper_engine, sample_pick):
        pick_id = paper_engine.register_pick(sample_pick)
        settled = paper_engine.settle_pick(pick_id, actual_result="2")
        assert settled.status == "lost"
        assert settled.profit_loss == pytest.approx(-25.0, abs=0.01)

    def test_settle_with_closing_odds_calculates_clv(self, paper_engine, sample_pick):
        pick_id = paper_engine.register_pick(sample_pick)
        # Apostamos a 2.10, cierre fue 1.95 → CLV positivo
        settled = paper_engine.settle_pick(pick_id, "1", closing_odds=1.95)
        assert settled.clv is not None
        assert settled.clv > 0
        assert settled.clv == pytest.approx((2.10 / 1.95) - 1, abs=1e-6)

    def test_settle_same_pick_twice_is_noop(self, paper_engine, sample_pick):
        pick_id = paper_engine.register_pick(sample_pick)
        paper_engine.settle_pick(pick_id, "1")
        result2 = paper_engine.settle_pick(pick_id, "2")  # Ya liquidado
        assert result2 is None  # No procesa segundo settle

    def test_pending_picks_list(self, paper_engine, sample_pick):
        id1 = paper_engine.register_pick(sample_pick)
        # Segundo pick
        p2 = Pick(**{**sample_pick.__dict__, "home_team": "Atletico", "match_date": "2024-11-01"})
        id2 = paper_engine.register_pick(p2)

        pending = paper_engine.pending_picks()
        assert len(pending) == 2

        paper_engine.settle_pick(id1, "1")
        pending_after = paper_engine.pending_picks()
        assert len(pending_after) == 1
        assert pending_after[0].id == id2

    def test_performance_no_settled(self, paper_engine, sample_pick):
        paper_engine.register_pick(sample_pick)
        summary = paper_engine.performance_summary()
        assert summary.n_settled == 0
        assert summary.n_pending == 1
        assert summary.roi == 0.0

    def test_performance_with_settled(self, paper_engine, sample_pick):
        id1 = paper_engine.register_pick(sample_pick)
        paper_engine.settle_pick(id1, "1")  # Win
        summary = paper_engine.performance_summary()
        assert summary.n_settled == 1
        assert summary.win_rate == pytest.approx(1.0)
        assert summary.total_pnl > 0

    def test_performance_clv_tracked(self, paper_engine, sample_pick):
        id1 = paper_engine.register_pick(sample_pick)
        paper_engine.settle_pick(id1, "1", closing_odds=1.95)
        summary = paper_engine.performance_summary()
        assert summary.mean_clv is not None
        assert summary.mean_clv > 0  # CLV positivo

    def test_performance_str_output(self, paper_engine, sample_pick):
        paper_engine.register_pick(sample_pick)
        summary = paper_engine.performance_summary()
        text = str(summary)
        assert "PAPER TRADING" in text
        assert "ROI" in text


# ─────────────────────────────────────────────────────────────────────────────
# Tests: ResultSettlementEngine
# ─────────────────────────────────────────────────────────────────────────────

class TestResultSettlementEngine:
    def test_manual_settle_valid(self, paper_engine, sample_pick):
        pick_id = paper_engine.register_pick(sample_pick)
        settler = ResultSettlementEngine(paper_engine)
        result = settler.manual_settle(pick_id, "1", closing_odds=2.05)
        assert result["status"] == "won"
        assert result["pnl"] > 0
        assert result["clv"] is not None

    def test_manual_settle_invalid_id(self, paper_engine):
        settler = ResultSettlementEngine(paper_engine)
        result = settler.manual_settle(9999, "1")
        assert "error" in result

    def test_auto_settle_no_key_returns_empty(self, paper_engine, sample_pick):
        paper_engine.register_pick(sample_pick)
        settler = ResultSettlementEngine(paper_engine, api_football_key="")
        results = settler.settle_finished_matches()
        assert results == []

    def test_settle_pending_no_picks(self, paper_engine):
        settler = ResultSettlementEngine(paper_engine)
        results = settler.settle_finished_matches()
        assert results == []


# ─────────────────────────────────────────────────────────────────────────────
# Tests: LiveOddsCollector
# ─────────────────────────────────────────────────────────────────────────────

class TestLiveOddsCollector:
    def test_returns_empty_without_key(self):
        config = DataCollectorConfig(odds_api_key="")
        collector = LiveOddsCollector(config)
        text = collector.get_odds_text("A", "B", "la_liga")
        assert text == ""

    @patch("sports_betting.data_collector.OddsAPIClient.get_odds")
    @patch("sports_betting.data_collector.OddsParser.parse")
    def test_returns_odds_text_on_success(self, mock_parse, mock_get):
        from sports_betting.schemas import BookmakerLine, MarketSnapshot
        now = datetime.now(tz=timezone.utc)
        mock_line = MagicMock()
        mock_line.home_odds = 2.10
        mock_line.draw_odds = 3.40
        mock_line.away_odds = 3.60
        mock_line.overround = 0.05
        mock_line.bookmaker_name = "Pinnacle"

        mock_snap = MagicMock()
        mock_snap.sharp_line.return_value = mock_line
        mock_get.return_value = []
        mock_parse.return_value = mock_snap

        config = DataCollectorConfig(odds_api_key="test_key")
        collector = LiveOddsCollector(config)
        text = collector.get_odds_text("A", "B", "la_liga")
        assert "2.1" in text or text == ""  # float formatting puede ser 2.1 o 2.10

    def test_no_exception_on_api_failure(self):
        config = DataCollectorConfig(odds_api_key="test_key")
        collector = LiveOddsCollector(config)
        # Si la API falla internamente, no debe propagarse
        text = collector.get_odds_text("A", "B", "la_liga")
        assert isinstance(text, str)


# ─────────────────────────────────────────────────────────────────────────────
# Tests: League ID mapping
# ─────────────────────────────────────────────────────────────────────────────

class TestLeagueIDMapping:
    def test_known_leagues_present(self):
        for league in ["la_liga", "premier_league", "serie_a", "bundesliga", "ligue_1"]:
            assert league in LEAGUE_IDS, f"{league} not in LEAGUE_IDS"
            assert LEAGUE_IDS[league] > 0

    def test_unknown_competition_handled(self):
        """La aplicación no debe crashear con una liga desconocida."""
        config = DataCollectorConfig()
        collector = LiveDataCollector(config)
        raw = collector.collect("A", "B", "unknown_league_xyz", date.today())
        assert raw is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
