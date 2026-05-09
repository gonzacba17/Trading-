"""
paper_trading.py — Paper trading engine y settlement.

SQLite-backed. Thread-safe. CLV tracking automático.
Nunca pierde un pick por errores de API.

Python 3.12 | sqlite3 | sin LLM
"""

from __future__ import annotations

import sqlite3
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
import numpy as np

from .metrics import (
    compute_roi,
    compute_clv_metrics,
    compute_drawdown,
    compute_profit_factor,
    compute_sharpe_ratio,
    FullMetricsReport,
    compute_full_report,
)

logger = logging.getLogger(__name__)

DB_PATH = Path("sports_betting/data/paper_trading.db")


# ─────────────────────────────────────────────────────────────────────────────
# Pick schema
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Pick:
    """Registro de un pick de paper trading."""
    id: int | None
    home_team: str
    away_team: str
    competition: str
    match_date: str
    market: str               # "home_win", "draw", "away_win"
    selection: str            # Texto para el usuario
    opening_odds: float
    model_probability: float
    fair_implied_prob: float
    edge: float
    expected_value: float
    model_confidence: float
    stake_pct: float
    stake_amount: float
    bankroll_before: float

    # Post-settlement
    status: str = "pending"   # "pending", "won", "lost", "void"
    closing_odds: Optional[float] = None
    clv: Optional[float] = None
    profit_loss: Optional[float] = None
    bankroll_after: Optional[float] = None
    actual_result: Optional[str] = None

    created_at: str = ""
    settled_at: str = ""


@dataclass
class PerformanceSummary:
    """Resumen de performance del paper trading."""
    n_picks: int
    n_settled: int
    n_pending: int
    roi: float
    win_rate: float
    mean_clv: Optional[float]
    clv_beat_rate: Optional[float]
    max_drawdown: float
    profit_factor: float
    total_staked: float
    total_pnl: float
    current_bankroll: float

    def __str__(self) -> str:
        lines = [
            "═" * 50,
            "  PAPER TRADING PERFORMANCE",
            "═" * 50,
            f"  Total Picks:    {self.n_picks} ({self.n_pending} pending)",
            f"  Settled:        {self.n_settled}",
            f"  Win Rate:       {self.win_rate:.1%}",
            f"  ROI:            {self.roi:+.2%}",
            f"  Total P&L:      ${self.total_pnl:+.2f}",
            f"  Staked:         ${self.total_staked:.2f}",
            f"  Max Drawdown:   {self.max_drawdown:.1%}",
            f"  Profit Factor:  {self.profit_factor:.2f}",
            f"  Current BR:     ${self.current_bankroll:.2f}",
        ]
        if self.mean_clv is not None:
            lines.append(f"  Mean CLV:       {self.mean_clv:+.2%}")
        if self.clv_beat_rate is not None:
            lines.append(f"  CLV Beat Rate:  {self.clv_beat_rate:.0%}")
        lines.append("═" * 50)
        return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Paper Trading Engine
# ─────────────────────────────────────────────────────────────────────────────

class PaperTradingEngine:
    """
    Gestiona picks de paper trading con persistencia SQLite.

    Thread-safe: usa conexiones por llamada, no compartidas.
    """

    def __init__(self, db_path: Path = DB_PATH, initial_bankroll: float = 1000.0) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = str(db_path)
        self._initial_bankroll = initial_bankroll
        self._init_schema()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS picks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    home_team TEXT NOT NULL,
                    away_team TEXT NOT NULL,
                    competition TEXT NOT NULL,
                    match_date TEXT NOT NULL,
                    market TEXT NOT NULL,
                    selection TEXT NOT NULL,
                    opening_odds REAL NOT NULL,
                    model_probability REAL NOT NULL,
                    fair_implied_prob REAL NOT NULL,
                    edge REAL NOT NULL,
                    expected_value REAL NOT NULL,
                    model_confidence REAL NOT NULL,
                    stake_pct REAL NOT NULL,
                    stake_amount REAL NOT NULL,
                    bankroll_before REAL NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    closing_odds REAL,
                    clv REAL,
                    profit_loss REAL,
                    bankroll_after REAL,
                    actual_result TEXT,
                    created_at TEXT NOT NULL,
                    settled_at TEXT
                )
            """)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_status ON picks(status)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_match ON picks(home_team, away_team, match_date)"
            )

    def register_pick(self, pick: Pick) -> int:
        """
        Registra un nuevo pick.
        Retorna el ID asignado.
        """
        now = datetime.now(tz=timezone.utc).isoformat()
        with self._conn() as conn:
            cursor = conn.execute("""
                INSERT INTO picks (
                    home_team, away_team, competition, match_date, market, selection,
                    opening_odds, model_probability, fair_implied_prob, edge, expected_value,
                    model_confidence, stake_pct, stake_amount, bankroll_before,
                    status, created_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """, (
                pick.home_team, pick.away_team, pick.competition, pick.match_date,
                pick.market, pick.selection,
                pick.opening_odds, pick.model_probability, pick.fair_implied_prob,
                pick.edge, pick.expected_value, pick.model_confidence,
                pick.stake_pct, pick.stake_amount, pick.bankroll_before,
                pick.status, now,
            ))
            pick_id = cursor.lastrowid
        logger.info(
            "Pick #%d registered: %s vs %s | %s @ %.2f | edge=%.1f%% | stake=$%.2f",
            pick_id, pick.home_team, pick.away_team,
            pick.selection, pick.opening_odds, pick.edge * 100, pick.stake_amount,
        )
        return pick_id

    def settle_pick(
        self,
        pick_id: int,
        actual_result: str,       # "1", "X", "2"
        closing_odds: float | None = None,
    ) -> Pick | None:
        """
        Liquida un pick con el resultado real.

        Args:
            pick_id: ID del pick.
            actual_result: Resultado del partido: "1", "X", "2".
            closing_odds: Odds de cierre del mercado (para CLV).

        Returns:
            Pick actualizado, o None si no se encontró.
        """
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM picks WHERE id = ?", (pick_id,)
            ).fetchone()
            if not row:
                logger.error("Pick #%d not found", pick_id)
                return None
            if row["status"] != "pending":
                logger.warning("Pick #%d already settled: %s", pick_id, row["status"])
                return None

            result_map = {"home_win": "1", "draw": "X", "away_win": "2"}
            won = actual_result == result_map.get(row["market"], "")
            status = "won" if won else "lost"

            stake = float(row["stake_amount"])
            odds = float(row["opening_odds"])
            pnl = round(stake * (odds - 1), 2) if won else round(-stake, 2)
            bankroll_after = round(float(row["bankroll_before"]) + pnl, 2)

            clv: float | None = None
            if closing_odds and closing_odds > 1.01:
                clv = round((odds / closing_odds) - 1.0, 6)

            now = datetime.now(tz=timezone.utc).isoformat()
            conn.execute("""
                UPDATE picks SET
                    status = ?, actual_result = ?, closing_odds = ?, clv = ?,
                    profit_loss = ?, bankroll_after = ?, settled_at = ?
                WHERE id = ?
            """, (status, actual_result, closing_odds, clv, pnl, bankroll_after, now, pick_id))

        emoji = "✅" if won else "❌"
        logger.info(
            "%s Pick #%d settled: %s | P&L=$%.2f | CLV=%s",
            emoji, pick_id, status.upper(), pnl,
            f"{clv:+.1%}" if clv is not None else "N/A",
        )
        return self.get_pick(pick_id)

    def get_pick(self, pick_id: int) -> Pick | None:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM picks WHERE id = ?", (pick_id,)).fetchone()
        if not row:
            return None
        return self._row_to_pick(row)

    def pending_picks(self) -> list[Pick]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM picks WHERE status = 'pending' ORDER BY created_at ASC"
            ).fetchall()
        return [self._row_to_pick(r) for r in rows]

    def all_picks(self) -> list[Pick]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM picks ORDER BY created_at DESC").fetchall()
        return [self._row_to_pick(r) for r in rows]

    def performance_summary(self) -> PerformanceSummary:
        """Calcula métricas de performance sobre todos los picks liquidados."""
        settled = [p for p in self.all_picks() if p.status in ("won", "lost")]
        pending = [p for p in self.all_picks() if p.status == "pending"]

        # Bankroll actual
        if settled:
            last = sorted(settled, key=lambda p: p.settled_at or "")[-1]
            current_bankroll = last.bankroll_after or self._initial_bankroll
        else:
            current_bankroll = self._initial_bankroll

        if not settled:
            return PerformanceSummary(
                n_picks=len(pending) + len(settled),
                n_settled=0, n_pending=len(pending),
                roi=0.0, win_rate=0.0, mean_clv=None, clv_beat_rate=None,
                max_drawdown=0.0, profit_factor=0.0,
                total_staked=0.0, total_pnl=0.0,
                current_bankroll=current_bankroll,
            )

        profits = np.array([p.profit_loss for p in settled], dtype=float)
        stakes = np.array([p.stake_amount for p in settled], dtype=float)
        wins = np.array([p.status == "won" for p in settled])

        roi_metrics = compute_roi(profits, stakes)
        dd = compute_drawdown(profits, self._initial_bankroll)
        pf = compute_profit_factor(profits)

        # CLV
        clv_vals = [p.clv for p in settled if p.clv is not None]
        mean_clv = float(np.mean(clv_vals)) if clv_vals else None
        clv_beat = float(np.mean([c > 0 for c in clv_vals])) if clv_vals else None

        return PerformanceSummary(
            n_picks=len(settled) + len(pending),
            n_settled=len(settled),
            n_pending=len(pending),
            roi=roi_metrics.roi,
            win_rate=float(np.mean(wins)),
            mean_clv=mean_clv,
            clv_beat_rate=clv_beat,
            max_drawdown=dd.max_drawdown,
            profit_factor=pf,
            total_staked=roi_metrics.total_staked,
            total_pnl=roi_metrics.total_profit,
            current_bankroll=current_bankroll,
        )

    @staticmethod
    def _row_to_pick(row: sqlite3.Row) -> Pick:
        return Pick(
            id=row["id"],
            home_team=row["home_team"],
            away_team=row["away_team"],
            competition=row["competition"],
            match_date=row["match_date"],
            market=row["market"],
            selection=row["selection"],
            opening_odds=row["opening_odds"],
            model_probability=row["model_probability"],
            fair_implied_prob=row["fair_implied_prob"],
            edge=row["edge"],
            expected_value=row["expected_value"],
            model_confidence=row["model_confidence"],
            stake_pct=row["stake_pct"],
            stake_amount=row["stake_amount"],
            bankroll_before=row["bankroll_before"],
            status=row["status"],
            closing_odds=row["closing_odds"],
            clv=row["clv"],
            profit_loss=row["profit_loss"],
            bankroll_after=row["bankroll_after"],
            actual_result=row["actual_result"],
            created_at=row["created_at"] or "",
            settled_at=row["settled_at"] or "",
        )


# ─────────────────────────────────────────────────────────────────────────────
# Settlement Engine
# ─────────────────────────────────────────────────────────────────────────────

class ResultSettlementEngine:
    """
    Liquida apuestas pendientes consultando resultados reales de API-Football.
    """

    def __init__(
        self,
        paper_engine: PaperTradingEngine,
        api_football_key: str = "",
    ) -> None:
        self._paper = paper_engine
        self._api_key = api_football_key

    def settle_finished_matches(self) -> list[dict]:
        """
        Busca picks pendientes, obtiene resultados y los liquida.

        Returns:
            Lista de dicts con {pick_id, result, pnl, clv}.
        """
        pending = self._paper.pending_picks()
        if not pending:
            logger.info("No pending picks to settle")
            return []

        results = []
        for pick in pending:
            result = self._fetch_result(pick)
            if result is None:
                logger.info("Pick #%d: result not available yet (%s vs %s)", 
                           pick.id, pick.home_team, pick.away_team)
                continue

            actual_result, closing_odds = result
            settled = self._paper.settle_pick(pick.id, actual_result, closing_odds)
            if settled:
                results.append({
                    "pick_id": pick.id,
                    "match": f"{pick.home_team} vs {pick.away_team}",
                    "market": pick.market,
                    "result": settled.status,
                    "pnl": settled.profit_loss,
                    "clv": settled.clv,
                })

        logger.info("Settled %d picks", len(results))
        return results

    def _fetch_result(self, pick: Pick) -> tuple[str, float | None] | None:
        """
        Obtiene el resultado real de un partido.
        Retorna (result_code, closing_odds) o None si el partido no terminó.
        """
        if not self._api_key:
            logger.warning("No API-Football key configured — cannot auto-settle")
            return None

        try:
            from .data_collector import APIFootballClient, DataCollectorConfig, LEAGUE_IDS
            client = APIFootballClient(DataCollectorConfig(api_football_key=self._api_key))
            league_id = LEAGUE_IDS.get(pick.competition, 140)

            home_id = client.find_team_id(pick.home_team, league_id)
            away_id = client.find_team_id(pick.away_team, league_id)
            if not home_id or not away_id:
                return None

            data = client._get("fixtures", {
                "home": home_id, "away": away_id,
                "season": 2024, "status": "FT"
            })
            if not data or not data.get("response"):
                return None

            fixture = data["response"][0]
            goals = fixture.get("goals", {})
            home_goals = goals.get("home", 0) or 0
            away_goals = goals.get("away", 0) or 0

            if home_goals > away_goals:
                result_code = "1"
            elif home_goals == away_goals:
                result_code = "X"
            else:
                result_code = "2"

            return result_code, None  # closing_odds disponible solo con Odds API

        except Exception as exc:
            logger.error("Settlement fetch failed for pick #%d: %s", pick.id, exc)
            return None

    def manual_settle(
        self,
        pick_id: int,
        result: str,
        closing_odds: float | None = None,
    ) -> dict:
        """
        Liquidación manual para casos sin API.
        result: "1", "X", "2"
        """
        settled = self._paper.settle_pick(pick_id, result, closing_odds)
        if not settled:
            return {"error": f"Pick #{pick_id} not found or already settled"}
        return {
            "pick_id": pick_id,
            "status": settled.status,
            "pnl": settled.profit_loss,
            "clv": settled.clv,
            "bankroll_after": settled.bankroll_after,
        }
