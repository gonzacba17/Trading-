"""
Tracking — CLV, ROI, hit rate, drawdown.

La métrica principal es CLV (Closing Line Value).
CLV positivo consistente = edge real demostrado, independientemente
de los resultados a corto plazo.

Arquitectura:
  - SQLite local para simplicidad en MVP.
  - Migrar a PostgreSQL en producción.
  - Sin LLM. Solo matemática y SQL.
"""

from __future__ import annotations

import sqlite3
import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Optional
from pathlib import Path

from .risk_engine import clv as compute_clv

logger = logging.getLogger(__name__)

DB_PATH = Path("sports_betting_tracker.db")


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Crea las tablas si no existen."""
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS bets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                match TEXT NOT NULL,
                competition TEXT NOT NULL,
                match_date TEXT NOT NULL,
                outcome TEXT NOT NULL,
                opening_odds REAL NOT NULL,
                closing_odds REAL,
                model_probability REAL NOT NULL,
                fair_implied_prob REAL NOT NULL,
                edge REAL NOT NULL,
                expected_value REAL NOT NULL,
                stake_pct REAL NOT NULL,
                stake_amount REAL NOT NULL,
                bookmaker TEXT,
                result TEXT,                  -- "win", "loss", "push", "pending"
                profit_loss REAL,
                clv REAL,
                created_at TEXT NOT NULL,
                settled_at TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                match TEXT NOT NULL,
                competition TEXT NOT NULL,
                match_date TEXT NOT NULL,
                action TEXT NOT NULL,         -- "Bet", "Skip", "Wait"
                model_probability REAL,
                fair_implied_prob REAL,
                edge REAL,
                model_confidence REAL,
                skip_reason TEXT,
                created_at TEXT NOT NULL
            )
        """)


@dataclass
class BetRecord:
    """Registro de una apuesta ejecutada."""
    match: str
    competition: str
    match_date: str
    outcome: str            # "home_win", "draw", "away_win"
    opening_odds: float     # Odds a las que apostamos
    model_probability: float
    fair_implied_prob: float
    edge: float
    expected_value: float
    stake_pct: float
    stake_amount: float
    bookmaker: str = ""
    closing_odds: Optional[float] = None


class BettingTracker:
    """
    Tracker de apuestas y métricas de performance.

    CLV es la métrica principal:
    - CLV > 0% consistentemente: el edge es real
    - CLV < 0% consistentemente: el modelo falla o las líneas son eficientes
    - Los resultados W/L son demasiado ruidosos a corto plazo (varianza alta)

    Regla de thumb: necesitas ~500 apuestas para que los resultados
    sean estadísticamente significativos. CLV da señal mucho antes.
    """

    def __init__(self):
        init_db()

    def record_bet(self, bet: BetRecord) -> int:
        """Registra una apuesta. Retorna el ID."""
        clv_value = None
        if bet.closing_odds is not None:
            try:
                clv_value = compute_clv(bet.opening_odds, bet.closing_odds)
            except Exception as e:
                logger.warning("CLV calculation failed: %s", e)

        with get_connection() as conn:
            cursor = conn.execute("""
                INSERT INTO bets (
                    match, competition, match_date, outcome,
                    opening_odds, closing_odds, model_probability, fair_implied_prob,
                    edge, expected_value, stake_pct, stake_amount, bookmaker,
                    result, clv, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?)
            """, (
                bet.match, bet.competition, bet.match_date, bet.outcome,
                bet.opening_odds, bet.closing_odds,
                bet.model_probability, bet.fair_implied_prob,
                bet.edge, bet.expected_value,
                bet.stake_pct, bet.stake_amount, bet.bookmaker,
                clv_value,
                datetime.utcnow().isoformat(),
            ))
            return cursor.lastrowid

    def settle_bet(self, bet_id: int, result: str, closing_odds: Optional[float] = None) -> None:
        """
        Liquida una apuesta con su resultado.

        Args:
            bet_id: ID de la apuesta.
            result: "win", "loss", "push".
            closing_odds: Odds de cierre para calcular CLV si no se registraron antes.
        """
        with get_connection() as conn:
            row = conn.execute("SELECT * FROM bets WHERE id = ?", (bet_id,)).fetchone()
            if not row:
                raise ValueError(f"Bet ID {bet_id} no encontrado")

            stake = row["stake_amount"]
            opening_odds = row["opening_odds"]

            if result == "win":
                profit_loss = stake * (opening_odds - 1)
            elif result == "loss":
                profit_loss = -stake
            elif result == "push":
                profit_loss = 0.0
            else:
                raise ValueError(f"Resultado inválido: {result}")

            clv_value = row["clv"]
            if closing_odds and clv_value is None:
                try:
                    clv_value = compute_clv(opening_odds, closing_odds)
                except Exception:
                    pass

            conn.execute("""
                UPDATE bets SET result = ?, profit_loss = ?, clv = ?,
                closing_odds = COALESCE(?, closing_odds), settled_at = ?
                WHERE id = ?
            """, (result, profit_loss, clv_value, closing_odds, datetime.utcnow().isoformat(), bet_id))

    def record_analysis(
        self,
        match: str,
        competition: str,
        match_date: str,
        action: str,
        model_probability: Optional[float] = None,
        fair_implied_prob: Optional[float] = None,
        edge: Optional[float] = None,
        model_confidence: Optional[float] = None,
        skip_reason: Optional[str] = None,
    ) -> None:
        """Registra cada análisis, independientemente de si se apuesta o no."""
        with get_connection() as conn:
            conn.execute("""
                INSERT INTO analyses (
                    match, competition, match_date, action,
                    model_probability, fair_implied_prob, edge,
                    model_confidence, skip_reason, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                match, competition, match_date, action,
                model_probability, fair_implied_prob, edge,
                model_confidence, skip_reason,
                datetime.utcnow().isoformat(),
            ))

    def get_summary(self) -> dict:
        """Calcula métricas de performance."""
        with get_connection() as conn:
            settled = conn.execute(
                "SELECT * FROM bets WHERE result != 'pending'"
            ).fetchall()

            if not settled:
                return {"message": "No settled bets yet"}

            total_bets = len(settled)
            wins = sum(1 for b in settled if b["result"] == "win")
            total_staked = sum(b["stake_amount"] for b in settled)
            total_pl = sum(b["profit_loss"] for b in settled if b["profit_loss"] is not None)

            # CLV stats
            clv_bets = [b["clv"] for b in settled if b["clv"] is not None]
            avg_clv = sum(clv_bets) / len(clv_bets) if clv_bets else None

            # Running bankroll para drawdown
            pl_series = [b["profit_loss"] for b in settled if b["profit_loss"] is not None]
            max_drawdown = self._compute_max_drawdown(pl_series)

            return {
                "total_bets": total_bets,
                "win_rate": round(wins / total_bets, 4) if total_bets > 0 else 0,
                "total_staked": round(total_staked, 2),
                "total_profit_loss": round(total_pl, 2),
                "roi_pct": round(total_pl / total_staked * 100, 2) if total_staked > 0 else 0,
                "avg_clv_pct": round(avg_clv * 100, 2) if avg_clv is not None else None,
                "clv_positive_rate": round(
                    sum(1 for c in clv_bets if c > 0) / len(clv_bets), 4
                ) if clv_bets else None,
                "max_drawdown_pct": round(max_drawdown * 100, 2),
                "bets_with_clv": len(clv_bets),
                "note": (
                    "CLV is the primary metric. "
                    "Positive avg CLV = real edge. "
                    f"Need 500+ bets for statistical significance (currently {total_bets})."
                ),
            }

    @staticmethod
    def _compute_max_drawdown(pl_series: list[float]) -> float:
        """Calcula el drawdown máximo de la serie P&L."""
        if not pl_series:
            return 0.0
        peak = 0.0
        max_dd = 0.0
        running = 0.0
        for pl in pl_series:
            running += pl
            if running > peak:
                peak = running
            dd = (peak - running) / max(abs(peak), 1)
            if dd > max_dd:
                max_dd = dd
        return max_dd
