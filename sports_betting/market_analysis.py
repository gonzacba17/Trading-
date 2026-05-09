"""
market_analysis.py — Análisis de eficiencia del mercado y anomalías.

Detecta Steam Moves, Reverse Line Movement (RLM) y analiza la
eficiencia del Closing Line.

Python 3.12 | pandas | numpy | sin LLM
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LineMovementReport:
    opening_odds: float
    current_odds: float
    closing_odds: float | None
    
    movement_pct: float
    is_steam_move: bool
    is_reverse_line_movement: bool
    
    implied_prob_open: float
    implied_prob_current: float


class MarketAnalyzer:
    """
    Analiza el comportamiento de las cuotas a lo largo del tiempo.
    """

    def __init__(self, steam_threshold: float = -0.05, overround_limit: float = 0.10):
        # Un movimiento de -5% en las cuotas se considera Steam
        self.steam_threshold = steam_threshold
        self.overround_limit = overround_limit

    def analyze_line_movement(
        self,
        opening_odds: float,
        current_odds: float,
        closing_odds: float | None = None,
        public_betting_pct: float | None = None,
    ) -> LineMovementReport:
        """
        Analiza el movimiento de una cuota específica.
        
        Si public_betting_pct está disponible (porcentaje de apuestas del público a esta cuota),
        se puede detectar Reverse Line Movement (RLM). RLM ocurre cuando la mayoría
        del público apuesta por A, pero las cuotas de A suben (o las de B bajan),
        indicando que el "dinero sharp" (inteligente) está yendo al lado contrario.
        """
        if opening_odds <= 1.0 or current_odds <= 1.0:
            return LineMovementReport(opening_odds, current_odds, closing_odds, 0.0, False, False, 0.0, 0.0)

        implied_open = 1.0 / opening_odds
        implied_curr = 1.0 / current_odds
        
        movement_pct = (current_odds / opening_odds) - 1.0
        
        is_steam = movement_pct <= self.steam_threshold
        
        # RLM detection: Si el público está apostando fuertemente (>60%) a este lado,
        # pero las cuotas se hacen PEORES (suben, movement_pct > 0), significa que 
        # el dinero grande está yendo al otro lado.
        is_rlm = False
        if public_betting_pct is not None:
            if public_betting_pct > 0.60 and movement_pct > 0.02:
                is_rlm = True
                
        return LineMovementReport(
            opening_odds=opening_odds,
            current_odds=current_odds,
            closing_odds=closing_odds,
            movement_pct=movement_pct,
            is_steam_move=is_steam,
            is_reverse_line_movement=is_rlm,
            implied_prob_open=implied_open,
            implied_prob_current=implied_curr,
        )

    def closing_line_efficiency(self, df: pd.DataFrame, market_col: str = "closing_home_odds", result_col: str = "result", target_result: str = "1") -> dict[str, float]:
        """
        Evalúa qué tan eficiente es el mercado de cierre.
        Calcula el Brier Score del mercado asumiendo que Closing Odds = Probabilidad real.
        """
        mask = df[market_col].notna() & (df[market_col] > 1.0)
        valid = df[mask]
        
        if len(valid) == 0:
            return {"market_brier_score": 0.0, "market_roi": 0.0}
            
        market_probs = 1.0 / valid[market_col].astype(float)
        outcomes = (valid[result_col] == target_result).astype(float)
        
        from .metrics import compute_brier_score, compute_roi
        
        brier = compute_brier_score(market_probs.to_numpy(), outcomes.to_numpy()).brier_score
        
        # Mercado puro (apostar todo a la cuota de cierre)
        profits = np.where(outcomes.to_numpy() == 1.0, valid[market_col].to_numpy() - 1.0, -1.0)
        stakes = np.ones(len(profits))
        roi_market = compute_roi(profits, stakes).roi
        
        return {
            "market_brier_score": float(brier),
            "market_blind_roi": float(roi_market),
            "samples": float(len(valid))
        }
