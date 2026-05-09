import sqlite3
import pandas as pd
import numpy as np
from typing import Dict, Any, List
from enum import Enum
from sports_betting.paper_trading import DB_PATH

class SystemRegime(Enum):
    STABLE = "STABLE"
    VOLATILE = "VOLATILE"
    DEGRADED = "DEGRADED"

class SystemRecommendation(Enum):
    CONTINUE = "CONTINUE"
    REDUCE_STAKE = "REDUCE_STAKE"
    STOP = "STOP"

class EdgeAnalysisEngine:
    """
    Analiza la calidad real del modelo utilizando datos de papel o reales.
    Responde a la pregunta: ¿Debo seguir confiando en este sistema hoy?
    """

    def __init__(self, db_path: str = str(DB_PATH)):
        self.db_path = db_path

    def _load_data(self) -> pd.DataFrame:
        conn = sqlite3.connect(self.db_path)
        query = """
            SELECT 
                competition,
                market,
                opening_odds,
                closing_odds,
                model_probability,
                edge,
                expected_value,
                model_confidence,
                stake_amount,
                profit_loss,
                status
            FROM picks
            WHERE status IN ('won', 'lost')
            ORDER BY id ASC
        """
        df = pd.read_sql_query(query, conn)
        conn.close()
        
        if not df.empty:
            # Calcular CLV = (opening / closing) - 1  (Standard decimal assumption)
            df["clv"] = np.where(
                df["closing_odds"].notna() & (df["closing_odds"] > 0),
                (df["opening_odds"] / df["closing_odds"]) - 1.0,
                np.nan
            )
            # Retorno por apuesta individual
            df["return_pct"] = np.where(df["stake_amount"] > 0, df["profit_loss"] / df["stake_amount"], 0.0)
            df["is_win"] = (df["status"] == "won").astype(int)
            
            # Cumulative
            df["cum_profit"] = df["profit_loss"].cumsum()
            df["cum_staked"] = df["stake_amount"].cumsum()
            df["running_max"] = df["cum_profit"].cummax()
            df["drawdown"] = df["running_max"] - df["cum_profit"]
        
        return df

    def analyze(self) -> Dict[str, Any]:
        df = self._load_data()
        
        if df.empty:
            return self._empty_response()
            
        # A. Métricas Globales
        total_staked = df["stake_amount"].sum()
        total_profit = df["profit_loss"].sum()
        total_roi = total_profit / total_staked if total_staked > 0 else 0.0
        win_rate = df["is_win"].mean()
        
        volatility = df["return_pct"].std()
        sharpe = (df["return_pct"].mean() / volatility) if volatility > 0 else 0.0
        
        max_drawdown = df["drawdown"].max() / 1000.0 # Aproximado respecto bankroll inicial
        avg_stake_yield = df["profit_loss"].mean()
        
        # B. Segmentación de edge
        segment_report = {
            "by_league": self._segment_by_column(df, "competition"),
            "by_odds": self._segment_by_odds(df),
            "by_confidence": self._segment_by_confidence(df)
        }
        
        # C. EV vs Reality Analysis
        ev_vs_reality = self._analyze_ev_vs_reality(df)
        
        # D. Edge Stability (Rolling)
        df["rolling_roi_50"] = df["profit_loss"].rolling(50, min_periods=10).sum() / df["stake_amount"].rolling(50, min_periods=10).sum()
        df["rolling_roi_100"] = df["profit_loss"].rolling(100, min_periods=20).sum() / df["stake_amount"].rolling(100, min_periods=20).sum()
        df["rolling_clv"] = df["clv"].rolling(50, min_periods=10).mean()
        
        last_roi_50 = df["rolling_roi_50"].iloc[-1] if not pd.isna(df["rolling_roi_50"].iloc[-1]) else total_roi
        last_clv = df["rolling_clv"].iloc[-1] if not pd.isna(df["rolling_clv"].iloc[-1]) else 0.0
        
        # E. Regime Detection
        regime = self._detect_regime(last_roi_50, last_clv, volatility, df["drawdown"].iloc[-1])
        
        # 2. Confidence Decay System
        recommendation, decay_factor = self._calculate_decay(regime, last_roi_50, df["drawdown"].iloc[-1], max_drawdown)

        return {
            "regime": regime.value,
            "recommendation": recommendation.value,
            "confidence_decay_factor": decay_factor,
            "summary_metrics": {
                "total_roi": total_roi,
                "rolling_roi_50": last_roi_50,
                "win_rate_global": win_rate,
                "sharpe_ratio": sharpe,
                "max_drawdown": max_drawdown,
                "avg_stake_yield": avg_stake_yield
            },
            "segment_report": segment_report,
            "ev_vs_reality": ev_vs_reality
        }

    def _segment_by_column(self, df: pd.DataFrame, col: str) -> Dict[str, Dict[str, float]]:
        res = {}
        for val, group in df.groupby(col):
            staked = group["stake_amount"].sum()
            profit = group["profit_loss"].sum()
            res[str(val)] = {
                "bets": len(group),
                "roi": profit / staked if staked > 0 else 0.0,
                "win_rate": group["is_win"].mean(),
                "mean_clv": group["clv"].mean() if "clv" in group else 0.0
            }
        return res

    def _segment_by_odds(self, df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
        bins = [1.0, 1.5, 2.0, 3.0, 100.0]
        labels = ["1.2-1.5", "1.5-2.0", "2.0-3.0", "3.0+"]
        df["odds_bin"] = pd.cut(df["opening_odds"], bins=bins, labels=labels)
        return self._segment_by_column(df, "odds_bin")

    def _segment_by_confidence(self, df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
        bins = [-1.0, 0.5, 0.65, 0.8, 1.1]
        labels = ["0.0-0.5", "0.5-0.65", "0.65-0.8", "0.8+"]
        df["conf_bin"] = pd.cut(df["model_confidence"], bins=bins, labels=labels)
        return self._segment_by_column(df, "conf_bin")

    def _analyze_ev_vs_reality(self, df: pd.DataFrame) -> Dict[str, int]:
        counts = {"EV+/ROI+": 0, "EV+/ROI-": 0, "EV-/ROI+": 0, "EV-/ROI-": 0}
        
        # Analyze in buckets of 20 to determine localized EV vs ROI
        bucket_size = 20
        if len(df) < bucket_size:
            return counts
            
        num_buckets = len(df) // bucket_size
        for i in range(num_buckets):
            chunk = df.iloc[i*bucket_size : (i+1)*bucket_size]
            mean_ev = chunk["expected_value"].mean()
            roi = chunk["profit_loss"].sum() / chunk["stake_amount"].sum() if chunk["stake_amount"].sum() > 0 else 0
            
            if mean_ev > 0 and roi > 0: counts["EV+/ROI+"] += 1
            elif mean_ev > 0 and roi <= 0: counts["EV+/ROI-"] += 1
            elif mean_ev <= 0 and roi > 0: counts["EV-/ROI+"] += 1
            else: counts["EV-/ROI-"] += 1
            
        return counts

    def _detect_regime(self, roi_50: float, clv: float, volatility: float, current_drawdown: float) -> SystemRegime:
        if roi_50 > 0.0 and clv > 0.0 and volatility < 0.5:
            return SystemRegime.STABLE
        elif roi_50 < -0.05 and clv < -0.01:
            return SystemRegime.DEGRADED
        else:
            return SystemRegime.VOLATILE

    def _calculate_decay(self, regime: SystemRegime, roi_50: float, current_drawdown: float, max_drawdown: float) -> tuple[SystemRecommendation, float]:
        if regime == SystemRegime.STABLE:
            return SystemRecommendation.CONTINUE, 1.0
        elif regime == SystemRegime.VOLATILE:
            # Drop confidence slightly
            return SystemRecommendation.REDUCE_STAKE, 0.8
        else:
            # Degraded
            if current_drawdown > (max_drawdown * 0.8) and current_drawdown > 150: # Arbitrary danger zone
                return SystemRecommendation.STOP, 0.3
            return SystemRecommendation.REDUCE_STAKE, 0.5

    def _empty_response(self) -> Dict[str, Any]:
        return {
            "regime": SystemRegime.STABLE.value,
            "recommendation": SystemRecommendation.CONTINUE.value,
            "confidence_decay_factor": 1.0,
            "summary_metrics": {
                "total_roi": 0.0, "rolling_roi_50": 0.0, "win_rate_global": 0.0,
                "sharpe_ratio": 0.0, "max_drawdown": 0.0, "avg_stake_yield": 0.0
            },
            "segment_report": {"by_league": {}, "by_odds": {}, "by_confidence": {}},
            "ev_vs_reality": {}
        }
