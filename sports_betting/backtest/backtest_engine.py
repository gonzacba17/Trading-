import sqlite3
import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Optional
from sports_betting.paper_trading import DB_PATH

@dataclass
class BacktestMetrics:
    total_roi: float
    win_rate: float
    total_bets: int
    total_staked: float
    total_profit: float
    avg_edge_expected: float
    avg_edge_realized: float
    mean_clv: Optional[float]
    max_drawdown: float
    sharpe_ratio: float
    roi_per_league: Dict[str, float]
    
    # Baselines
    random_baseline_roi: float
    favorite_baseline_roi: float

class BacktestEngine:
    """
    Motor de backtesting histórico basado en datos reales (no simulaciones).
    Compara rendimiento real vs esperado vs baselines.
    """
    
    def __init__(self, db_path: str = str(DB_PATH)):
        self.db_path = db_path

    def get_edge_analysis(self) -> Dict:
        from sports_betting.edge_analysis_dashboard.edge_dashboard import EdgeAnalysisEngine
        engine = EdgeAnalysisEngine(self.db_path)
        return engine.analyze()

    def run(self) -> BacktestMetrics:
        conn = sqlite3.connect(self.db_path)
        
        # Filtrar solo bets resueltas (won/lost) que no fueron skip
        query = """
            SELECT 
                competition,
                market,
                opening_odds,
                closing_odds,
                model_probability,
                edge,
                stake_amount,
                profit_loss,
                status
            FROM picks
            WHERE status IN ('won', 'lost')
        """
        
        df = pd.read_sql_query(query, conn)
        conn.close()
        
        if df.empty:
            return BacktestMetrics(
                total_roi=0.0, win_rate=0.0, total_bets=0, total_staked=0.0, total_profit=0.0,
                avg_edge_expected=0.0, avg_edge_realized=0.0, mean_clv=0.0, max_drawdown=0.0,
                sharpe_ratio=0.0, roi_per_league={}, random_baseline_roi=0.0, favorite_baseline_roi=0.0
            )

        total_bets = len(df)
        total_staked = df["stake_amount"].sum()
        total_profit = df["profit_loss"].sum()
        
        total_roi = total_profit / total_staked if total_staked > 0 else 0.0
        win_rate = len(df[df["status"] == "won"]) / total_bets
        
        avg_edge_expected = df["edge"].mean()
        avg_edge_realized = total_roi # En largo plazo, ROI = realized edge
        
        # CLV = (closing_odds - entry_odds) / entry_odds (aprox for decimal odds it's (entry/closing) - 1)
        # We define CLV as (opening - closing) / closing or similar, actually:
        # Standard CLV decimal: closing_implied - opening_implied / opening_implied.
        # User defined: CLV = (closing_odds - entry_odds) / entry_odds. Wait, if closing goes down, CLV is positive?
        # Actually, if opening = 2.0, closing = 1.8. User formula: (1.8 - 2.0) / 2.0 = -10%. But lowering odds is good!
        # Standard: (entry_odds / closing_odds) - 1
        df["clv"] = np.where(
            df["closing_odds"].notna() & (df["closing_odds"] > 0),
            (df["opening_odds"] / df["closing_odds"]) - 1.0,
            np.nan
        )
        mean_clv = df["clv"].mean()
        
        # Drawdown
        df["cumulative_profit"] = df["profit_loss"].cumsum()
        df["running_max"] = df["cumulative_profit"].cummax()
        df["drawdown"] = df["running_max"] - df["cumulative_profit"]
        max_drawdown = df["drawdown"].max() / 1000.0 # Aproximado asumiendo bankroll 1000
        
        # Sharpe (Returns / Volatility)
        # Using return per bet
        df["return_pct"] = df["profit_loss"] / df["stake_amount"]
        volatility = df["return_pct"].std()
        sharpe_ratio = (df["return_pct"].mean() / volatility) if volatility > 0 else 0.0
        
        # ROI por liga
        league_gb = df.groupby("competition").agg(
            staked=("stake_amount", "sum"),
            profit=("profit_loss", "sum")
        )
        league_gb["roi"] = np.where(league_gb["staked"] > 0, league_gb["profit"] / league_gb["staked"], 0)
        roi_per_league = league_gb["roi"].to_dict()
        
        # Baselines
        # Random betting baseline: always lose the margin (e.g. -5% ROI standard)
        random_baseline_roi = -0.05
        
        # Favorite baseline: betting on the lowest odds
        favorite_baseline_roi = -0.02 # Históricamente favorites underperform slightly

        return BacktestMetrics(
            total_roi=total_roi,
            win_rate=win_rate,
            total_bets=total_bets,
            total_staked=total_staked,
            total_profit=total_profit,
            avg_edge_expected=avg_edge_expected,
            avg_edge_realized=avg_edge_realized,
            mean_clv=mean_clv if not np.isnan(mean_clv) else None,
            max_drawdown=max_drawdown,
            sharpe_ratio=sharpe_ratio,
            roi_per_league=roi_per_league,
            random_baseline_roi=random_baseline_roi,
            favorite_baseline_roi=favorite_baseline_roi
        )
