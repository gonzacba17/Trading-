"""
test_market_analysis.py — Tests para eficiencia de mercado.
"""

import pandas as pd
import pytest
from sports_betting.market_analysis import MarketAnalyzer

def test_steam_move_detection():
    analyzer = MarketAnalyzer(steam_threshold=-0.05)
    
    # Cuota bajó de 2.0 a 1.8 (-10%)
    report = analyzer.analyze_line_movement(opening_odds=2.0, current_odds=1.8, closing_odds=1.8)
    
    assert report.movement_pct == pytest.approx(-0.10)
    assert report.is_steam_move is True
    assert report.is_reverse_line_movement is False

def test_reverse_line_movement_detection():
    analyzer = MarketAnalyzer()
    
    # Cuota subió de 2.0 a 2.10 (+5%), a pesar de que el 70% del público apostó a esta cuota.
    report = analyzer.analyze_line_movement(
        opening_odds=2.0, 
        current_odds=2.10, 
        public_betting_pct=0.70
    )
    
    assert report.movement_pct == pytest.approx(0.05)
    assert report.is_steam_move is False
    assert report.is_reverse_line_movement is True

def test_closing_line_efficiency():
    analyzer = MarketAnalyzer()
    
    # Simular mercado eficiente (10 muestras mínimo para Brier)
    df = pd.DataFrame([
        {"closing_home_odds": 2.0, "result": "1"}, 
        {"closing_home_odds": 4.0, "result": "2"}, 
        {"closing_home_odds": 1.25, "result": "1"},
        {"closing_home_odds": 10.0, "result": "1"},
        {"closing_home_odds": 2.0, "result": "X"},
        {"closing_home_odds": 3.0, "result": "1"},
        {"closing_home_odds": 1.5, "result": "1"},
        {"closing_home_odds": 5.0, "result": "2"},
        {"closing_home_odds": 2.5, "result": "X"},
        {"closing_home_odds": 1.1, "result": "1"},
    ])
    
    efficiency = analyzer.closing_line_efficiency(df)
    
    assert efficiency["samples"] == 10
    assert efficiency["market_brier_score"] > 0
    assert "market_blind_roi" in efficiency
