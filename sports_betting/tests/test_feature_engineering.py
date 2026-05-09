"""
test_feature_engineering.py — Tests para validación estricta de anti-leakage.
"""

from datetime import date
import pandas as pd
import pytest
from sports_betting.feature_engineering import FeatureBuilder

def make_history_df():
    # Fechas ordenadas
    data = [
        {"match_date": date(2023, 8, 1), "home_team": "A", "away_team": "B", "home_goals": 2, "away_goals": 0, "is_cancelled": 0, "is_postponed": 0, "home_xg": 1.5, "away_xg": 0.5},
        {"match_date": date(2023, 8, 8), "home_team": "C", "away_team": "A", "home_goals": 1, "away_goals": 1, "is_cancelled": 0, "is_postponed": 0, "home_xg": 1.0, "away_xg": 1.2},
        {"match_date": date(2023, 8, 15), "home_team": "A", "away_team": "D", "home_goals": 3, "away_goals": 0, "is_cancelled": 0, "is_postponed": 0, "home_xg": 2.0, "away_xg": 0.1},
    ]
    return pd.DataFrame(data)

def test_anti_leakage_strict_filtering():
    df = make_history_df()
    builder = FeatureBuilder(df)
    
    # Evaluar en fecha 2023-08-10.
    # El partido del 2023-08-15 NO debe incluirse.
    target_date = date(2023, 8, 10)
    
    feats = builder.build_team_features("A", target_date)
    
    # 2 partidos: el del 8-1 y el del 8-8
    # GF: 2 (local) y 1 (visitante) = media 1.5
    # GA: 0 (local) y 1 (visitante) = media 0.5
    assert feats["rolling_gf"] == 1.5
    assert feats["rolling_ga"] == 0.5

def test_form_features():
    df = make_history_df()
    builder = FeatureBuilder(df)
    
    target_date = date(2023, 8, 20) # Después de todos los partidos
    
    feats = builder.build_form_features("A", target_date)
    
    # Resultados de A: Gana (3), Empata (1), Gana (3) -> 7 puntos en 3 partidos
    assert feats["recent_ppg"] == pytest.approx(7 / 3)
    # Goal diff: (2-0) + (1-1) + (3-0) = +5
    assert feats["recent_gd"] == pytest.approx(5 / 3)

def test_market_features():
    df = pd.DataFrame([{
        "match_date": date(2023, 8, 1),
        "opening_home_odds": 2.0,
        "opening_draw_odds": 3.4,
        "opening_away_odds": 3.6,
        "closing_home_odds": 1.8, # Bajó la cuota local
    }])
    builder = FeatureBuilder(df)
    
    feats = builder.build_market_features(df.iloc[0])
    
    # Line movement home = (1.8 / 2.0) - 1.0 = -0.10 (-10%)
    assert feats["line_movement_home"] == pytest.approx(-0.10)
    assert "implied_prob_home" in feats
