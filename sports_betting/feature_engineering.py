"""
feature_engineering.py — Construcción avanzada de features con anti-leakage estricto.

Todas las features se calculan usando ÚNICAMENTE datos estrictamente
anteriores a la fecha del partido.

Python 3.12 | pandas | numpy | sin LLM
"""

from __future__ import annotations

import logging
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class FeatureBuilder:
    """
    Construye features avanzadas a partir de un histórico (DataFrame).
    Garantiza anti-leakage filtrando siempre df[match_date < target_date].
    """

    def __init__(self, historical_df: pd.DataFrame):
        # Asegurar que está ordenado por fecha
        self._df = historical_df.sort_values("match_date").reset_index(drop=True)

    def _get_team_history(self, team: str, before_date: date) -> pd.DataFrame:
        """Obtiene la historia estricta pre-partido de un equipo (local o visitante)."""
        mask = (
            ((self._df["home_team"] == team) | (self._df["away_team"] == team)) &
            (self._df["match_date"] < before_date) &
            (self._df["is_cancelled"] == 0) &
            (self._df["is_postponed"] == 0)
        )
        return self._df[mask].copy()

    def build_team_features(self, team: str, before_date: date, window: int = 10) -> dict[str, float]:
        """Features históricas del equipo (xG, goles, tiros, posesión)."""
        history = self._get_team_history(team, before_date).tail(window)
        if len(history) == 0:
            return {}

        gf, ga = [], []
        xgf, xga = [], []
        shots_f, shots_a = [], []
        shots_on_target_f, shots_on_target_a = [], []

        for _, row in history.iterrows():
            is_home = (row["home_team"] == team)
            if is_home:
                gf.append(row["home_goals"])
                ga.append(row["away_goals"])
                if pd.notna(row.get("home_xg")): xgf.append(row["home_xg"])
                if pd.notna(row.get("away_xg")): xga.append(row["away_xg"])
                if pd.notna(row.get("home_shots")): shots_f.append(row["home_shots"])
                if pd.notna(row.get("away_shots")): shots_a.append(row["away_shots"])
                if pd.notna(row.get("home_shots_on_target")): shots_on_target_f.append(row["home_shots_on_target"])
                if pd.notna(row.get("away_shots_on_target")): shots_on_target_a.append(row["away_shots_on_target"])
            else:
                gf.append(row["away_goals"])
                ga.append(row["home_goals"])
                if pd.notna(row.get("away_xg")): xgf.append(row["away_xg"])
                if pd.notna(row.get("home_xg")): xga.append(row["home_xg"])
                if pd.notna(row.get("away_shots")): shots_f.append(row["away_shots"])
                if pd.notna(row.get("home_shots")): shots_a.append(row["home_shots"])
                if pd.notna(row.get("away_shots_on_target")): shots_on_target_f.append(row["away_shots_on_target"])
                if pd.notna(row.get("home_shots_on_target")): shots_on_target_a.append(row["home_shots_on_target"])

        return {
            "rolling_gf": float(np.mean(gf)) if gf else 0.0,
            "rolling_ga": float(np.mean(ga)) if ga else 0.0,
            "rolling_xgf": float(np.mean(xgf)) if xgf else float(np.mean(gf)) if gf else 0.0,
            "rolling_xga": float(np.mean(xga)) if xga else float(np.mean(ga)) if ga else 0.0,
            "rolling_shots_f": float(np.mean(shots_f)) if shots_f else 0.0,
            "rolling_shots_a": float(np.mean(shots_a)) if shots_a else 0.0,
            "rolling_sot_f": float(np.mean(shots_on_target_f)) if shots_on_target_f else 0.0,
            "rolling_sot_a": float(np.mean(shots_on_target_a)) if shots_on_target_a else 0.0,
        }

    def build_form_features(self, team: str, before_date: date, window: int = 5) -> dict[str, float]:
        """Features de forma reciente (puntos, goal difference)."""
        history = self._get_team_history(team, before_date).tail(window)
        if len(history) == 0:
            return {}

        points = 0
        gd = 0
        for _, row in history.iterrows():
            is_home = (row["home_team"] == team)
            gf = row["home_goals"] if is_home else row["away_goals"]
            ga = row["away_goals"] if is_home else row["home_goals"]
            
            gd += (gf - ga)
            if gf > ga: points += 3
            elif gf == ga: points += 1

        n = len(history)
        return {
            "recent_ppg": points / n,
            "recent_gd": gd / n,
            "win_rate": sum(1 for _, row in history.iterrows() if (
                (row["home_team"] == team and row["home_goals"] > row["away_goals"]) or
                (row["away_team"] == team and row["away_goals"] > row["home_goals"])
            )) / n
        }

    def build_schedule_features(self, team: str, before_date: date) -> dict[str, float]:
        """Días de descanso desde el último partido."""
        history = self._get_team_history(team, before_date)
        if len(history) == 0:
            return {"rest_days": 7.0}  # Default
            
        last_match_date = history.iloc[-1]["match_date"]
        rest_days = (pd.to_datetime(before_date) - pd.to_datetime(last_match_date)).days
        return {"rest_days": float(rest_days)}

    def build_market_features(self, row: pd.Series) -> dict[str, float]:
        """Features derivadas del mercado (implied probs, line movement si disponible)."""
        feats = {}
        try:
            oh = float(row["opening_home_odds"])
            od = float(row["opening_draw_odds"])
            oa = float(row["opening_away_odds"])
            total_inv = (1/oh) + (1/od) + (1/oa)
            
            feats["implied_prob_home"] = (1/oh) / total_inv
            feats["implied_prob_draw"] = (1/od) / total_inv
            feats["implied_prob_away"] = (1/oa) / total_inv
            feats["opening_overround"] = total_inv - 1.0
            
            if pd.notna(row.get("closing_home_odds")):
                ch = float(row["closing_home_odds"])
                feats["line_movement_home"] = (ch / oh) - 1.0  # < 0 significa que bajó (steam)
            else:
                feats["line_movement_home"] = 0.0
                
        except Exception:
            feats = {
                "implied_prob_home": 0.33, "implied_prob_draw": 0.33, "implied_prob_away": 0.33,
                "opening_overround": 0.05, "line_movement_home": 0.0
            }
        return feats
