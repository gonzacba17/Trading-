"""
plotting.py — Funciones de visualización de métricas.

Genera gráficos de Equity, Drawdown, Calibración y CLV.

Python 3.12 | matplotlib | pandas
"""

from __future__ import annotations

import io
import base64
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


class PerformancePlotter:
    """
    Genera plots estáticos de performance para el Dashboard.
    Retorna strings base64 listos para insertar en HTML o guarda a disco.
    """
    
    def __init__(self, style: str = "dark_background"):
        plt.style.use(style)

    def _fig_to_base64(self, fig: plt.Figure) -> str:
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", dpi=100)
        buf.seek(0)
        img_str = base64.b64encode(buf.read()).decode("utf-8")
        plt.close(fig)
        return img_str

    def plot_equity_curve(self, dates: list[str], bankroll_history: list[float]) -> str:
        """Grafica la curva de crecimiento del bankroll."""
        fig, ax = plt.subplots(figsize=(10, 5))
        
        if not dates or not bankroll_history:
            ax.text(0.5, 0.5, "No Data", ha='center', va='center', size=20)
            return self._fig_to_base64(fig)
            
        x = pd.to_datetime(dates)
        y = np.array(bankroll_history)
        
        # Fill under curve based on profit/loss
        initial = y[0] if len(y) > 0 else 1000
        
        ax.plot(x, y, color="#00ffcc", linewidth=2)
        ax.axhline(y=initial, color="gray", linestyle="--", alpha=0.5)
        
        ax.fill_between(x, initial, y, where=(y >= initial), color="#00ffcc", alpha=0.2)
        ax.fill_between(x, initial, y, where=(y < initial), color="#ff3366", alpha=0.2)
        
        ax.set_title("Equity Curve", fontsize=14, color="white")
        ax.set_ylabel("Bankroll ($)", fontsize=12)
        ax.grid(True, alpha=0.2)
        fig.autofmt_xdate()
        
        return self._fig_to_base64(fig)

    def plot_calibration_curve(self, prob_true: list[float], prob_pred: list[float]) -> str:
        """Grafica Reliability Diagram."""
        fig, ax = plt.subplots(figsize=(6, 6))
        
        ax.plot([0, 1], [0, 1], "k:", label="Perfectly calibrated", color="gray", alpha=0.7)
        
        if prob_true and prob_pred:
            ax.plot(prob_pred, prob_true, "s-", color="#ffcc00", label="Model")
        else:
            ax.text(0.5, 0.5, "No Data", ha='center', va='center', size=20)
            
        ax.set_ylabel("Fraction of positives", fontsize=12)
        ax.set_xlabel("Mean predicted value", fontsize=12)
        ax.set_title("Calibration Curve (Reliability Diagram)", fontsize=14, color="white")
        ax.legend(loc="lower right")
        ax.grid(True, alpha=0.2)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        
        return self._fig_to_base64(fig)

    def plot_clv_distribution(self, clv_values: list[float]) -> str:
        """Histograma de CLV."""
        fig, ax = plt.subplots(figsize=(8, 4))
        
        if not clv_values:
            ax.text(0.5, 0.5, "No CLV Data", ha='center', va='center', size=20)
            return self._fig_to_base64(fig)
            
        clv_array = np.array(clv_values) * 100  # Convert to percentage
        
        bins = np.linspace(-15, 15, 30)
        n, bins, patches = ax.hist(clv_array, bins=bins, edgecolor='black')
        
        # Color bars based on positive/negative
        for i, patch in enumerate(patches):
            if bins[i] >= 0:
                patch.set_facecolor('#00ffcc')
            else:
                patch.set_facecolor('#ff3366')
                
        ax.axvline(x=0, color='white', linestyle='--', linewidth=1.5)
        if len(clv_array) > 0:
            mean_clv = np.mean(clv_array)
            ax.axvline(x=mean_clv, color='#ffcc00', linestyle='-', linewidth=2, label=f"Mean: {mean_clv:+.2f}%")
            ax.legend()
            
        ax.set_title("Closing Line Value (CLV) Distribution", fontsize=14, color="white")
        ax.set_xlabel("CLV (%)", fontsize=12)
        ax.set_ylabel("Frequency", fontsize=12)
        ax.grid(True, alpha=0.2)
        
        return self._fig_to_base64(fig)

    def plot_drawdown(self, dates: list[str], bankroll_history: list[float]) -> str:
        """Grafica Drawdown %."""
        fig, ax = plt.subplots(figsize=(10, 3))
        
        if not dates or not bankroll_history:
            return self._fig_to_base64(fig)
            
        x = pd.to_datetime(dates)
        y = np.array(bankroll_history)
        
        running_max = np.maximum.accumulate(y)
        drawdown = (y - running_max) / running_max * 100
        
        ax.plot(x, drawdown, color="#ff3366", linewidth=1.5)
        ax.fill_between(x, 0, drawdown, color="#ff3366", alpha=0.3)
        
        ax.set_title("Drawdown (%)", fontsize=14, color="white")
        ax.set_ylabel("Drawdown %", fontsize=12)
        ax.grid(True, alpha=0.2)
        fig.autofmt_xdate()
        
        return self._fig_to_base64(fig)
