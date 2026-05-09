"""
calibration_tracking.py — Monitoreo de la calidad y calibración del modelo en el tiempo.

Detecta overconfidence, underconfidence y decay de calibración.

Python 3.12 | numpy | sin LLM
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
import numpy as np

from .calibration import compute_reliability_diagram, ReliabilityDiagram
from .metrics import compute_ece

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CalibrationSnapshot:
    """Snapshot de calibración para un periodo de tiempo."""
    timestamp: str
    n_samples: int
    brier_score: float
    ece: float
    mce: float
    is_overconfident: bool
    
    # Flags de alerta
    ece_warning: bool
    brier_warning: bool
    
    def summary(self) -> str:
        warns = []
        if self.ece_warning: warns.append("High ECE")
        if self.brier_warning: warns.append("High Brier Score")
        warn_str = f" | Warnings: {', '.join(warns)}" if warns else " | OK"
        bias = "Overconfident" if self.is_overconfident else "Underconfident"
        
        return (
            f"[{self.timestamp}] Samples: {self.n_samples} | "
            f"Brier: {self.brier_score:.4f} | ECE: {self.ece:.4f} | "
            f"Bias: {bias}{warn_str}"
        )


class CalibrationTracker:
    """
    Rastrea y alerta sobre la calibración del modelo.
    """

    def __init__(self, ece_threshold: float = 0.05, brier_threshold: float = 0.23):
        self.ece_threshold = ece_threshold
        self.brier_threshold = brier_threshold
        self.history: list[CalibrationSnapshot] = []

    def evaluate(
        self,
        predicted_probs: np.ndarray,
        actual_outcomes: np.ndarray,
        timestamp_label: str = "latest",
        n_bins: int = 10,
    ) -> CalibrationSnapshot | None:
        """
        Evalúa la calibración de un conjunto de probabilidades.
        Retorna None si no hay suficientes muestras (< 50).
        """
        if len(predicted_probs) < 50:
            logger.warning("No hay suficientes muestras para evaluar calibración (< 50)")
            return None

        # Usar el reliability diagram existente que calcula Brier, ECE, MCE y Overconfidence
        rd = compute_reliability_diagram(predicted_probs, actual_outcomes, n_bins=n_bins)

        ece_warning = rd.ece > self.ece_threshold
        brier_warning = rd.brier_score > self.brier_threshold

        snapshot = CalibrationSnapshot(
            timestamp=timestamp_label,
            n_samples=len(predicted_probs),
            brier_score=rd.brier_score,
            ece=rd.ece,
            mce=rd.mce,
            is_overconfident=rd.overconfident,
            ece_warning=ece_warning,
            brier_warning=brier_warning,
        )

        self.history.append(snapshot)
        
        if ece_warning:
            logger.warning(f"Calibration Warning (ECE > {self.ece_threshold}): {rd.ece:.4f}")
        if brier_warning:
            logger.warning(f"Calibration Warning (Brier > {self.brier_threshold}): {rd.brier_score:.4f}")

        return snapshot

    def rolling_calibration(
        self,
        predicted_probs: np.ndarray,
        actual_outcomes: np.ndarray,
        window_size: int = 200,
        step: int = 50,
    ) -> list[CalibrationSnapshot]:
        """Evalúa la calibración en ventanas móviles para detectar decay."""
        n = len(predicted_probs)
        snapshots = []
        
        if n < window_size:
            return []

        for start_idx in range(0, n - window_size + 1, step):
            end_idx = start_idx + window_size
            window_probs = predicted_probs[start_idx:end_idx]
            window_outcomes = actual_outcomes[start_idx:end_idx]
            
            snap = self.evaluate(
                window_probs,
                window_outcomes,
                timestamp_label=f"Window {start_idx}-{end_idx}",
            )
            if snap:
                snapshots.append(snap)
                
        return snapshots
