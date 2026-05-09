"""
drift_detection.py — Detección de Model Drift y Market Regime Changes.

Implementa PSI (Population Stability Index) y Test KS.

Python 3.12 | numpy | scipy | sin LLM
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
import numpy as np
from scipy.stats import ks_2samp

from .metrics import compute_brier_score

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DriftReport:
    """Reporte de drift entre dos distribuciones o periodos."""
    psi_value: float
    ks_statistic: float
    ks_pvalue: float
    has_drift_psi: bool
    has_drift_ks: bool
    
    # Performance decay metrics (if actuals provided)
    brier_reference: float | None = None
    brier_current: float | None = None
    performance_decay: bool = False

    def summary(self) -> str:
        lines = [
            "═" * 50,
            "  MODEL DRIFT REPORT",
            "═" * 50,
            f"  PSI Value:       {self.psi_value:.4f} " + ("⚠️ (High Drift)" if self.has_drift_psi else "✅ (Stable)"),
            f"  KS p-value:      {self.ks_pvalue:.4f} " + ("⚠️ (Distribution Shift)" if self.has_drift_ks else "✅ (Stable)"),
        ]
        
        if self.brier_reference is not None and self.brier_current is not None:
            decay_str = "⚠️ (Decay Detected)" if self.performance_decay else "✅ (Stable)"
            lines.extend([
                f"  Ref Brier:       {self.brier_reference:.4f}",
                f"  Cur Brier:       {self.brier_current:.4f} {decay_str}",
            ])
            
        lines.append("═" * 50)
        return "\n".join(lines)


class DriftDetector:
    """
    Detecta degradación del modelo y cambios de régimen del mercado.
    """
    
    def __init__(self, psi_threshold: float = 0.20, ks_alpha: float = 0.05, brier_decay_threshold: float = 0.02):
        self.psi_threshold = psi_threshold
        self.ks_alpha = ks_alpha
        self.brier_decay_threshold = brier_decay_threshold

    def calculate_psi(self, reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
        """
        Calcula Population Stability Index (PSI).
        < 0.1: No drift
        0.1 - 0.2: Moderate drift
        > 0.2: Significant drift
        """
        # Calcular los bins usando la distribución de referencia
        breakpoints = np.percentile(reference, np.linspace(0, 100, bins + 1))
        
        # Conteo en cada bin
        ref_counts, _ = np.histogram(reference, bins=breakpoints)
        cur_counts, _ = np.histogram(current, bins=breakpoints)
        
        # Calcular proporciones (añadir epsilon para evitar div by zero)
        ref_props = (ref_counts + 1e-5) / len(reference)
        cur_props = (cur_counts + 1e-5) / len(current)
        
        psi = np.sum((cur_props - ref_props) * np.log(cur_props / ref_props))
        return float(psi)

    def detect_probability_drift(
        self,
        reference_probs: np.ndarray,
        current_probs: np.ndarray,
        reference_outcomes: np.ndarray | None = None,
        current_outcomes: np.ndarray | None = None,
    ) -> DriftReport:
        """
        Compara la distribución de probabilidades generadas por el modelo 
        en el dataset de referencia vs el actual.
        """
        if len(reference_probs) < 50 or len(current_probs) < 50:
            logger.warning("Insufficient samples for drift detection (< 50)")
            return DriftReport(0.0, 0.0, 1.0, False, False)

        psi_val = self.calculate_psi(reference_probs, current_probs)
        ks_stat, ks_pval = ks_2samp(reference_probs, current_probs)

        brier_ref = None
        brier_cur = None
        performance_decay = False

        if reference_outcomes is not None and current_outcomes is not None:
            b_ref = compute_brier_score(reference_probs, reference_outcomes).brier_score
            b_cur = compute_brier_score(current_probs, current_outcomes).brier_score
            brier_ref = b_ref
            brier_cur = b_cur
            
            # El Brier Score cuanto menor mejor. Si el current es mucho mayor que el reference, decay.
            performance_decay = (b_cur - b_ref) > self.brier_decay_threshold

        return DriftReport(
            psi_value=psi_val,
            ks_statistic=float(ks_stat),
            ks_pvalue=float(ks_pval),
            has_drift_psi=psi_val > self.psi_threshold,
            has_drift_ks=ks_pval < self.ks_alpha,
            brier_reference=brier_ref,
            brier_current=brier_cur,
            performance_decay=performance_decay,
        )
