"""
edge_validation.py — Validación estadística del edge real (CLV y ROI).

Usa métodos no paramétricos (Bootstrap CI) para evitar asunciones
de normalidad en los retornos.

Python 3.12 | numpy | scipy | sin LLM
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
import numpy as np
from scipy import stats

from .metrics import (
    compute_roi, compute_clv_metrics, compute_drawdown, compute_sharpe_ratio,
    compute_profit_factor
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BootstrapCI:
    lower_95: float
    upper_95: float
    mean: float
    median: float
    
    def is_significant_positive(self) -> bool:
        return self.lower_95 > 0.0

    def is_significant_negative(self) -> bool:
        return self.upper_95 < 0.0


@dataclass(frozen=True)
class EdgeValidationReport:
    n_samples: int
    roi_ci: BootstrapCI
    clv_ci: BootstrapCI | None
    clv_beat_rate_ci: BootstrapCI | None
    
    avg_clv: float | None
    median_clv: float | None
    roi: float
    yield_pct: float
    sharpe_ratio: float | None
    max_drawdown: float
    profit_factor: float
    
    # Warnings
    sample_size_warning: bool
    high_variance_warning: bool

    def summary(self) -> str:
        lines = [
            "═" * 55,
            "  EDGE VALIDATION REPORT",
            "═" * 55,
            f"  Samples:         {self.n_samples}" + (" ⚠️ (Low)" if self.sample_size_warning else ""),
            f"  ROI:             {self.roi:+.2%} [95% CI: {self.roi_ci.lower_95:+.2%} to {self.roi_ci.upper_95:+.2%}]",
        ]
        
        if self.roi_ci.is_significant_positive():
            lines.append("  ROI Edge:        ✅ Statistically Significant (>0)")
        elif self.roi_ci.is_significant_negative():
            lines.append("  ROI Edge:        ❌ Significantly Negative (<0)")
        else:
            lines.append("  ROI Edge:        ⏳ Not Significant (Requires more data)")

        if self.clv_ci:
            lines.append(f"  Mean CLV:        {self.avg_clv:+.2%} [95% CI: {self.clv_ci.lower_95:+.2%} to {self.clv_ci.upper_95:+.2%}]")
            if self.clv_ci.is_significant_positive():
                lines.append("  CLV Edge:        ✅ Statistically Significant (>0)")
            else:
                lines.append("  CLV Edge:        ⏳ Not Significant")
                
        if self.clv_beat_rate_ci:
            lines.append(f"  CLV Beat Rate:   {self.clv_beat_rate_ci.mean:.1%} [95% CI: {self.clv_beat_rate_ci.lower_95:.1%} to {self.clv_beat_rate_ci.upper_95:.1%}]")

        lines.extend([
            f"  Sharpe Ratio:    {self.sharpe_ratio:.2f}" if self.sharpe_ratio is not None else "  Sharpe Ratio:    N/A",
            f"  Max Drawdown:    {self.max_drawdown:.1%}",
            f"  Profit Factor:   {self.profit_factor:.2f}" + (" ⚠️ (High Variance)" if self.high_variance_warning else ""),
            "═" * 55,
        ])
        return "\n".join(lines)


class EdgeValidator:
    """
    Valida estadísticamente si el sistema tiene un edge real.
    Métrica principal: CLV (Closing Line Value).
    """

    def __init__(self, min_samples: int = 100, bootstrap_iterations: int = 2000):
        self.min_samples = min_samples
        self.bootstrap_iterations = bootstrap_iterations

    def validate(
        self,
        profits: np.ndarray,
        stakes: np.ndarray,
        closing_odds_available: np.ndarray,
        clv_values: np.ndarray,
        bankroll_initial: float = 1000.0,
    ) -> EdgeValidationReport:
        """
        Ejecuta la validación completa usando Bootstrap CIs.
        
        profits: PnL por apuesta
        stakes: Monto apostado
        closing_odds_available: Mascara booleana para apuestas con CLV válido
        clv_values: CLV de las apuestas (solo se evalúan donde closing_odds_available es True)
        """
        n_samples = len(profits)
        sample_warning = n_samples < self.min_samples

        # Basic metrics
        roi_metrics = compute_roi(profits, stakes)
        dd_metrics = compute_drawdown(profits, bankroll_initial)
        sharpe = compute_sharpe_ratio(profits, stakes)
        pf = compute_profit_factor(profits)

        # High variance warning (e.g. huge profit factor but few samples, or massive standard deviation)
        yields = profits / np.maximum(stakes, 1e-10)
        std_yield = np.std(yields, ddof=1) if n_samples > 1 else 0.0
        high_variance = std_yield > 0.50  # Si la desviación estándar del yield es enorme

        # Bootstrap ROI/Yield
        roi_ci = self._bootstrap_roi(profits, stakes)

        # Bootstrap CLV
        clv_ci = None
        clv_beat_ci = None
        avg_clv = None
        median_clv = None

        valid_clv_mask = closing_odds_available
        valid_clv_values = clv_values[valid_clv_mask]
        
        if len(valid_clv_values) >= max(10, self.min_samples // 4):
            avg_clv = float(np.mean(valid_clv_values))
            median_clv = float(np.median(valid_clv_values))
            clv_ci = self._bootstrap_mean(valid_clv_values)
            
            beats = (valid_clv_values > 0).astype(float)
            clv_beat_ci = self._bootstrap_mean(beats)

        return EdgeValidationReport(
            n_samples=n_samples,
            roi_ci=roi_ci,
            clv_ci=clv_ci,
            clv_beat_rate_ci=clv_beat_ci,
            avg_clv=avg_clv,
            median_clv=median_clv,
            roi=roi_metrics.roi,
            yield_pct=roi_metrics.yield_pct,
            sharpe_ratio=sharpe,
            max_drawdown=dd_metrics.max_drawdown,
            profit_factor=pf,
            sample_size_warning=sample_warning,
            high_variance_warning=high_variance,
        )

    def _bootstrap_roi(self, profits: np.ndarray, stakes: np.ndarray) -> BootstrapCI:
        """Bootstrap CI para ROI (sum(profits) / sum(stakes))."""
        if len(profits) < 2:
            return BootstrapCI(0.0, 0.0, 0.0, 0.0)
            
        rng = np.random.default_rng(42)
        n = len(profits)
        indices = rng.integers(0, n, size=(self.bootstrap_iterations, n))
        
        boot_profits = profits[indices]
        boot_stakes = stakes[indices]
        
        # Sum along axis 1 (across the n samples) to get total profit and total stake per iteration
        sum_profits = np.sum(boot_profits, axis=1)
        sum_stakes = np.sum(boot_stakes, axis=1)
        
        rois = sum_profits / np.maximum(sum_stakes, 1e-10)
        
        return BootstrapCI(
            lower_95=float(np.percentile(rois, 2.5)),
            upper_95=float(np.percentile(rois, 97.5)),
            mean=float(np.mean(rois)),
            median=float(np.median(rois)),
        )

    def _bootstrap_mean(self, values: np.ndarray) -> BootstrapCI:
        """Bootstrap CI genérico para medias (usado para CLV y Beat Rate)."""
        if len(values) < 2:
            return BootstrapCI(0.0, 0.0, 0.0, 0.0)
            
        rng = np.random.default_rng(42)
        n = len(values)
        indices = rng.integers(0, n, size=(self.bootstrap_iterations, n))
        
        boot_values = values[indices]
        means = np.mean(boot_values, axis=1)
        
        return BootstrapCI(
            lower_95=float(np.percentile(means, 2.5)),
            upper_95=float(np.percentile(means, 97.5)),
            mean=float(np.mean(means)),
            median=float(np.median(means)),
        )
