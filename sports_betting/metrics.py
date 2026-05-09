"""
metrics.py — Métricas cuantitativas para evaluación del sistema.

Todas las funciones son puras (sin estado, sin LLM).
Cada función está documentada con la fórmula exacta.
Los edge cases están manejados explícitamente.

Python 3.12 | numpy | sin LLM
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray


# ─────────────────────────────────────────────────────────────────────────────
# Tipos
# ─────────────────────────────────────────────────────────────────────────────

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

EPSILON = 1e-10  # Evitar división por cero


# ─────────────────────────────────────────────────────────────────────────────
# Excepciones
# ─────────────────────────────────────────────────────────────────────────────

class MetricsError(Exception):
    pass


class InsufficientDataError(MetricsError):
    pass


def _require_min_samples(n: int, minimum: int, context: str) -> None:
    if n < minimum:
        raise InsufficientDataError(
            f"{context} requiere mínimo {minimum} muestras, recibido {n}"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Output schemas
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ROIMetrics:
    """Métricas de retorno sobre inversión."""
    roi: float           # (profit / total_staked) — puede ser negativo
    yield_pct: float     # Mismo que ROI pero por apuesta (yield = roi / n_bets)
    total_profit: float
    total_staked: float
    n_bets: int
    avg_stake: float


@dataclass(frozen=True)
class CLVMetrics:
    """Métricas de Closing Line Value."""
    mean_clv: float          # Promedio CLV de todas las apuestas
    median_clv: float
    clv_positive_rate: float # % de apuestas con CLV > 0
    n_with_clv: int          # Apuestas con closing odds disponibles
    std_clv: float
    # CLV ajustado por el overround del libro de cierre
    mean_clv_adj: float | None = None


@dataclass(frozen=True)
class DrawdownMetrics:
    max_drawdown: float         # Máximo caída desde pico (como fracción)
    max_drawdown_abs: float     # En unidades monetarias
    recovery_bets: int | None   # Apuestas para recuperar (None si no recuperó)
    current_drawdown: float     # Drawdown actual desde el último pico


@dataclass(frozen=True)
class BrierMetrics:
    """Brier Score y su descomposición (Murphy, 1973)."""
    brier_score: float          # BS = mean((p - o)^2) donde o ∈ {0,1}
    brier_skill_score: float    # BSS = 1 - BS/BS_ref (ref = climatología)
    reliability: float          # Componente de calibración
    resolution: float           # Componente de resolución (>0 es bueno)
    uncertainty: float          # Varianza del outcome base


@dataclass(frozen=True)
class SharpnessMetrics:
    """Qué tan extremas son las probabilidades del modelo."""
    mean_predicted: float       # Media de probabilidades predichas
    std_predicted: float        # Desviación — alta = modelo confiado
    entropy_avg: float          # Entropía promedio — baja = modelo confiado


@dataclass(frozen=True)
class FullMetricsReport:
    """Reporte completo de métricas."""
    roi: ROIMetrics
    clv: CLVMetrics | None
    drawdown: DrawdownMetrics
    brier: BrierMetrics | None
    n_bets: int
    win_rate: float
    profit_factor: float    # gross_profit / gross_loss (>1 es bueno)
    sharpe_ratio: float | None
    avg_edge: float | None
    avg_ev: float | None
    avg_odds: float

    def summary(self) -> str:
        lines = [
            "═" * 52,
            "  BACKTEST METRICS REPORT",
            "═" * 52,
            f"  Bets:          {self.n_bets}",
            f"  Win Rate:      {self.win_rate:.1%}",
            f"  ROI:           {self.roi.roi:+.2%}",
            f"  Yield:         {self.roi.yield_pct:+.2%}",
            f"  Total P&L:     ${self.roi.total_profit:+.2f}",
            f"  Total Staked:  ${self.roi.total_staked:.2f}",
            f"  Avg Odds:      {self.avg_odds:.2f}",
            f"  Profit Factor: {self.profit_factor:.2f}",
            f"  Max Drawdown:  {self.drawdown.max_drawdown:.1%}",
        ]
        if self.clv:
            lines += [
                f"  Mean CLV:      {self.clv.mean_clv:+.2%}",
                f"  CLV > 0:       {self.clv.clv_positive_rate:.0%} of bets",
            ]
        if self.sharpe_ratio is not None:
            lines.append(f"  Sharpe Ratio:  {self.sharpe_ratio:.2f}")
        if self.brier:
            lines.append(f"  Brier Score:   {self.brier.brier_score:.4f}")
        if self.avg_edge is not None:
            lines.append(f"  Avg Edge:      {self.avg_edge:+.2%}")
        lines.append("═" * 52)
        return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# ROI / Yield
# ─────────────────────────────────────────────────────────────────────────────

def compute_roi(
    profits: FloatArray,
    stakes: FloatArray,
) -> ROIMetrics:
    """
    ROI = sum(profits) / sum(stakes)

    profits: P&L por apuesta. Positivo = ganancia, negativo = pérdida.
    stakes: Cantidad apostada por apuesta.

    Yield = ROI / n_bets (retorno por unidad de apuesta por bet).
    """
    _require_min_samples(len(profits), 1, "ROI")
    if len(profits) != len(stakes):
        raise MetricsError(f"profits y stakes deben tener la misma longitud")

    n = len(profits)
    total_profit = float(np.sum(profits))
    total_staked = float(np.sum(stakes))

    if total_staked < EPSILON:
        raise MetricsError("total_staked es cero — no hay apuestas")

    roi = total_profit / total_staked
    yield_pct = roi / n if n > 0 else 0.0

    return ROIMetrics(
        roi=roi,
        yield_pct=yield_pct,
        total_profit=total_profit,
        total_staked=total_staked,
        n_bets=n,
        avg_stake=total_staked / n,
    )


# ─────────────────────────────────────────────────────────────────────────────
# CLV (Closing Line Value)
# ─────────────────────────────────────────────────────────────────────────────

def compute_clv_single(opening_odds: float, closing_odds: float) -> float:
    """
    CLV = (opening_odds / closing_odds) - 1

    CLV > 0: apostamos a mejores odds que el cierre → edge demostrado.
    CLV < 0: el mercado se movió en nuestra contra → señal negativa.
    """
    if opening_odds <= 1.0 or closing_odds <= 1.0:
        raise MetricsError(f"Odds inválidas: opening={opening_odds}, closing={closing_odds}")
    return (opening_odds / closing_odds) - 1.0


def compute_clv_metrics(
    opening_odds: FloatArray,
    closing_odds: FloatArray,
    valid_mask: BoolArray | None = None,
) -> CLVMetrics:
    """
    Calcula métricas CLV para un conjunto de apuestas.

    valid_mask: máscara booleana de apuestas con closing odds disponibles.
    Apuestas sin closing odds se excluyen del cálculo de CLV.
    """
    if valid_mask is None:
        valid_mask = np.ones(len(opening_odds), dtype=bool)

    op = opening_odds[valid_mask]
    cl = closing_odds[valid_mask]

    if len(op) == 0:
        return CLVMetrics(
            mean_clv=0.0, median_clv=0.0, clv_positive_rate=0.0,
            n_with_clv=0, std_clv=0.0
        )

    clv_values = (op / cl) - 1.0

    return CLVMetrics(
        mean_clv=float(np.mean(clv_values)),
        median_clv=float(np.median(clv_values)),
        clv_positive_rate=float(np.mean(clv_values > 0)),
        n_with_clv=int(np.sum(valid_mask)),
        std_clv=float(np.std(clv_values)),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Drawdown
# ─────────────────────────────────────────────────────────────────────────────

def compute_drawdown(
    profits: FloatArray,
    initial_bankroll: float = 1000.0,
) -> DrawdownMetrics:
    """
    Calcula drawdown máximo sobre la curva de equity.

    Drawdown = (peak_equity - current_equity) / peak_equity
    """
    if len(profits) == 0:
        return DrawdownMetrics(
            max_drawdown=0.0, max_drawdown_abs=0.0,
            recovery_bets=None, current_drawdown=0.0,
        )

    equity = initial_bankroll + np.cumsum(profits)
    peaks = np.maximum.accumulate(equity)
    peaks = np.maximum(peaks, initial_bankroll)  # El pico inicial es el bankroll inicial

    drawdowns = (peaks - equity) / np.maximum(peaks, EPSILON)

    max_dd_idx = int(np.argmax(drawdowns))
    max_dd = float(drawdowns[max_dd_idx])
    max_dd_abs = float(peaks[max_dd_idx] - equity[max_dd_idx])
    current_dd = float(drawdowns[-1])

    # Recovery: cuántas apuestas tardó en recuperar el pico (si es que recuperó)
    recovery_bets: int | None = None
    if max_dd > 0:
        peak_val = float(peaks[max_dd_idx])
        after_drawdown = equity[max_dd_idx:]
        recovered = np.where(after_drawdown >= peak_val)[0]
        if len(recovered) > 0:
            recovery_bets = int(recovered[0])

    return DrawdownMetrics(
        max_drawdown=max_dd,
        max_drawdown_abs=max_dd_abs,
        recovery_bets=recovery_bets,
        current_drawdown=current_dd,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Brier Score y descomposición
# ─────────────────────────────────────────────────────────────────────────────

def compute_brier_score(
    predicted_probs: FloatArray,
    actual_outcomes: FloatArray,  # 0 o 1
) -> BrierMetrics:
    """
    Brier Score = mean((p_i - o_i)^2)

    Rango: [0, 1]. Menor es mejor.
    BS = 0 → predicción perfecta.
    BS = 0.25 → modelo que siempre predice 0.5 (climatología para p_base=0.5).

    Descomposición Murphy (1973):
      BS = Reliability - Resolution + Uncertainty

    Reliability: 0 si el modelo está perfectamente calibrado (menor es mejor).
    Resolution: cuánto difiere el modelo de la climatología (mayor es mejor).
    Uncertainty: varianza del outcome base (constante del dataset).

    BSS (Brier Skill Score):
      BSS = 1 - BS/BS_climatologia
      BSS > 0 → mejor que climatología.
      BSS = 1 → predicción perfecta.
    """
    _require_min_samples(len(predicted_probs), 10, "Brier Score")
    if len(predicted_probs) != len(actual_outcomes):
        raise MetricsError("predicted_probs y actual_outcomes deben tener igual longitud")

    p = predicted_probs
    o = actual_outcomes

    # Validaciones
    if np.any((p < 0) | (p > 1)):
        raise MetricsError("predicted_probs deben estar en [0, 1]")
    if not np.all(np.isin(o, [0, 1])):
        raise MetricsError("actual_outcomes deben ser 0 o 1")

    bs = float(np.mean((p - o) ** 2))

    # Climatología: siempre predecir la frecuencia base
    base_rate = float(np.mean(o))
    bs_climatologia = float(base_rate * (1 - base_rate))
    bss = 1.0 - bs / max(bs_climatologia, EPSILON)

    # Descomposición Murphy (simplificada por binning)
    uncertainty = bs_climatologia

    # Reliability y Resolution via bucketing (10 buckets)
    n_buckets = 10
    bucket_edges = np.linspace(0, 1, n_buckets + 1)
    reliability = 0.0
    resolution = 0.0

    for i in range(n_buckets):
        lo, hi = bucket_edges[i], bucket_edges[i + 1]
        mask = (p >= lo) & (p < hi) if i < n_buckets - 1 else (p >= lo) & (p <= hi)
        if not np.any(mask):
            continue
        n_k = np.sum(mask)
        p_bar_k = float(np.mean(p[mask]))
        o_bar_k = float(np.mean(o[mask]))
        reliability += (n_k / len(p)) * (p_bar_k - o_bar_k) ** 2
        resolution += (n_k / len(p)) * (o_bar_k - base_rate) ** 2

    return BrierMetrics(
        brier_score=bs,
        brier_skill_score=bss,
        reliability=reliability,
        resolution=resolution,
        uncertainty=uncertainty,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Sharpe Ratio
# ─────────────────────────────────────────────────────────────────────────────

def compute_sharpe_ratio(
    profits: FloatArray,
    stakes: FloatArray,
    risk_free_rate: float = 0.0,
) -> float | None:
    """
    Sharpe Ratio adaptado para apuestas:
      SR = (mean_yield - risk_free) / std_yield

    Donde yield_i = profit_i / stake_i (retorno por apuesta).

    Retorna None si std es cero (todas las apuestas tienen el mismo retorno).
    """
    if len(profits) < 2:
        return None

    yields = profits / np.maximum(stakes, EPSILON)
    mean_y = float(np.mean(yields))
    std_y = float(np.std(yields, ddof=1))

    if std_y < EPSILON:
        return None

    return (mean_y - risk_free_rate) / std_y


# ─────────────────────────────────────────────────────────────────────────────
# Profit Factor
# ─────────────────────────────────────────────────────────────────────────────

def compute_profit_factor(profits: FloatArray) -> float:
    """
    Profit Factor = gross_profit / gross_loss

    > 1.0: el sistema gana más de lo que pierde.
    = 1.0: break-even.
    < 1.0: el sistema pierde dinero.

    Retorna inf si no hay pérdidas (imposible en práctica con apuestas).
    """
    gross_profit = float(np.sum(profits[profits > 0]))
    gross_loss = float(abs(np.sum(profits[profits < 0])))

    if gross_loss < EPSILON:
        return float("inf")

    return gross_profit / gross_loss


# ─────────────────────────────────────────────────────────────────────────────
# Calibration Error (Expected Calibration Error)
# ─────────────────────────────────────────────────────────────────────────────

def compute_ece(
    predicted_probs: FloatArray,
    actual_outcomes: FloatArray,
    n_bins: int = 10,
) -> float:
    """
    Expected Calibration Error (ECE).

    ECE = sum_b (n_b / N) * |mean(p_b) - mean(o_b)|

    Mide si el modelo dice "60%" y realmente gana el 60% de las veces.
    ECE = 0 → perfectamente calibrado.
    ECE = 0.10 → promedio de 10% de error de calibración.
    """
    _require_min_samples(len(predicted_probs), n_bins, "ECE")

    p = predicted_probs
    o = actual_outcomes
    n = len(p)
    ece = 0.0

    bin_edges = np.linspace(0, 1, n_bins + 1)

    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (p >= lo) & (p < hi) if i < n_bins - 1 else (p >= lo) & (p <= hi)
        n_bin = int(np.sum(mask))
        if n_bin == 0:
            continue
        mean_p = float(np.mean(p[mask]))
        mean_o = float(np.mean(o[mask]))
        ece += (n_bin / n) * abs(mean_p - mean_o)

    return ece


# ─────────────────────────────────────────────────────────────────────────────
# Exposición y volatilidad
# ─────────────────────────────────────────────────────────────────────────────

def compute_exposure_metrics(stakes: FloatArray, bankroll: float) -> dict[str, float]:
    """Métricas de exposición relativa al bankroll."""
    if len(stakes) == 0 or bankroll < EPSILON:
        return {}
    stake_pcts = stakes / bankroll
    return {
        "avg_stake_pct": float(np.mean(stake_pcts)),
        "max_stake_pct": float(np.max(stake_pcts)),
        "min_stake_pct": float(np.min(stake_pcts)),
        "std_stake_pct": float(np.std(stake_pcts)),
        "total_exposure_pct": float(np.sum(stake_pcts)),
    }


def compute_volatility(profits: FloatArray) -> float:
    """Volatilidad = desviación estándar del P&L."""
    if len(profits) < 2:
        return 0.0
    return float(np.std(profits, ddof=1))


# ─────────────────────────────────────────────────────────────────────────────
# Función principal: compila todo el reporte
# ─────────────────────────────────────────────────────────────────────────────

def compute_full_report(
    profits: FloatArray,
    stakes: FloatArray,
    win_mask: BoolArray,
    odds: FloatArray,
    opening_odds: FloatArray | None = None,
    closing_odds: FloatArray | None = None,
    clv_valid_mask: BoolArray | None = None,
    model_probs: FloatArray | None = None,
    edges: FloatArray | None = None,
    evs: FloatArray | None = None,
    initial_bankroll: float = 1000.0,
) -> FullMetricsReport:
    """
    Genera el reporte completo de métricas a partir de arrays de resultados.

    Args:
        profits: P&L por apuesta.
        stakes: Stake por apuesta.
        win_mask: True si la apuesta ganó.
        odds: Odds a las que se apostó.
        opening_odds: Odds en el momento de apostar (para CLV).
        closing_odds: Odds de cierre (para CLV).
        clv_valid_mask: Máscara de apuestas con closing odds disponibles.
        model_probs: Probabilidades del modelo (para Brier Score).
        edges: Edge por apuesta.
        evs: EV por apuesta.
        initial_bankroll: Bankroll inicial para cálculo de drawdown.
    """
    _require_min_samples(len(profits), 1, "Full Report")

    roi = compute_roi(profits, stakes)

    clv_metrics: CLVMetrics | None = None
    if opening_odds is not None and closing_odds is not None:
        clv_metrics = compute_clv_metrics(
            opening_odds, closing_odds, clv_valid_mask
        )

    dd = compute_drawdown(profits, initial_bankroll)

    brier: BrierMetrics | None = None
    if model_probs is not None and len(model_probs) >= 10:
        try:
            brier = compute_brier_score(model_probs, win_mask.astype(float))
        except Exception:
            pass

    sharpe = compute_sharpe_ratio(profits, stakes)
    pf = compute_profit_factor(profits)
    win_rate = float(np.mean(win_mask)) if len(win_mask) > 0 else 0.0
    avg_odds = float(np.mean(odds)) if len(odds) > 0 else 0.0
    avg_edge = float(np.mean(edges)) if edges is not None and len(edges) > 0 else None
    avg_ev = float(np.mean(evs)) if evs is not None and len(evs) > 0 else None

    return FullMetricsReport(
        roi=roi,
        clv=clv_metrics,
        drawdown=dd,
        brier=brier,
        n_bets=len(profits),
        win_rate=win_rate,
        profit_factor=pf,
        sharpe_ratio=sharpe,
        avg_edge=avg_edge,
        avg_ev=avg_ev,
        avg_odds=avg_odds,
    )
