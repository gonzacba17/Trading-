"""
risk_engine.py — Kelly Criterion, bankroll management, drawdown protection.

Matemática implementada:
  Kelly full:   f* = (b*p - q) / b  donde b = odds-1, p = model_prob, q = 1-p
  Kelly frac:   f = f* * kelly_fraction   (default: Kelly/4)
  EV:           ev = p * odds - 1
  CLV:          clv = (opening_odds / closing_odds) - 1

Garantías:
  - Nunca retorna stake > max_stake_pct.
  - Nunca retorna stake < min_stake_pct si should_bet=True.
  - Drawdown protection: reduce stake 50% si bankroll cae >threshold%.
  - Exposición diaria: no excede max_daily_exposure_pct.

Python 3.12 | sin dependencias externas | sin LLM
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field

from .schemas import BankrollConfig, RiskTier, StakeResult

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Exceptions
# ─────────────────────────────────────────────────────────────────────────────

class RiskEngineError(Exception):
    """Error base del risk engine."""


class InvalidKellyInputError(RiskEngineError):
    """Inputs inválidos para el cálculo de Kelly."""


# ─────────────────────────────────────────────────────────────────────────────
# Kelly Calculator (stateless, puras funciones matemáticas)
# ─────────────────────────────────────────────────────────────────────────────

def kelly_full(model_probability: float, decimal_odds: float) -> float:
    """
    Calcula el Kelly Criterion completo.

    f* = (b*p - q) / b
    donde:
      b = decimal_odds - 1  (ganancia neta por unidad)
      p = model_probability
      q = 1 - p

    Returns:
      f* en el rango [-1.0, 1.0].
      Negativo indica que no hay edge (no apostar).

    Raises:
      InvalidKellyInputError: si los inputs están fuera de rango.
    """
    if decimal_odds <= 1.0:
        raise InvalidKellyInputError(f"decimal_odds debe ser > 1.0: {decimal_odds}")
    if not (0.0 < model_probability < 1.0):
        raise InvalidKellyInputError(
            f"model_probability debe estar en (0, 1): {model_probability}"
        )

    b = decimal_odds - 1.0
    p = model_probability
    q = 1.0 - p

    return (b * p - q) / b


def kelly_fractional(full_kelly: float, fraction: float) -> float:
    """
    Kelly fraccionado = Kelly_completo * fracción.

    Args:
        full_kelly: Resultado de kelly_full().
        fraction: Fracción a aplicar (0.25 = Kelly/4).
    """
    if not (0.0 < fraction <= 1.0):
        raise InvalidKellyInputError(f"fraction debe estar en (0, 1]: {fraction}")
    return full_kelly * fraction


def expected_value(model_probability: float, decimal_odds: float) -> float:
    """
    EV = p * odds - 1.

    EV > 0: apuesta con valor esperado positivo.
    EV < 0: apuesta con valor esperado negativo (evitar).
    """
    if decimal_odds <= 1.0:
        raise InvalidKellyInputError(f"decimal_odds debe ser > 1.0: {decimal_odds}")
    return model_probability * decimal_odds - 1.0


def closing_line_value(opening_odds: float, closing_odds: float) -> float:
    """
    CLV = (opening_odds / closing_odds) - 1.

    CLV > 0: apostamos a mejores odds que las de cierre (edge real).
    CLV < 0: el mercado se movió en nuestra contra (señal negativa).

    El CLV es el mejor predictor de edge real a largo plazo.
    Resultados W/L tienen demasiada varianza en < 500 apuestas.
    """
    if opening_odds <= 1.0 or closing_odds <= 1.0:
        raise InvalidKellyInputError(
            f"Odds deben ser > 1.0: opening={opening_odds}, closing={closing_odds}"
        )
    return (opening_odds / closing_odds) - 1.0


def risk_tier_from_pct(stake_pct: float) -> RiskTier:
    """Clasifica el nivel de riesgo basado en el porcentaje de stake."""
    if stake_pct < 0.015:
        return RiskTier.LOW
    if stake_pct < 0.030:
        return RiskTier.MEDIUM
    return RiskTier.HIGH


# ─────────────────────────────────────────────────────────────────────────────
# Guards (funciones de validación, independientes)
# ─────────────────────────────────────────────────────────────────────────────

def _check_edge(edge: float, min_edge: float) -> tuple[bool, str | None]:
    if edge < min_edge:
        return False, f"Edge {edge:.1%} < mínimo {min_edge:.1%}"
    return True, None


def _check_ev(ev: float, min_ev: float = 0.005) -> tuple[bool, str | None]:
    if ev < min_ev:
        return False, f"EV {ev:.1%} < mínimo {min_ev:.1%}"
    return True, None


def _check_confidence(
    confidence: float, min_confidence: float
) -> tuple[bool, str | None]:
    if confidence < min_confidence:
        return False, f"Confianza {confidence:.0%} < mínimo {min_confidence:.0%}"
    return True, None


def _check_odds_sanity(odds: float) -> tuple[bool, str | None]:
    if odds < 1.05:
        return False, f"Odds {odds:.2f} < 1.05: riesgo/reward inaceptable"
    if odds > 50.0:
        return False, f"Odds {odds:.1f} > 50: riesgo excesivo para un sistema sistemático"
    return True, None


# ─────────────────────────────────────────────────────────────────────────────
# Daily exposure tracker (stateful, thread-safe)
# ─────────────────────────────────────────────────────────────────────────────

class DailyExposureTracker:
    """
    Registra la exposición acumulada del día para controlar límites.
    Thread-safe para uso en entornos concurrentes.
    """

    def __init__(self, max_exposure_pct: float) -> None:
        self.max_exposure_pct = max_exposure_pct
        self._exposure: float = 0.0
        self._lock = threading.Lock()

    @property
    def current_exposure(self) -> float:
        with self._lock:
            return self._exposure

    @property
    def remaining_exposure(self) -> float:
        with self._lock:
            return max(0.0, self.max_exposure_pct - self._exposure)

    def can_add(self, stake_pct: float) -> bool:
        with self._lock:
            return (self._exposure + stake_pct) <= self.max_exposure_pct

    def register(self, stake_pct: float) -> None:
        with self._lock:
            self._exposure = min(self.max_exposure_pct, self._exposure + stake_pct)

    def reset(self) -> None:
        """Llamar al inicio de cada día."""
        with self._lock:
            self._exposure = 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Main Risk Engine
# ─────────────────────────────────────────────────────────────────────────────

class RiskEngine:
    """
    Motor de gestión de riesgo. Encapsula todos los guards y la lógica de sizing.

    Uso:
        config = BankrollConfig(total_bankroll=1000.0)
        engine = RiskEngine(config)

        result = engine.evaluate(
            model_probability=0.52,
            decimal_odds=2.10,
            edge=0.035,
            model_confidence=0.72,
        )

        if result.should_bet:
            print(f"Apostar ${result.stake_amount:.2f} ({result.stake_pct:.1%})")
        else:
            print(f"Skip: {result.skip_reason}")
    """

    def __init__(
        self,
        config: BankrollConfig,
        exposure_tracker: DailyExposureTracker | None = None,
    ) -> None:
        self._cfg = config
        self._exposure = exposure_tracker or DailyExposureTracker(
            config.max_daily_exposure_pct
        )

    def evaluate(
        self,
        model_probability: float,
        decimal_odds: float,
        edge: float,
        model_confidence: float,
        current_bankroll: float | None = None,
        initial_bankroll: float | None = None,
    ) -> StakeResult:
        """
        Evalúa si apostar y cuánto.

        Args:
            model_probability: P(ganar) del ProbabilityEngine.
            decimal_odds: Mejores odds disponibles en el mercado.
            edge: model_probability - fair_implied_probability (del EdgeCalculator).
            model_confidence: Confidence score del ProbabilityEngine (0.0–1.0).
            current_bankroll: Bankroll actual (para drawdown protection).
            initial_bankroll: Bankroll inicial del período (para calcular drawdown).

        Returns:
            StakeResult siempre válido (validado por Pydantic).
        """
        bankroll = current_bankroll or self._cfg.total_bankroll
        initial = initial_bankroll or self._cfg.total_bankroll

        ev = expected_value(model_probability, decimal_odds)

        # ── Guards: orden importa (más restrictivo primero) ─────────────────

        # 1. Odds sanity
        odds_ok, odds_reason = _check_odds_sanity(decimal_odds)
        if not odds_ok:
            return self._skip(odds_reason, kelly_f=0.0, ev_ok=False, conf_ok=False, edge_ok=False)

        # 2. Edge mínimo
        edge_ok, edge_reason = _check_edge(edge, self._cfg.min_edge)
        if not edge_ok:
            return self._skip(edge_reason, kelly_f=0.0, ev_ok=False, conf_ok=False, edge_ok=False)

        # 3. EV mínimo
        ev_ok, ev_reason = _check_ev(ev)
        if not ev_ok:
            return self._skip(ev_reason, kelly_f=0.0, ev_ok=False, conf_ok=False, edge_ok=True)

        # 4. Confidence mínima
        conf_ok, conf_reason = _check_confidence(model_confidence, self._cfg.min_confidence)
        if not conf_ok:
            return self._skip(conf_reason, kelly_f=0.0, ev_ok=True, conf_ok=False, edge_ok=True)

        # ── Kelly ────────────────────────────────────────────────────────────

        try:
            full_k = kelly_full(model_probability, decimal_odds)
        except InvalidKellyInputError as exc:
            return self._skip(str(exc), kelly_f=0.0, ev_ok=True, conf_ok=True, edge_ok=True)

        if full_k <= 0:
            return self._skip(
                f"Kelly negativo ({full_k:.4f}): no hay edge real pese a edge={edge:.1%}",
                kelly_f=full_k, ev_ok=True, conf_ok=True, edge_ok=True,
            )

        frac_k = kelly_fractional(full_k, self._cfg.kelly_fraction)

        # ── Clamp al máximo ─────────────────────────────────────────────────

        stake_pct = min(frac_k, self._cfg.max_stake_pct)

        # ── Drawdown protection ──────────────────────────────────────────────

        drawdown_active = False
        drawdown = (initial - bankroll) / initial if initial > 0 else 0.0
        if drawdown >= self._cfg.drawdown_threshold:
            stake_pct *= 0.50
            drawdown_active = True
            logger.warning(
                "Drawdown protection activo (drawdown=%.1f%%). Stake reducido a %.1f%%.",
                drawdown * 100, stake_pct * 100,
            )

        # ── Exposición diaria ────────────────────────────────────────────────

        if not self._exposure.can_add(stake_pct):
            available = self._exposure.remaining_exposure
            if available < self._cfg.min_stake_pct:
                return self._skip(
                    f"Exposición diaria máxima ({self._cfg.max_daily_exposure_pct:.0%}) alcanzada",
                    kelly_f=full_k, ev_ok=True, conf_ok=True, edge_ok=True,
                )
            stake_pct = available
            logger.info("Stake reducido a %.1f%% por límite de exposición diaria", stake_pct * 100)

        # ── Mínimo ──────────────────────────────────────────────────────────

        stake_pct = max(stake_pct, self._cfg.min_stake_pct)
        stake_amount = round(bankroll * stake_pct, 2)

        logger.info(
            "✅ BET: stake=%.1f%% ($%.2f) | kelly=%.1f%%→%.1f%% | ev=%.1f%% | edge=%.1f%%",
            stake_pct * 100, stake_amount,
            full_k * 100, frac_k * 100,
            ev * 100, edge * 100,
        )

        return StakeResult(
            should_bet=True,
            stake_pct=round(stake_pct, 6),
            stake_amount=stake_amount,
            kelly_full=round(full_k, 6),
            kelly_fractional=round(frac_k, 6),
            risk_tier=risk_tier_from_pct(stake_pct),
            skip_reason=None,
            edge_check_passed=True,
            ev_check_passed=True,
            confidence_check_passed=True,
            drawdown_protection_active=drawdown_active,
        )

    def register_bet(self, stake_pct: float) -> None:
        """Registrar una apuesta para el tracking de exposición diaria."""
        self._exposure.register(stake_pct)

    def reset_daily(self) -> None:
        """Llamar al inicio de cada día."""
        self._exposure.reset()

    @staticmethod
    def _skip(
        reason: str,
        *,
        kelly_f: float,
        ev_ok: bool,
        conf_ok: bool,
        edge_ok: bool,
    ) -> StakeResult:
        logger.info("❌ SKIP: %s", reason)
        return StakeResult(
            should_bet=False,
            stake_pct=0.0,
            stake_amount=0.0,
            kelly_full=kelly_f,
            kelly_fractional=0.0,
            risk_tier=None,
            skip_reason=reason,
            edge_check_passed=edge_ok,
            ev_check_passed=ev_ok,
            confidence_check_passed=conf_ok,
        )
