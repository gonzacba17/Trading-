"""
calibration.py — Calibración profesional de probabilidades.

Técnicas implementadas:
  1. Platt Scaling (regresión logística sobre scores crudos).
  2. Isotonic Regression (calibración no paramétrica, más flexible).
  3. Temperature Scaling (ajuste de temperatura para modelos de clasificación).
  4. Reliability Diagram (visualización de calibración).
  5. Brier Decomposition (ver metrics.py).

Principio:
  El modelo dice P(home_win) = 0.60.
  Si apostamos 100 veces en eventos donde el modelo dice 0.60,
  el equipo local debería ganar ~60 veces.
  Si gana 50 veces → modelo sobreconfiado (overconfidence).
  Si gana 70 veces → modelo subconfiado (underconfidence).

Integración:
  Los calibradores se entrenan sobre datos históricos de validación.
  Se persisten a disco. Se aplican al output del ProbabilityEngine
  en producción.

Python 3.12 | sklearn | numpy | joblib | sin LLM
"""

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

logger = logging.getLogger(__name__)

FloatArray = NDArray[np.float64]
EPSILON = 1e-10


# ─────────────────────────────────────────────────────────────────────────────
# Excepciones
# ─────────────────────────────────────────────────────────────────────────────

class CalibrationError(Exception):
    pass


class NotFittedError(CalibrationError):
    pass


# ─────────────────────────────────────────────────────────────────────────────
# Reliability Diagram Data
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ReliabilityPoint:
    """Un punto en el reliability diagram."""
    mean_predicted: float   # Centro del bucket de probabilidad
    fraction_positive: float  # Frecuencia real de ocurrencia
    n_samples: int          # Muestras en este bucket


@dataclass(frozen=True)
class ReliabilityDiagram:
    """
    Reliability diagram completo.

    Un modelo perfectamente calibrado tiene todos los puntos en la diagonal.
    Puntos encima de la diagonal → modelo subconfiado.
    Puntos abajo de la diagonal → modelo sobreconfiado.
    """
    points: list[ReliabilityPoint]
    ece: float              # Expected Calibration Error
    mce: float              # Maximum Calibration Error
    brier_score: float
    overconfident: bool     # True si el modelo tiende a sobreestimar probs

    def summary(self) -> str:
        bias = "sobreconfiado" if self.overconfident else "subconfiado"
        return (
            f"Reliability Diagram | ECE={self.ece:.4f} | MCE={self.mce:.4f} | "
            f"Brier={self.brier_score:.4f} | Modelo {bias}"
        )


def compute_reliability_diagram(
    predicted_probs: FloatArray,
    actual_outcomes: FloatArray,
    n_bins: int = 10,
) -> ReliabilityDiagram:
    """Genera el reliability diagram."""
    if len(predicted_probs) < 20:
        raise CalibrationError("Se necesitan mínimo 20 muestras para reliability diagram")

    fraction_of_positives, mean_predicted_value = calibration_curve(
        actual_outcomes, predicted_probs, n_bins=n_bins, strategy="uniform"
    )

    bin_edges = np.linspace(0, 1, n_bins + 1)
    points = []
    max_error = 0.0

    for i, (fp, mp) in enumerate(zip(fraction_of_positives, mean_predicted_value)):
        lo, hi = bin_edges[i], bin_edges[i + 1] if i < n_bins - 1 else 1.0
        mask = (predicted_probs >= lo) & (predicted_probs < hi)
        n = int(np.sum(mask))
        error = abs(mp - fp)
        max_error = max(max_error, error)
        points.append(ReliabilityPoint(
            mean_predicted=float(mp),
            fraction_positive=float(fp),
            n_samples=n,
        ))

    # ECE
    n_total = len(predicted_probs)
    ece = sum(
        (p.n_samples / n_total) * abs(p.mean_predicted - p.fraction_positive)
        for p in points if p.n_samples > 0
    )

    # Overconfidence: el modelo da probs más altas que la realidad
    weighted_pred = np.average(
        [p.mean_predicted for p in points],
        weights=[p.n_samples for p in points],
    )
    weighted_actual = np.average(
        [p.fraction_positive for p in points],
        weights=[p.n_samples for p in points],
    )
    overconfident = bool(weighted_pred > weighted_actual)

    bs = float(brier_score_loss(actual_outcomes, predicted_probs))

    return ReliabilityDiagram(
        points=points,
        ece=ece,
        mce=max_error,
        brier_score=bs,
        overconfident=overconfident,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Protocol de calibrador
# ─────────────────────────────────────────────────────────────────────────────

class Calibrator:
    """Clase base para calibradores de probabilidades."""

    name: str = "base"
    _fitted: bool = False

    def fit(self, raw_probs: FloatArray, outcomes: FloatArray) -> "Calibrator":
        raise NotImplementedError

    def transform(self, raw_probs: FloatArray) -> FloatArray:
        if not self._fitted:
            raise NotFittedError(f"Calibrador {self.name} no ha sido entrenado")
        raise NotImplementedError

    def save(self, path: Path) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: Path) -> "Calibrator":
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise CalibrationError(f"Archivo {path} no contiene un {cls.__name__}")
        return obj


# ─────────────────────────────────────────────────────────────────────────────
# Platt Scaling
# ─────────────────────────────────────────────────────────────────────────────

class PlattScaler(Calibrator):
    """
    Platt Scaling: ajusta las probabilidades usando una regresión logística
    entrenada sobre las probabilidades crudas del modelo.

    La regresión logística aprende A y B tal que:
      P_calibrated = sigmoid(A * log_odds_raw + B)

    Ventajas: Simple, rápido, funciona bien si el modelo es casi calibrado.
    Desventajas: Asume una forma sigmoide del error, inflexible para errores complejos.

    Cuándo usar: Modelo levemente descalibrado.
    """

    name = "platt"

    def __init__(self) -> None:
        self._lr: LogisticRegression | None = None

    def fit(self, raw_probs: FloatArray, outcomes: FloatArray) -> "PlattScaler":
        """
        raw_probs: Probabilidades crudas del modelo (0..1).
        outcomes: Resultados reales {0, 1}.
        """
        if len(raw_probs) < 50:
            raise CalibrationError("Platt Scaling requiere mínimo 50 muestras")

        # Convertir a log-odds para la regresión logística
        raw_clipped = np.clip(raw_probs, EPSILON, 1 - EPSILON)
        log_odds = np.log(raw_clipped / (1 - raw_clipped)).reshape(-1, 1)

        self._lr = LogisticRegression(C=1e10, solver="lbfgs")
        self._lr.fit(log_odds, outcomes.astype(int))
        self._fitted = True

        # Log calidad del ajuste
        calibrated = self.transform(raw_probs)
        bs_before = float(brier_score_loss(outcomes, raw_probs))
        bs_after = float(brier_score_loss(outcomes, calibrated))
        logger.info(
            "PlattScaler: Brier antes=%.4f | después=%.4f | mejora=%.4f",
            bs_before, bs_after, bs_before - bs_after,
        )
        return self

    def transform(self, raw_probs: FloatArray) -> FloatArray:
        if not self._fitted:
            raise NotFittedError("PlattScaler no ha sido entrenado")
        raw_clipped = np.clip(raw_probs, EPSILON, 1 - EPSILON)
        log_odds = np.log(raw_clipped / (1 - raw_clipped)).reshape(-1, 1)
        return self._lr.predict_proba(log_odds)[:, 1]


# ─────────────────────────────────────────────────────────────────────────────
# Isotonic Regression
# ─────────────────────────────────────────────────────────────────────────────

class IsotonicCalibrator(Calibrator):
    """
    Isotonic Regression Calibration.

    Aprende una función monótonamente creciente f tal que:
      P_calibrated = f(P_raw)

    Ventajas: No paramétrica, puede ajustar formas complejas de error.
    Desventajas: Tiende a overfitting con pocos datos. Requiere más muestras.

    Cuándo usar: Más de 200 muestras de validación, errores no lineales.

    Referencia: Zadrozny & Elkan (2002), "Transforming classifier scores
    into accurate multiclass probability estimates."
    """

    name = "isotonic"

    def __init__(self) -> None:
        self._ir: IsotonicRegression | None = None

    def fit(self, raw_probs: FloatArray, outcomes: FloatArray) -> "IsotonicCalibrator":
        if len(raw_probs) < 100:
            raise CalibrationError("Isotonic Calibration requiere mínimo 100 muestras")

        self._ir = IsotonicRegression(out_of_bounds="clip")
        self._ir.fit(raw_probs, outcomes.astype(float))
        self._fitted = True

        calibrated = self.transform(raw_probs)
        bs_before = float(brier_score_loss(outcomes, raw_probs))
        bs_after = float(brier_score_loss(outcomes, calibrated))
        logger.info(
            "IsotonicCalibrator: Brier antes=%.4f | después=%.4f | mejora=%.4f",
            bs_before, bs_after, bs_before - bs_after,
        )
        return self

    def transform(self, raw_probs: FloatArray) -> FloatArray:
        if not self._fitted:
            raise NotFittedError("IsotonicCalibrator no ha sido entrenado")
        result = self._ir.transform(raw_probs)
        return np.clip(result, EPSILON, 1 - EPSILON)


# ─────────────────────────────────────────────────────────────────────────────
# Temperature Scaling
# ─────────────────────────────────────────────────────────────────────────────

class TemperatureScaler(Calibrator):
    """
    Temperature Scaling.

    Aprende T > 0 tal que:
      P_calibrated = softmax(logits / T)

    En el caso binario:
      logit = log(p / (1-p))
      P_calibrated = sigmoid(logit / T)

    T > 1 → suaviza (reduce confianza) → corrige overconfidence.
    T < 1 → amplifica (aumenta confianza) → corrige underconfidence.
    T = 1 → sin cambio.

    Ventajas: Solo un parámetro. No afecta la accuracy, solo la calibración.
    Cuándo usar: Cuando el modelo tiene sobreconfianza uniforme.

    Optimización: Minimiza NLL (cross-entropy) sobre validación.
    """

    name = "temperature"

    def __init__(self) -> None:
        self.temperature: float = 1.0

    def fit(self, raw_probs: FloatArray, outcomes: FloatArray) -> "TemperatureScaler":
        from scipy.optimize import minimize_scalar

        def nll(T: float) -> float:
            if T <= 0:
                return 1e10
            calibrated = self._apply_temperature(raw_probs, T)
            calibrated = np.clip(calibrated, EPSILON, 1 - EPSILON)
            return -float(
                np.mean(outcomes * np.log(calibrated) + (1 - outcomes) * np.log(1 - calibrated))
            )

        result = minimize_scalar(nll, bounds=(0.1, 10.0), method="bounded")
        self.temperature = float(result.x)
        self._fitted = True

        logger.info(
            "TemperatureScaler: T=%.4f | Brier antes=%.4f | después=%.4f",
            self.temperature,
            float(brier_score_loss(outcomes, raw_probs)),
            float(brier_score_loss(outcomes, self.transform(raw_probs))),
        )
        return self

    def transform(self, raw_probs: FloatArray) -> FloatArray:
        if not self._fitted:
            raise NotFittedError("TemperatureScaler no ha sido entrenado")
        return self._apply_temperature(raw_probs, self.temperature)

    @staticmethod
    def _apply_temperature(probs: FloatArray, T: float) -> FloatArray:
        clipped = np.clip(probs, EPSILON, 1 - EPSILON)
        logits = np.log(clipped / (1 - clipped))
        scaled_logits = logits / T
        return 1.0 / (1.0 + np.exp(-scaled_logits))


# ─────────────────────────────────────────────────────────────────────────────
# Multi-class calibration (para 1X2 simultáneo)
# ─────────────────────────────────────────────────────────────────────────────

class MulticlassCalibrator:
    """
    Calibración para 3 clases simultáneas (1X2 del fútbol).

    Enfoque: calibrar cada mercado por separado y luego renormalizar
    para garantizar que home_win + draw + away_win == 1.0.

    Alternativa más correcta (Dirichlet calibration) es más compleja
    e innecesaria para el MVP.
    """

    def __init__(self, method: str = "isotonic") -> None:
        assert method in ("platt", "isotonic", "temperature"), f"Unknown method: {method}"
        self.method = method
        self._calibrators: dict[str, Calibrator] = {}
        self._fitted = False

    def _make_calibrator(self) -> Calibrator:
        return {"platt": PlattScaler, "isotonic": IsotonicCalibrator, "temperature": TemperatureScaler}[self.method]()

    def fit(
        self,
        home_probs: FloatArray,
        draw_probs: FloatArray,
        away_probs: FloatArray,
        home_wins: FloatArray,
        draws: FloatArray,
        away_wins: FloatArray,
    ) -> "MulticlassCalibrator":
        """
        Entrena un calibrador por cada mercado.

        IMPORTANTE: usar solo datos de VALIDACIÓN (no entrenamiento)
        para evitar overfitting.
        """
        for name, probs, outcomes in [
            ("home_win", home_probs, home_wins),
            ("draw", draw_probs, draws),
            ("away_win", away_probs, away_wins),
        ]:
            cal = self._make_calibrator()
            try:
                cal.fit(probs, outcomes)
                self._calibrators[name] = cal
                logger.info("Fitted calibrator for %s", name)
            except CalibrationError as e:
                logger.warning("Calibration failed for %s: %s", name, e)
                self._calibrators[name] = None

        self._fitted = True
        return self

    def transform(
        self,
        home_probs: FloatArray,
        draw_probs: FloatArray,
        away_probs: FloatArray,
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """
        Aplica calibración y renormaliza.

        Si un calibrador no está disponible, retorna las probs originales.
        """
        if not self._fitted:
            raise NotFittedError("MulticlassCalibrator no ha sido entrenado")

        def apply(name: str, probs: FloatArray) -> FloatArray:
            cal = self._calibrators.get(name)
            return cal.transform(probs) if cal else probs

        cal_home = apply("home_win", home_probs)
        cal_draw = apply("draw", draw_probs)
        cal_away = apply("away_win", away_probs)

        # Renormalizar para garantizar suma == 1.0
        total = cal_home + cal_draw + cal_away
        total = np.maximum(total, EPSILON)

        return cal_home / total, cal_draw / total, cal_away / total

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        for name, cal in self._calibrators.items():
            if cal is not None:
                cal.save(path / f"{name}_{self.method}.pkl")
        # Guardar metadata
        with open(path / "meta.pkl", "wb") as f:
            pickle.dump({"method": self.method, "fitted": self._fitted}, f)

    @classmethod
    def load(cls, path: Path) -> "MulticlassCalibrator":
        with open(path / "meta.pkl", "rb") as f:
            meta = pickle.load(f)
        obj = cls(method=meta["method"])
        cal_classes = {"platt": PlattScaler, "isotonic": IsotonicCalibrator, "temperature": TemperatureScaler}
        cal_cls = cal_classes[meta["method"]]
        for name in ("home_win", "draw", "away_win"):
            cal_path = path / f"{name}_{meta['method']}.pkl"
            if cal_path.exists():
                obj._calibrators[name] = cal_cls.load(cal_path)
        obj._fitted = True
        return obj


# ─────────────────────────────────────────────────────────────────────────────
# Evaluación comparativa
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class CalibrationComparison:
    """Compara calibración antes y después."""
    market: str
    ece_before: float
    ece_after: float
    brier_before: float
    brier_after: float
    improvement_pct: float  # (brier_before - brier_after) / brier_before * 100

    def __str__(self) -> str:
        sign = "✅" if self.improvement_pct > 0 else "❌"
        return (
            f"{sign} {self.market}: ECE {self.ece_before:.4f}→{self.ece_after:.4f} | "
            f"Brier {self.brier_before:.4f}→{self.brier_after:.4f} "
            f"({self.improvement_pct:+.1f}%)"
        )


def evaluate_calibration(
    raw_probs: FloatArray,
    calibrated_probs: FloatArray,
    outcomes: FloatArray,
    market: str = "home_win",
    n_bins: int = 10,
) -> CalibrationComparison:
    """Compara el error de calibración antes y después."""
    from .metrics import compute_ece

    ece_before = compute_ece(raw_probs, outcomes, n_bins)
    ece_after = compute_ece(calibrated_probs, outcomes, n_bins)
    bs_before = float(brier_score_loss(outcomes, raw_probs))
    bs_after = float(brier_score_loss(outcomes, calibrated_probs))
    improvement = (bs_before - bs_after) / max(bs_before, EPSILON) * 100

    return CalibrationComparison(
        market=market,
        ece_before=ece_before,
        ece_after=ece_after,
        brier_before=bs_before,
        brier_after=bs_after,
        improvement_pct=improvement,
    )
