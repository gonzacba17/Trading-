"""
probability_engine.py — Motor probabilístico determinístico.

Modelo: Poisson independiente + Elo blend.
  - Poisson calcula P(score_matrix) usando lambda estimado por xG.
  - Elo provee probabilidades de fuerza relativa a largo plazo.
  - Blend ponderado: 70% Poisson + 30% Elo (configurable).

Garantías:
  - Output siempre pasa validación de ProbabilityResult.
  - Dado el mismo input, siempre el mismo output (determinístico).
  - Ningún LLM involucrado.

Python 3.12 | sin dependencias externas (solo stdlib + math)
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from functools import lru_cache

from .schemas import (
    DataQuality,
    MatchFeatures,
    ProbabilityResult,
    TeamFeatures,
)

logger = logging.getLogger(__name__)

_TRUNCATION = 12       # Máx goles por equipo en la suma de Poisson
_LEAGUE_AVG_XGA = 1.15  # xGA promedio en top-5 ligas europeas (calibrar por liga)


# ─────────────────────────────────────────────────────────────────────────────
# Exceptions
# ─────────────────────────────────────────────────────────────────────────────

class ProbabilityEngineError(Exception):
    """Error base del probability engine."""


class InvalidLambdaError(ProbabilityEngineError):
    """Lambda de Poisson inválido."""


class NormalizationError(ProbabilityEngineError):
    """Las probabilidades no suman a 1.0 después de normalización."""


# ─────────────────────────────────────────────────────────────────────────────
# Poisson utilities
# ─────────────────────────────────────────────────────────────────────────────

@lru_cache(maxsize=2048)
def _poisson_pmf(k: int, lam_x1000: int) -> float:
    """
    P(X=k) para X ~ Poisson(lambda).
    lam_x1000 = int(lambda * 1000) para permitir caching con lru_cache.

    Usa math.lgamma para evitar overflow en factoriales grandes.
    """
    lam = lam_x1000 / 1000.0
    if lam <= 0.0:
        return 1.0 if k == 0 else 0.0
    log_prob = k * math.log(lam) - lam - math.lgamma(k + 1)
    return math.exp(log_prob)


def _compute_score_matrix(
    lambda_home: float, lambda_away: float, truncation: int = _TRUNCATION
) -> list[list[float]]:
    """
    Genera la matriz P(home_goals=i, away_goals=j).

    Args:
        lambda_home: xG esperado del local.
        lambda_away: xG esperado del visitante.
        truncation: Máximo de goles por equipo a considerar.

    Returns:
        Matriz (truncation+1) x (truncation+1) de probabilidades.
        La suma de todos los elementos debe ser ≈ 1.0.
    """
    if lambda_home <= 0 or lambda_away <= 0:
        raise InvalidLambdaError(
            f"Lambda debe ser > 0: home={lambda_home}, away={lambda_away}"
        )

    lam_h = int(lambda_home * 1000)
    lam_a = int(lambda_away * 1000)
    n = truncation + 1

    matrix = [
        [_poisson_pmf(i, lam_h) * _poisson_pmf(j, lam_a) for j in range(n)]
        for i in range(n)
    ]
    return matrix


def _extract_1x2(matrix: list[list[float]]) -> tuple[float, float, float]:
    """Suma P(home_goals > away_goals), P(=), P(<) y normaliza."""
    home_win = draw = away_win = 0.0
    for i, row in enumerate(matrix):
        for j, p in enumerate(row):
            if i > j:
                home_win += p
            elif i == j:
                draw += p
            else:
                away_win += p
    total = home_win + draw + away_win
    if total < 0.95:
        logger.warning(
            "Suma de 1X2 = %.6f < 0.95: truncación excesiva. "
            "Aumentar _TRUNCATION o verificar lambdas.",
            total,
        )
    # Normalizar para garantizar suma exacta a 1.0
    return home_win / total, draw / total, away_win / total


def _extract_over_under(
    matrix: list[list[float]], threshold: float = 2.5
) -> tuple[float, float]:
    over = under = 0.0
    for i, row in enumerate(matrix):
        for j, p in enumerate(row):
            (over if (i + j) > threshold else under).__add__(p)
            # Evitar bug de suma in-place con floats:
            if (i + j) > threshold:
                over += p
            else:
                under += p
    total = over + under
    return over / total, under / total


def _extract_btts(matrix: list[list[float]]) -> tuple[float, float]:
    """P(BTTS Yes) = P(home_goals >= 1 AND away_goals >= 1)."""
    btts_yes = sum(
        p
        for i, row in enumerate(matrix)
        for j, p in enumerate(row)
        if i >= 1 and j >= 1
    )
    return btts_yes, 1.0 - btts_yes


# ─────────────────────────────────────────────────────────────────────────────
# Elo model
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class EloConfig:
    """Configuración del modelo Elo."""
    home_advantage: float = 65.0    # Puntos Elo adicionales por jugar de local
    k_factor: float = 20.0          # Velocidad de actualización post-partido
    default_rating: float = 1500.0


class EloModel:
    """
    Modelo Elo para fútbol.

    Limitación conocida de Elo para 1X2:
      Elo es un modelo de victoria binaria. Para incluir empates usamos
      la aproximación de Auer (2009): P(draw) ≈ 0.25 * (1 - |P(H) - P(A)|).
      No es exacta pero es la aproximación estándar para fútbol.
    """

    def __init__(self, config: EloConfig | None = None) -> None:
        self.cfg = config or EloConfig()

    def win_probability(self, rating_a: float, rating_b: float) -> float:
        """P(A vence a B) — fórmula Elo estándar."""
        return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))

    def probabilities_1x2(
        self,
        home_rating: float,
        away_rating: float,
        neutral_venue: bool = False,
    ) -> tuple[float, float, float]:
        """Retorna (P_home, P_draw, P_away) normalizadas."""
        adj_home = home_rating + (0.0 if neutral_venue else self.cfg.home_advantage)
        p_home_wins = self.win_probability(adj_home, away_rating)

        # Aproximación de empate
        draw = 0.25 * (1.0 - abs(p_home_wins - (1.0 - p_home_wins)))
        home_win = max(0.01, p_home_wins - draw / 2.0)
        away_win = max(0.01, 1.0 - home_win - draw)
        draw = max(0.01, draw)

        total = home_win + draw + away_win
        return home_win / total, draw / total, away_win / total

    def update(
        self,
        home_rating: float,
        away_rating: float,
        home_goals: int,
        away_goals: int,
        neutral_venue: bool = False,
    ) -> tuple[float, float]:
        """Actualiza ratings post-partido. Retorna (new_home, new_away)."""
        adj_home = home_rating + (0.0 if neutral_venue else self.cfg.home_advantage)
        expected = self.win_probability(adj_home, away_rating)

        actual = 1.0 if home_goals > away_goals else (0.5 if home_goals == away_goals else 0.0)
        delta = self.cfg.k_factor * (actual - expected)

        return home_rating + delta, away_rating - delta


# ─────────────────────────────────────────────────────────────────────────────
# Context adjustments (Python puro, sin LLM)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class LambdaAdjustments:
    """
    Multiplicadores sobre lambda (xG esperado).
    Todos positivos. 1.0 = sin cambio.
    Aplicados ANTES de calcular la matriz de Poisson.
    """
    home_mult: float = 1.0
    away_mult: float = 1.0

    @classmethod
    def from_features(cls, features: MatchFeatures) -> "LambdaAdjustments":
        home_mult = away_mult = 1.0

        # Fatiga: < 3 días de descanso → reducir xG ofensivo ~8%
        if features.home.rest_days < 3:
            home_mult *= 0.92
            logger.debug("Home fatigue adjustment: rest_days=%d", features.home.rest_days)
        if features.away.rest_days < 3:
            away_mult *= 0.92

        # Alta presión: partidos de playoff/final → ~10% menos goles
        if features.is_high_stakes:
            home_mult *= 0.90
            away_mult *= 0.90

        # Ventaja de local en xG (~12% más que en neutral)
        if not features.is_neutral_venue:
            home_mult *= 1.12

        return cls(home_mult=home_mult, away_mult=away_mult)


# ─────────────────────────────────────────────────────────────────────────────
# Lambda estimation
# ─────────────────────────────────────────────────────────────────────────────

def estimate_lambda(
    attack_team: TeamFeatures,
    defense_team: TeamFeatures,
    league_avg_xga: float = _LEAGUE_AVG_XGA,
) -> float:
    """
    Estima el xG esperado de attack_team contra defense_team.

    Método Dixon-Robinson simplificado:
      lambda = xg_for_attack * (xga_defense / league_avg_xga)

    La división por league_avg normaliza: si el rival tiene xGA = league_avg,
    el lambda == xg_for_attack sin modificación.

    Límite mínimo de 0.05 para evitar lambdas imposibles (0 o negativo).
    """
    if league_avg_xga <= 0:
        raise InvalidLambdaError(f"league_avg_xga debe ser > 0: {league_avg_xga}")
    raw = attack_team.xg_for_avg * (defense_team.xg_against_avg / league_avg_xga)
    return max(0.05, raw)


# ─────────────────────────────────────────────────────────────────────────────
# Confidence scoring
# ─────────────────────────────────────────────────────────────────────────────

def compute_confidence(features: MatchFeatures) -> float:
    """
    Score de confianza 0.0–1.0 basado en la calidad de los datos.

    Penalizaciones:
      - xG = 0 (no data): -0.30
      - Elo en rating default (1500): -0.15 por equipo
      - sample_size < 5 partidos: -0.15 por equipo
      - Sin datos de H2H: -0.05
    """
    score = 1.0

    for team in (features.home, features.away):
        if team.xg_for_avg == 0.0 or team.xg_against_avg == 0.0:
            score -= 0.30
        if team.elo_rating == 1500.0:
            score -= 0.15
        if team.sample_size < 5:
            score -= 0.15
            logger.debug(
                "Low sample size for %s: %d matches", team.team_name, team.sample_size
            )

    if features.h2h_home_win_rate is None:
        score -= 0.05

    return max(0.0, min(1.0, score))


def determine_data_quality(confidence: float) -> DataQuality:
    if confidence >= 0.75:
        return DataQuality.HIGH
    if confidence >= 0.45:
        return DataQuality.MEDIUM
    return DataQuality.LOW


# ─────────────────────────────────────────────────────────────────────────────
# Main engine
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ProbabilityEngineConfig:
    poisson_weight: float = 0.70
    elo_weight: float = 0.30
    truncation: int = _TRUNCATION
    league_avg_xga: float = _LEAGUE_AVG_XGA
    model_version: str = "poisson_elo_v1"

    def __post_init__(self) -> None:
        if abs(self.poisson_weight + self.elo_weight - 1.0) > 1e-6:
            raise ValueError("poisson_weight + elo_weight must equal 1.0")
        if not (0 < self.poisson_weight <= 1.0):
            raise ValueError("poisson_weight must be in (0, 1]")


class ProbabilityEngine:
    """
    Motor probabilístico principal.

    Interfaz pública:
        engine = ProbabilityEngine()
        result: ProbabilityResult = engine.calculate(match_features)

    Thread-safe: todos los métodos son stateless dado los mismos inputs.
    """

    def __init__(
        self,
        config: ProbabilityEngineConfig | None = None,
        elo_config: EloConfig | None = None,
    ) -> None:
        self._cfg = config or ProbabilityEngineConfig()
        self._elo = EloModel(elo_config)

    def calculate(self, features: MatchFeatures) -> ProbabilityResult:
        """
        Calcula probabilidades para el partido.

        Args:
            features: Features del partido validadas por FeatureEngine.

        Returns:
            ProbabilityResult siempre válido (validado por Pydantic).

        Raises:
            ProbabilityEngineError: Si los cálculos internos fallan.
            pydantic.ValidationError: Si el resultado no pasa validación.
        """
        try:
            return self._compute(features)
        except (InvalidLambdaError, NormalizationError):
            raise
        except Exception as exc:
            raise ProbabilityEngineError(
                f"Unexpected error in probability calculation: {exc}"
            ) from exc

    def _compute(self, features: MatchFeatures) -> ProbabilityResult:
        if features.home.sample_size == 0 or features.away.sample_size == 0:
            raise ProbabilityEngineError("insufficient_data")

        # 1. Lambdas base
        lambda_home = estimate_lambda(
            features.home, features.away, self._cfg.league_avg_xga
        )
        lambda_away = estimate_lambda(
            features.away, features.home, self._cfg.league_avg_xga
        )

        # 2. Ajustes contextuales
        adjustments = LambdaAdjustments.from_features(features)
        lambda_home *= adjustments.home_mult
        lambda_away *= adjustments.away_mult

        logger.info(
            "λ: home=%.3f away=%.3f | adjustments: home×%.2f away×%.2f",
            lambda_home, lambda_away,
            adjustments.home_mult, adjustments.away_mult,
        )

        # 3. Poisson score matrix
        matrix = _compute_score_matrix(lambda_home, lambda_away, self._cfg.truncation)
        p_home, p_draw, p_away = _extract_1x2(matrix)
        p_over, p_under = _extract_over_under(matrix, 2.5)
        p_btts_yes, p_btts_no = _extract_btts(matrix)

        # 4. Elo probabilities
        e_home, e_draw, e_away = self._elo.probabilities_1x2(
            features.home.elo_rating,
            features.away.elo_rating,
            features.is_neutral_venue,
        )

        # 5. Blend: suma ponderada + renormalización
        blended_home = self._cfg.poisson_weight * p_home + self._cfg.elo_weight * e_home
        blended_draw = self._cfg.poisson_weight * p_draw + self._cfg.elo_weight * e_draw
        blended_away = self._cfg.poisson_weight * p_away + self._cfg.elo_weight * e_away

        total = blended_home + blended_draw + blended_away
        if total <= 0:
            raise NormalizationError(f"Blended probabilities sum to {total}")

        # 6. Confianza y calidad
        confidence = compute_confidence(features)
        quality = determine_data_quality(confidence)

        # 7. Construir y retornar (Pydantic valida)
        result = ProbabilityResult(
            home_win=round(blended_home / total, 6),
            draw=round(blended_draw / total, 6),
            away_win=round(blended_away / total, 6),
            over_25=round(p_over, 6),
            under_25=round(p_under, 6),
            btts_yes=round(p_btts_yes, 6),
            btts_no=round(p_btts_no, 6),
            lambda_home=round(lambda_home, 4),
            lambda_away=round(lambda_away, 4),
            model_version=self._cfg.model_version,
            poisson_weight=self._cfg.poisson_weight,
            elo_weight=self._cfg.elo_weight,
            confidence=round(confidence, 4),
            data_quality=quality,
        )

        logger.info(
            "%s vs %s → 1=%.3f X=%.3f 2=%.3f | O25=%.3f | BTTS=%.3f | conf=%.2f",
            features.home.team_name, features.away.team_name,
            result.home_win, result.draw, result.away_win,
            result.over_25, result.btts_yes, result.confidence,
        )
        return result
