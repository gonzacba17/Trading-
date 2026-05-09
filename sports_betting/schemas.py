"""
schemas.py — Contratos de datos del sistema.

Reglas de diseño:
  1. TODOS los outputs matemáticos pasan por aquí.
  2. Ningún campo numérico crítico acepta None cuando la decisión es BET.
  3. model_validator garantiza coherencia entre campos relacionados.
  4. Los schemas son la única fuente de verdad sobre la forma de los datos.

Python 3.12 | Pydantic v2
"""

from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum
from typing import Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


# ─────────────────────────────────────────────────────────────────────────────
# Custom types
# ─────────────────────────────────────────────────────────────────────────────

Probability = Annotated[float, Field(ge=0.0, le=1.0)]
DecimalOdds = Annotated[float, Field(gt=1.0, le=1000.0)]
Percentage = Annotated[float, Field(ge=-1.0, le=1.0)]


# ─────────────────────────────────────────────────────────────────────────────
# Enums
# ─────────────────────────────────────────────────────────────────────────────

class BettingAction(StrEnum):
    BET = "Bet"
    SKIP = "Skip"
    WAIT = "Wait"  # Mejores odds esperadas


class Market(StrEnum):
    HOME_WIN = "1"
    DRAW = "X"
    AWAY_WIN = "2"
    OVER_25 = "Over 2.5"
    UNDER_25 = "Under 2.5"
    BTTS_YES = "BTTS Yes"
    BTTS_NO = "BTTS No"
    DNB_HOME = "DNB Home"   # Draw No Bet
    DNB_AWAY = "DNB Away"
    AH_HOME = "AH Home"    # Asian Handicap
    AH_AWAY = "AH Away"


class MatchResult(StrEnum):
    HOME_WIN = "1"
    DRAW = "X"
    AWAY_WIN = "2"


class BetResult(StrEnum):
    WIN = "win"
    LOSS = "loss"
    PUSH = "push"
    PENDING = "pending"
    VOID = "void"


class RiskTier(StrEnum):
    LOW = "Low"        # stake_pct < 1.5%
    MEDIUM = "Medium"  # 1.5% – 3%
    HIGH = "High"      # > 3%


class DataQuality(StrEnum):
    HIGH = "high"      # xG data + Elo calibrado + odds en tiempo real
    MEDIUM = "medium"  # Algún dato estimado
    LOW = "low"        # Sin xG, Elo default, odds históricas


# ─────────────────────────────────────────────────────────────────────────────
# Input schemas
# ─────────────────────────────────────────────────────────────────────────────

class MatchRequest(BaseModel):
    """Input público del sistema. Punto de entrada validado."""

    model_config = ConfigDict(str_strip_whitespace=True, frozen=True)

    home_team: str = Field(min_length=2, max_length=100)
    away_team: str = Field(min_length=2, max_length=100)
    competition: str = Field(min_length=2, max_length=100)
    match_date: date
    bankroll: float | None = Field(default=None, gt=0.0, le=10_000_000.0)

    @model_validator(mode="after")
    def teams_are_different(self) -> MatchRequest:
        if self.home_team.lower() == self.away_team.lower():
            raise ValueError("home_team y away_team deben ser distintos")
        return self


class TeamFeatures(BaseModel):
    """Features de un equipo calculadas por FeatureEngine. Inmutable."""

    model_config = ConfigDict(frozen=True)

    team_name: str
    is_home: bool

    # xG features (últimos N partidos ponderados)
    xg_for_avg: float = Field(ge=0.0, le=10.0)    # xG generado
    xg_against_avg: float = Field(ge=0.0, le=10.0) # xG concedido

    # Resultados reales (para cross-validation vs xG)
    goals_for_avg: float = Field(ge=0.0, le=10.0)
    goals_against_avg: float = Field(ge=0.0, le=10.0)

    # Elo
    elo_rating: float = Field(ge=500.0, le=2500.0)

    # Form
    points_per_game: float = Field(ge=0.0, le=3.0)  # últimos 5 partidos
    win_rate_last5: float = Field(ge=0.0, le=1.0)

    # Contexto
    rest_days: int = Field(ge=0, le=365)
    is_neutral_venue: bool = False

    # Calidad del dato
    data_quality: DataQuality = DataQuality.MEDIUM
    sample_size: int = Field(ge=0, description="Partidos usados para calcular las medias")

    @field_validator("xg_for_avg", "xg_against_avg")
    @classmethod
    def xg_not_extreme(cls, v: float) -> float:
        if v > 5.0:
            # xG > 5 por partido es físicamente posible pero rarísimo
            # Log warning pero no rechazar (puede ser un equipo muy dominante)
            import logging
            logging.getLogger(__name__).warning("xG extremo detectado: %.2f", v)
        return round(v, 4)


class MatchFeatures(BaseModel):
    """Features completas del partido. Output de FeatureEngine."""

    model_config = ConfigDict(frozen=True)

    home: TeamFeatures
    away: TeamFeatures

    # Contexto del partido
    competition: str
    match_date: date
    is_high_stakes: bool = False   # Final, playoff, descenso
    is_neutral_venue: bool = False

    # Head-to-head (últimos N partidos)
    h2h_home_win_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    h2h_avg_goals: float | None = Field(default=None, ge=0.0, le=15.0)

    @model_validator(mode="after")
    def venue_consistency(self) -> MatchFeatures:
        if self.is_neutral_venue != self.home.is_neutral_venue:
            raise ValueError("is_neutral_venue inconsistente entre MatchFeatures y TeamFeatures.home")
        return self


# ─────────────────────────────────────────────────────────────────────────────
# Probability schemas
# ─────────────────────────────────────────────────────────────────────────────

class ProbabilityResult(BaseModel):
    """
    Output del ProbabilityEngine. Siempre válido matemáticamente.

    Invariantes garantizados:
      home_win + draw + away_win == 1.0  (±1e-6)
      over_25 + under_25 == 1.0          (±1e-6)
      btts_yes + btts_no == 1.0          (±1e-6)
      Todos los valores en [0.0, 1.0]
    """

    model_config = ConfigDict(frozen=True)

    # Mercados 1X2
    home_win: Probability
    draw: Probability
    away_win: Probability

    # Mercados de goles
    over_25: Probability
    under_25: Probability
    btts_yes: Probability
    btts_no: Probability

    # Lambdas Poisson (para auditoría y debugging)
    lambda_home: float = Field(ge=0.0, description="xG esperado del local")
    lambda_away: float = Field(ge=0.0, description="xG esperado del visitante")

    # Metadatos del modelo
    model_version: str
    poisson_weight: float = Field(ge=0.0, le=1.0)
    elo_weight: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    data_quality: DataQuality

    @model_validator(mode="after")
    def probabilities_are_valid(self) -> ProbabilityResult:
        # 1X2 suma a 1
        total_1x2 = self.home_win + self.draw + self.away_win
        if abs(total_1x2 - 1.0) > 1e-5:
            raise ValueError(
                f"1X2 probabilities sum to {total_1x2:.8f}, expected 1.0"
            )
        # O/U suma a 1
        total_ou = self.over_25 + self.under_25
        if abs(total_ou - 1.0) > 1e-5:
            raise ValueError(f"O/U probabilities sum to {total_ou:.8f}")
        # BTTS suma a 1
        total_btts = self.btts_yes + self.btts_no
        if abs(total_btts - 1.0) > 1e-5:
            raise ValueError(f"BTTS probabilities sum to {total_btts:.8f}")
        # Pesos suman a 1
        if abs(self.poisson_weight + self.elo_weight - 1.0) > 1e-5:
            raise ValueError("poisson_weight + elo_weight must equal 1.0")
        return self

    def for_market(self, market: Market) -> float:
        """Retorna la probabilidad del modelo para un mercado dado."""
        mapping: dict[Market, float] = {
            Market.HOME_WIN: self.home_win,
            Market.DRAW: self.draw,
            Market.AWAY_WIN: self.away_win,
            Market.OVER_25: self.over_25,
            Market.UNDER_25: self.under_25,
            Market.BTTS_YES: self.btts_yes,
            Market.BTTS_NO: self.btts_no,
        }
        if market not in mapping:
            raise KeyError(f"Market {market} not in ProbabilityResult")
        return mapping[market]

    def as_dict(self) -> dict[str, float]:
        return {
            "home_win": self.home_win,
            "draw": self.draw,
            "away_win": self.away_win,
            "over_25": self.over_25,
            "under_25": self.under_25,
            "btts_yes": self.btts_yes,
            "btts_no": self.btts_no,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Odds schemas
# ─────────────────────────────────────────────────────────────────────────────

class BookmakerLine(BaseModel):
    """Odds de un bookmaker para el mercado 1X2."""

    model_config = ConfigDict(frozen=True)

    bookmaker_key: str
    bookmaker_name: str
    home_odds: DecimalOdds
    draw_odds: DecimalOdds
    away_odds: DecimalOdds
    fetched_at: datetime

    @model_validator(mode="after")
    def overround_is_realistic(self) -> BookmakerLine:
        overround = self.overround
        if overround < 0.0:
            raise ValueError(
                f"Overround negativo ({overround:.4f}): odds incoherentes"
            )
        if overround > 0.30:
            raise ValueError(
                f"Overround {overround:.1%} > 30%: datos sospechosos (bookmaker={self.bookmaker_key})"
            )
        return self

    @property
    def overround(self) -> float:
        return (1/self.home_odds + 1/self.draw_odds + 1/self.away_odds) - 1.0

    def fair_probabilities(self) -> tuple[float, float, float]:
        """Elimina el margen del libro. Método: normalización por suma."""
        raw_home = 1.0 / self.home_odds
        raw_draw = 1.0 / self.draw_odds
        raw_away = 1.0 / self.away_odds
        total = raw_home + raw_draw + raw_away
        return raw_home / total, raw_draw / total, raw_away / total


class MarketSnapshot(BaseModel):
    """
    Snapshot de odds de todos los bookmakers para un partido.
    Inmutable una vez creado.
    """

    model_config = ConfigDict(frozen=True)

    event_id: str
    home_team: str
    away_team: str
    competition: str
    commence_time: datetime
    lines: list[BookmakerLine]
    fetched_at: datetime

    @model_validator(mode="after")
    def has_at_least_one_line(self) -> MarketSnapshot:
        if not self.lines:
            raise ValueError("MarketSnapshot requiere al menos una línea de bookmaker")
        return self

    def sharp_line(self) -> BookmakerLine:
        """
        Retorna la línea más eficiente (menor overround).
        Pinnacle es preferido si está disponible.
        """
        pinnacle = next(
            (l for l in self.lines if "pinnacle" in l.bookmaker_key.lower()), None
        )
        return pinnacle or min(self.lines, key=lambda l: l.overround)

    def best_odds_for(self, market: Market) -> tuple[float, str]:
        """
        Retorna (mejor_odds, bookmaker_key) para un mercado dado.
        Solo para mercados 1X2.
        """
        attr_map = {
            Market.HOME_WIN: "home_odds",
            Market.DRAW: "draw_odds",
            Market.AWAY_WIN: "away_odds",
        }
        if market not in attr_map:
            raise ValueError(f"best_odds_for solo soporta mercados 1X2, no {market}")
        attr = attr_map[market]
        best_line = max(self.lines, key=lambda l: getattr(l, attr))
        return getattr(best_line, attr), best_line.bookmaker_key


class EdgeResult(BaseModel):
    """Resultado del análisis de edge para un mercado específico."""

    model_config = ConfigDict(frozen=True)

    market: Market
    model_probability: Probability
    fair_implied_prob: Probability    # Sin margen del libro
    raw_implied_prob: Probability     # Con margen incluido
    best_odds: DecimalOdds
    best_bookmaker: str
    sharp_odds: DecimalOdds           # Odds del sharp book (Pinnacle o menor overround)
    sharp_bookmaker: str
    edge: float = Field(ge=-1.0, le=1.0)
    expected_value: float = Field(ge=-1.0, le=10.0)
    overround: float = Field(ge=0.0, le=0.30)

    @field_validator("edge")
    @classmethod
    def edge_not_extreme(cls, v: float) -> float:
        if abs(v) > 0.30:
            raise ValueError(
                f"Edge {v:.1%} fuera del rango realista [-30%, +30%]. "
                "Verificar probabilidades del modelo y odds."
            )
        return round(v, 6)

    @field_validator("expected_value")
    @classmethod
    def ev_not_extreme(cls, v: float) -> float:
        if v > 1.0:
            raise ValueError(
                f"EV {v:.1%} > 100%: imposible en condiciones normales. Verificar datos."
            )
        return round(v, 6)

    @property
    def has_value(self) -> bool:
        """Criterio mínimo de value: edge >= 2% y EV > 0."""
        return self.edge >= 0.02 and self.expected_value > 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Risk schemas
# ─────────────────────────────────────────────────────────────────────────────

class BankrollConfig(BaseModel):
    """Configuración de gestión de riesgo. Inmutable."""

    model_config = ConfigDict(frozen=True)

    total_bankroll: float = Field(gt=0.0)
    kelly_fraction: float = Field(gt=0.0, le=1.0, default=0.25)  # Kelly/4
    max_stake_pct: float = Field(gt=0.0, le=0.10, default=0.04)  # Max 4%
    min_stake_pct: float = Field(gt=0.0, le=0.02, default=0.005) # Min 0.5%
    max_daily_exposure_pct: float = Field(gt=0.0, le=0.20, default=0.10)
    drawdown_threshold: float = Field(gt=0.0, le=0.50, default=0.15)
    min_edge: float = Field(ge=0.005, le=0.20, default=0.02)      # 2% mínimo
    min_confidence: float = Field(ge=0.40, le=1.0, default=0.60)

    @model_validator(mode="after")
    def min_less_than_max(self) -> BankrollConfig:
        if self.min_stake_pct >= self.max_stake_pct:
            raise ValueError("min_stake_pct debe ser menor que max_stake_pct")
        return self


class StakeResult(BaseModel):
    """Output del RiskEngine. Siempre coherente."""

    model_config = ConfigDict(frozen=True)

    should_bet: bool
    stake_pct: float = Field(ge=0.0, le=0.10)
    stake_amount: float = Field(ge=0.0)
    kelly_full: float                          # Para auditoría
    kelly_fractional: float                    # kelly_full * kelly_fraction
    risk_tier: RiskTier | None
    skip_reason: str | None

    # Desglose para auditoría
    edge_check_passed: bool
    ev_check_passed: bool
    confidence_check_passed: bool
    drawdown_protection_active: bool = False

    @model_validator(mode="after")
    def bet_is_internally_consistent(self) -> StakeResult:
        if self.should_bet:
            if self.stake_amount <= 0:
                raise ValueError("should_bet=True requiere stake_amount > 0")
            if self.stake_pct <= 0:
                raise ValueError("should_bet=True requiere stake_pct > 0")
            if self.risk_tier is None:
                raise ValueError("should_bet=True requiere risk_tier")
        else:
            if self.skip_reason is None:
                raise ValueError("should_bet=False requiere skip_reason")
        return self


# ─────────────────────────────────────────────────────────────────────────────
# LLM output schema (lo único que el LLM puede generar)
# ─────────────────────────────────────────────────────────────────────────────

class QualitativeContext(BaseModel):
    """
    Output del LLM layer. Estrictamente cualitativo.
    El LLM NO puede modificar ningún valor numérico calculado por los engines.
    Solo puede proporcionar el campo `confidence_adjustment` con límite estricto.
    """

    model_config = ConfigDict(str_strip_whitespace=True)

    injury_summary: str = Field(
        default="",
        max_length=600,
        description="Impacto de bajas y lesiones en el partido.",
    )
    narrative_factors: list[str] = Field(
        default_factory=list,
        max_length=5,
        description="Factores cualitativos no capturados en estadísticas.",
    )
    anomaly_flags: list[str] = Field(
        default_factory=list,
        max_length=5,
        description="Inconsistencias entre narrativa y señal matemática.",
    )
    news_summary: str = Field(default="", max_length=400)
    confidence_adjustment: float = Field(
        default=0.0,
        ge=-0.20,
        le=0.20,
        description=(
            "Ajuste de confianza SOLO por factores cualitativos graves. "
            "Rango estricto [-0.20, +0.20]. 0.0 si no hay factores significativos."
        ),
    )
    llm_model_used: str = Field(default="unknown")
    analysis_tokens: int = Field(default=0, ge=0)

    @field_validator("narrative_factors", "anomaly_flags", mode="before")
    @classmethod
    def truncate_lists(cls, v: list) -> list:
        return v[:5] if isinstance(v, list) else v


# ─────────────────────────────────────────────────────────────────────────────
# Final output schema
# ─────────────────────────────────────────────────────────────────────────────

class AnalysisResult(BaseModel):
    """
    Output final del sistema. Lo que el usuario recibe.

    Arquitectura de campos:
      - Matemáticos (de engines): nunca None si action == BET
      - Cualitativos (del LLM): siempre opcionales, nunca bloquean

    Este schema es el contrato público del sistema.
    Cambios aquí son breaking changes.
    """

    model_config = ConfigDict(frozen=True)

    # Identificación
    home_team: str
    away_team: str
    competition: str
    match_date: date

    # Decisión
    action: BettingAction
    market: Market | None = None
    selection_description: str | None = None  # Texto para el usuario

    # Probabilidades del modelo (siempre presentes)
    model_probs: ProbabilityResult

    # Edge analysis (None solo si no hay odds disponibles)
    edge_result: EdgeResult | None = None

    # Stake (None solo si action != BET)
    stake_result: StakeResult | None = None

    # Contexto cualitativo del LLM
    qualitative_context: QualitativeContext | None = None

    # Metadatos de auditoría
    skip_reason: str | None = None
    analysis_timestamp: datetime
    pipeline_version: str = "1.0.0"
    total_latency_ms: float = 0.0

    @model_validator(mode="after")
    def bet_is_complete(self) -> AnalysisResult:
        if self.action == BettingAction.BET:
            if self.market is None:
                raise ValueError("BET requiere market")
            if self.edge_result is None:
                raise ValueError("BET requiere edge_result")
            if self.stake_result is None:
                raise ValueError("BET requiere stake_result")
            if not self.edge_result.has_value:
                raise ValueError(
                    f"BET con edge {self.edge_result.edge:.1%} < 2%: inconsistencia lógica"
                )
            if not self.stake_result.should_bet:
                raise ValueError("BET pero StakeResult.should_bet=False: inconsistencia")
        return self

    def to_report(self) -> str:
        """Reporte legible para el usuario. Sin datos matemáticos internos expuestos."""
        lines = [
            "═" * 50,
            f"  {self.home_team} vs {self.away_team}",
            f"  {self.competition} | {self.match_date}",
            "═" * 50,
            f"\n  📌 ACCIÓN: {self.action.value.upper()}",
        ]
        if self.action == BettingAction.BET and self.edge_result and self.stake_result:
            er = self.edge_result
            sr = self.stake_result
            lines += [
                "",
                "  ┌─ ANÁLISIS MATEMÁTICO ──────────────────────┐",
                f"  │ Selección:      {self.selection_description}",
                f"  │ Odds:           {er.best_odds} ({er.best_bookmaker})",
                f"  │ Model Prob:     {er.model_probability:.1%}",
                f"  │ Market Fair:    {er.fair_implied_prob:.1%}",
                f"  │ Edge:           {er.edge:.1%}",
                f"  │ EV:             {er.expected_value:.1%}",
                f"  │ Stake:          {sr.stake_pct:.1%} | ${sr.stake_amount:.2f}",
                f"  │ Kelly:          {sr.kelly_full:.1%} full → {sr.kelly_fractional:.1%} fractional",
                f"  │ Riesgo:         {sr.risk_tier.value if sr.risk_tier else 'N/A'}",
                f"  │ Confianza:      {self.model_probs.confidence:.0%}",
                "  └────────────────────────────────────────────┘",
            ]
        if self.qualitative_context:
            qc = self.qualitative_context
            if qc.injury_summary:
                lines += ["", f"  🏥 LESIONES", f"  {qc.injury_summary}"]
            if qc.narrative_factors:
                lines += ["", "  📋 FACTORES CLAVE"]
                for f in qc.narrative_factors:
                    lines.append(f"  • {f}")
            if qc.anomaly_flags:
                lines += ["", "  ⚠️  ANOMALÍAS"]
                for flag in qc.anomaly_flags:
                    lines.append(f"  • {flag}")
        if self.skip_reason:
            lines += ["", f"  ℹ️  {self.skip_reason}"]
        lines += [
            "",
            f"  ⏱  {self.total_latency_ms:.0f}ms | {self.pipeline_version}",
            "",
        ]
        return "\n".join(lines)
