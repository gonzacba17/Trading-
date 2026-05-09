"""
LLM Layer — El único módulo donde se usa LLM.

Responsabilidades ÚNICAS del LLM:
  ✅ Resumir noticias e impacto de lesiones
  ✅ Detectar anomalías narrativas (motivación, contexto)
  ✅ Explicar el razonamiento de la recomendación al usuario
  ✅ Ajuste cualitativo de confianza (limitado a ±0.20)

Prohibiciones explícitas:
  ❌ Calcular probabilidades
  ❌ Calcular Kelly / stake
  ❌ Inventar odds
  ❌ Calcular edge o EV
  ❌ Tomar la decisión final de apostar o no

El LLM recibe datos ya procesados por los engines matemáticos
y su único rol es CONTEXTUALIZAR, no DECIDIR.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from .schemas import ContextAnalysis

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Prompts — Cortos, específicos, sin teatro
# ---------------------------------------------------------------------------

def build_context_prompt(
    home_team: str,
    away_team: str,
    competition: str,
    match_date: str,
    injuries_data: str,
    news_data: str,
    model_probs: dict,
    edge_outcome: str,
    edge_value: float,
) -> str:
    """
    Prompt mínimo para el LLM context layer.

    Principios de diseño:
    1. Se le da el contexto matemático (para que no lo invente).
    2. Se le pide SOLO lo que puede aportar: contexto cualitativo.
    3. Límites explícitos para el ajuste de confianza.
    4. Sin roleplay, sin "eres un experto en...", sin teatro.
    """
    return f"""Analyze this soccer match and provide qualitative context.

Match: {home_team} vs {away_team}
Competition: {competition}
Date: {match_date}

Mathematical analysis (already computed — do NOT recalculate):
- Model probabilities: Home={model_probs.get('home_win', 0):.1%}, Draw={model_probs.get('draw', 0):.1%}, Away={model_probs.get('away_win', 0):.1%}
- Detected value: {edge_outcome} with {edge_value:.1%} edge

Injuries and squad news:
{injuries_data or 'No injury data available.'}

Recent news:
{news_data or 'No recent news available.'}

Your task — provide ONLY:
1. injury_impact: How do injuries/absences affect this specific match? (max 3 sentences)
2. key_narrative_factors: Up to 3 qualitative factors not captured in stats (motivation, tactical context, etc.)
3. anomaly_flags: List any inconsistencies between the narrative and the mathematical signal. Empty list if none.
4. context_confidence_adjustment: Float in [-0.20, +0.20]. Adjust ONLY if qualitative factors strongly support or contradict the model. 0.0 if neutral.
5. news_summary: Brief summary of relevant news (max 2 sentences).

IMPORTANT:
- Do NOT recalculate probabilities or suggest odds.
- Do NOT override the mathematical recommendation.
- Be concise. No padding.
"""


# ---------------------------------------------------------------------------
# LLM Context Agent
# ---------------------------------------------------------------------------

class LLMContextAgent:
    """
    Agente LLM para análisis contextual cualitativo.

    Usa structured output para garantizar que el output sea parseable.
    Si falla, devuelve un ContextAnalysis neutral (sin ajustes).
    """

    def __init__(self, llm: Any, temperature: float = 0.1):
        """
        Args:
            llm: Instancia de LangChain ChatModel (ChatOpenAI, ChatAnthropic, etc.)
            temperature: 0.1 para máximo determinismo. El contexto cualitativo
                        tolera algo de variación, pero no mucha.
        """
        self.llm = llm
        self.temperature = temperature
        self._structured_llm = self._bind_structured()

    def _bind_structured(self) -> Optional[Any]:
        """Intenta bindear structured output. Si falla, usa free-text."""
        try:
            return self.llm.with_structured_output(ContextAnalysis)
        except (NotImplementedError, AttributeError) as e:
            logger.warning("Structured output no disponible: %s. Usando free-text.", e)
            return None

    def analyze(
        self,
        home_team: str,
        away_team: str,
        competition: str,
        match_date: str,
        injuries_data: str = "",
        news_data: str = "",
        model_probs: dict = None,
        edge_outcome: str = "N/A",
        edge_value: float = 0.0,
    ) -> ContextAnalysis:
        """
        Ejecuta el análisis contextual del LLM.

        Retorna un ContextAnalysis neutral si el LLM falla,
        para no bloquear el pipeline principal.
        """
        if model_probs is None:
            model_probs = {}

        prompt = build_context_prompt(
            home_team=home_team,
            away_team=away_team,
            competition=competition,
            match_date=match_date,
            injuries_data=injuries_data,
            news_data=news_data,
            model_probs=model_probs,
            edge_outcome=edge_outcome,
            edge_value=edge_value,
        )

        # Structured output path
        if self._structured_llm is not None:
            try:
                result = self._structured_llm.invoke(prompt)
                # Validar que el ajuste de confianza sea razonable
                if abs(result.context_confidence_adjustment) > 0.20:
                    logger.warning(
                        "LLM propuso ajuste de confianza de %.2f (fuera de rango). Clippeando a ±0.20.",
                        result.context_confidence_adjustment,
                    )
                    result.context_confidence_adjustment = max(
                        -0.20, min(0.20, result.context_confidence_adjustment)
                    )
                return result
            except Exception as e:
                logger.warning("Structured LLM falló: %s. Intentando free-text.", e)

        # Free-text fallback
        try:
            response = self.llm.invoke(prompt)
            # Intento básico de parsear si el modelo devolvió JSON
            content = response.content if hasattr(response, "content") else str(response)
            return self._parse_freetext_response(content)
        except Exception as e:
            logger.error("LLM context agent falló completamente: %s. Retornando neutral.", e)
            return self._neutral_context()

    def _parse_freetext_response(self, content: str) -> ContextAnalysis:
        """
        Intento básico de extraer ContextAnalysis de texto libre.
        Si falla, retorna contexto neutral.
        """
        try:
            import json
            # Buscar JSON en el response
            start = content.find("{")
            end = content.rfind("}") + 1
            if start >= 0 and end > start:
                data = json.loads(content[start:end])
                return ContextAnalysis(**data)
        except Exception:
            pass
        return self._neutral_context()

    @staticmethod
    def _neutral_context() -> ContextAnalysis:
        """Contexto neutral cuando el LLM no está disponible."""
        return ContextAnalysis(
            injury_impact="No injury data analyzed (LLM unavailable).",
            key_narrative_factors="No qualitative context available.",
            anomaly_flags=[],
            context_confidence_adjustment=0.0,
            news_summary="",
        )


# ---------------------------------------------------------------------------
# Explanation Generator — para el reporte final al usuario
# ---------------------------------------------------------------------------

EXPLANATION_PROMPT = """Generate a brief, clear explanation of this betting recommendation for the user.

Match: {home_team} vs {away_team} ({competition}, {match_date})
Action: {action}
{bet_details}
Qualitative context: {context}

Write 2-3 sentences explaining WHY this recommendation makes sense.
Be direct. No hedging. No "I think" or "perhaps".
If the action is Skip, explain what would need to change for this to become a value bet.
"""


class ExplanationGenerator:
    """Genera la explicación final en lenguaje natural para el usuario."""

    def __init__(self, llm: Any):
        self.llm = llm

    def generate(
        self,
        home_team: str,
        away_team: str,
        competition: str,
        match_date: str,
        action: str,
        bet_details: str = "",
        context: str = "",
    ) -> str:
        prompt = EXPLANATION_PROMPT.format(
            home_team=home_team,
            away_team=away_team,
            competition=competition,
            match_date=match_date,
            action=action,
            bet_details=bet_details,
            context=context,
        )
        try:
            response = self.llm.invoke(prompt)
            content = response.content if hasattr(response, "content") else str(response)
            return content.strip()[:400]  # Limitar longitud
        except Exception as e:
            logger.warning("ExplanationGenerator falló: %s", e)
            return f"Recommendation: {action} based on mathematical analysis."
