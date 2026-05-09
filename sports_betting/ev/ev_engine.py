from dataclasses import dataclass
from typing import List
from sports_betting.schemas import EdgeResult

@dataclass
class EVResult:
    ev_per_bet: float
    is_positive_ev: bool
    ev_ranking_score: float

class EVEngine:
    """
    Calcula el Expected Value (EV) explícito y ranquea las apuestas.
    """
    
    def calculate_ev(self, probability: float, decimal_odds: float, confidence: float) -> EVResult:
        """
        EV = (Probability * Decimal Odds) - 1
        Si el EV > 0, es matemáticamente rentable en el largo plazo.
        """
        ev = (probability * decimal_odds) - 1.0
        
        # Ranking Score penaliza la varianza y baja calidad de datos
        ev_ranking_score = ev * confidence
        
        return EVResult(
            ev_per_bet=ev,
            is_positive_ev=(ev > 0),
            ev_ranking_score=ev_ranking_score
        )
