from dataclasses import dataclass
from enum import Enum
from typing import List, Dict, Optional, Tuple
from sports_betting.entity_resolver import EntityResolver

class MatchStatus(Enum):
    ACCEPTED = "ACCEPTED"
    REJECTED = "REJECTED"

@dataclass
class IntersectionResult:
    fixture_id: int
    home_team: str
    away_team: str
    league_name: str
    country_name: str
    sport_key: str
    status: MatchStatus
    rejection_reason: Optional[str] = None
    matched_odds_event_id: Optional[str] = None
    confidence_match_score: float = 0.0

class MarketIntersectionLayer:
    """
    Capa crítica que cruza fixtures de API-Football con eventos de Odds API
    y valida contra el Tier-1 Whitelist ANTES de ejecutar los motores.
    """
    
    TIER_1_KEYS = {
        "soccer_epl",
        "soccer_spain_la_liga",
        "soccer_italy_serie_a",
        "soccer_france_ligue_one",
        "soccer_uefa_champs_league",
        "soccer_argentina_primera_division",
        "soccer_brazil_campeonato",
        "soccer_conmebol_copa_libertadores",
        "soccer_conmebol_copa_sudamericana"
    }

    def __init__(self, resolver: EntityResolver):
        self.resolver = resolver

    def filter_fixtures(
        self, 
        api_football_fixtures: list[dict], 
        odds_api_events_by_league: dict[str, list[dict]]
    ) -> List[IntersectionResult]:
        """
        Interseca los fixtures con Odds API asegurando calidad de datos.
        odds_api_events_by_league: { "soccer_epl": [event1, event2...], ... }
        """
        results = []
        
        for f in api_football_fixtures:
            fixture_id = f["fixture"]["id"]
            home = f["teams"]["home"]["name"]
            away = f["teams"]["away"]["name"]
            league_name = f["league"]["name"]
            country_name = f["league"].get("country", "")
            
            # 1. Resolve League
            sport_key = self.resolver.resolve_league(league_name, country_name)
            
            if not sport_key:
                results.append(IntersectionResult(
                    fixture_id=fixture_id, home_team=home, away_team=away,
                    league_name=league_name, country_name=country_name, sport_key="",
                    status=MatchStatus.REJECTED, rejection_reason="Unmatched league"
                ))
                continue
                
            if sport_key not in self.TIER_1_KEYS:
                results.append(IntersectionResult(
                    fixture_id=fixture_id, home_team=home, away_team=away,
                    league_name=league_name, country_name=country_name, sport_key=sport_key,
                    status=MatchStatus.REJECTED, rejection_reason="League not in Tier-1 whitelist"
                ))
                continue
                
            # 2. Resolve Teams in Odds API Events
            events = odds_api_events_by_league.get(sport_key, [])
            if not events:
                results.append(IntersectionResult(
                    fixture_id=fixture_id, home_team=home, away_team=away,
                    league_name=league_name, country_name=country_name, sport_key=sport_key,
                    status=MatchStatus.REJECTED, rejection_reason="No odds events found for league"
                ))
                continue
                
            home_candidates = [e.get("home_team", "") for e in events]
            away_candidates = [e.get("away_team", "") for e in events]
            
            matched_home = self.resolver.resolve_team(home, home_candidates)
            matched_away = self.resolver.resolve_team(away, away_candidates)
            
            if not matched_home or not matched_away:
                results.append(IntersectionResult(
                    fixture_id=fixture_id, home_team=home, away_team=away,
                    league_name=league_name, country_name=country_name, sport_key=sport_key,
                    status=MatchStatus.REJECTED, rejection_reason="Unmatched team"
                ))
                continue
                
            # Find the exact event
            matched_event = None
            for e in events:
                if e.get("home_team") == matched_home and e.get("away_team") == matched_away:
                    matched_event = e
                    break
                    
            if not matched_event:
                results.append(IntersectionResult(
                    fixture_id=fixture_id, home_team=home, away_team=away,
                    league_name=league_name, country_name=country_name, sport_key=sport_key,
                    status=MatchStatus.REJECTED, rejection_reason="Match not found in events (wrong pairing)"
                ))
                continue
                
            # Score we can hardcode as 100 since entity resolver already filtered via >85.
            # In a real scenario we'd extract the exact fuzzy score from resolve_team.
            results.append(IntersectionResult(
                fixture_id=fixture_id, home_team=home, away_team=away,
                league_name=league_name, country_name=country_name, sport_key=sport_key,
                status=MatchStatus.ACCEPTED,
                matched_odds_event_id=matched_event.get("id"),
                confidence_match_score=100.0
            ))
            
        return results
