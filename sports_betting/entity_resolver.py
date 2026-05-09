import logging
import re
import unicodedata
from typing import Optional
from rapidfuzz import fuzz

logger = logging.getLogger(__name__)

FUZZY_THRESHOLD_TEAM = 85.0
FUZZY_THRESHOLD_LEAGUE = 80.0

def normalize_unicode(text: str) -> str:
    """Elimina acentos y convierte a minúsculas."""
    if not text:
        return ""
    text = unicodedata.normalize('NFKD', str(text)).encode('ASCII', 'ignore').decode('utf-8')
    return text.lower().strip()

class TeamNormalizer:
    # Stop words to remove for comparison (only true suffixes/prefixes)
    STOP_WORDS = re.compile(r'\b(fc|sc|cf|cd|ud|rc|afc|reserves|u21|u23|women|w|ii|b)\b', flags=re.IGNORECASE)
    
    @classmethod
    def normalize(cls, name: str) -> str:
        name = normalize_unicode(name)
        name = re.sub(r'[^\w\s]', ' ', name)
        name = cls.STOP_WORDS.sub('', name)
        return re.sub(r'\s+', ' ', name).strip()

class LeagueNormalizer:
    STOP_WORDS = re.compile(r'\b(league|liga|division|div|championship|premier|cup|superliga|primera)\b', flags=re.IGNORECASE)
    
    @classmethod
    def normalize(cls, name: str) -> str:
        name = normalize_unicode(name)
        # Convert numbers to words for common cases
        name = re.sub(r'\b1\b', 'one', name)
        name = re.sub(r'\b2\b', 'two', name)
        name = re.sub(r'\b3\b', 'three', name)
        name = re.sub(r'[^\w\s]', ' ', name)
        # We don't strip STOP_WORDS entirely because "League One" -> "One" vs "1" -> "One".
        # Rapidfuzz works better if we keep some structure or just strip them.
        # Let's strip them, but since we replaced 1->one, it will match.
        name = cls.STOP_WORDS.sub('', name)
        return re.sub(r'\s+', ' ', name).strip()

class EntityResolver:
    """Canonicalización y matching de entidades deportivas entre APIs."""
    
    def __init__(self, active_sports: list[dict]):
        self.active_sports = active_sports
        self.normalized_sports = {}
        for s in active_sports:
            key = s["key"]
            if not key.startswith("soccer_"):
                continue
            
            # Extract country from key if possible (e.g., soccer_england_league1)
            parts = key.split('_')
            country = parts[1] if len(parts) > 1 else ""
            
            norm = LeagueNormalizer.normalize(s["title"])
            self.normalized_sports[key] = {
                "raw": s["title"],
                "norm": norm,
                "country": normalize_unicode(country)
            }
            
    def resolve_league(self, api_league_name: str, api_country: str) -> Optional[str]:
        """
        Mapea el nombre de la liga (y país) de API-Football a una key de Odds API.
        Previene matching entre países absurdos.
        """
        api_norm = LeagueNormalizer.normalize(api_league_name)
        api_country_norm = normalize_unicode(api_country)
        
        # Ignorar ligas mundiales que no matchean facilmente por pais
        if api_country_norm == "world":
            api_country_norm = ""
            
        best_match = None
        best_score = 0.0
        
        for key, info in self.normalized_sports.items():
            # Country penalty/filter
            if api_country_norm and info["country"] and api_country_norm not in info["country"] and info["country"] not in api_country_norm:
                # Si los países chocan explícitamente, ignorar
                continue
                
            score = fuzz.WRatio(api_norm, info["norm"])
            
            # Bonus si raw exactamente matchea
            if api_league_name.lower() == info["raw"].lower():
                score = 100.0
                
            if score > best_score:
                best_score = score
                best_match = key
                
        if best_match and best_score >= FUZZY_THRESHOLD_LEAGUE:
            logger.info(f"[LEAGUE_MATCH] API-Football '{api_league_name}' ({api_country}) -> OddsAPI '{best_match}' (Score: {best_score:.1f})")
            return best_match
            
        logger.warning(f"[UNMATCHED_LEAGUE] '{api_league_name}' from '{api_country}'. Best match was {best_match} ({best_score:.1f})")
        return None

    @staticmethod
    def resolve_team(team_name: str, candidates: list[str]) -> Optional[str]:
        """
        Mapea el nombre de un equipo contra una lista de candidatos (ej: nombres de equipos en un evento de Odds API).
        """
        norm_target = TeamNormalizer.normalize(team_name)
        
        best_match = None
        best_score = 0.0
        
        for cand in candidates:
            cand_norm = TeamNormalizer.normalize(cand)
            score = fuzz.WRatio(norm_target, cand_norm)
            
            if team_name.lower() == cand.lower():
                score = 100.0
                
            if score > best_score:
                best_score = score
                best_match = cand
                
        if best_match and best_score >= FUZZY_THRESHOLD_TEAM:
            logger.debug(f"[TEAM_MATCH] '{team_name}' -> '{best_match}' (Score: {best_score:.1f})")
            return best_match
            
        logger.warning(f"[UNMATCHED_TEAM] '{team_name}'. Best match was {best_match} ({best_score:.1f})")
        return None
