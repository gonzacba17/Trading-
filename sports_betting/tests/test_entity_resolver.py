import pytest
from sports_betting.entity_resolver import LeagueNormalizer, TeamNormalizer, EntityResolver

def test_team_normalizer():
    # Remove suffixes/prefixes
    assert TeamNormalizer.normalize("FC Barcelona") == "barcelona"
    assert TeamNormalizer.normalize("Real Madrid CF") == "real madrid"
    assert TeamNormalizer.normalize("Manchester United") == "manchester united"
    assert TeamNormalizer.normalize("Manchester City") == "manchester city"
    assert TeamNormalizer.normalize("Athletic Club") == "athletic club"
    # Actually wait, our normalizer keeps "United" and "City" to avoid collapsing distinct teams.
    assert TeamNormalizer.normalize("Werribee City FC") == "werribee city"
    assert TeamNormalizer.normalize("U23 Arsenal Women") == "arsenal"
    
def test_league_normalizer():
    assert LeagueNormalizer.normalize("Premier League") == ""
    assert LeagueNormalizer.normalize("Liga Profesional") == "profesional"
    assert LeagueNormalizer.normalize("Bundesliga 2") == "bundesliga two"
    assert LeagueNormalizer.normalize("Primera Division") == ""

def test_entity_resolver_leagues():
    active_sports = [
        {"key": "soccer_spain_la_liga", "title": "La Liga - Spain", "group": "Soccer"},
        {"key": "soccer_england_league1", "title": "League One", "group": "Soccer"},
        {"key": "soccer_germany_bundesliga2", "title": "Bundesliga 2", "group": "Soccer"}
    ]
    resolver = EntityResolver(active_sports)
    
    # Matching correct country
    assert resolver.resolve_league("La Liga", "Spain") == "soccer_spain_la_liga"
    assert resolver.resolve_league("League 1", "England") == "soccer_england_league1"
    
    # Rejecting absurd cross-country matches
    # e.g., Vietnam V.League 2 shouldn't match League One in England
    assert resolver.resolve_league("V.League 2", "Vietnam") is None
    
    # Rejecting Indonesia Liga 2 matching Bundesliga 2
    assert resolver.resolve_league("Liga 2", "Indonesia") is None

def test_entity_resolver_teams():
    resolver = EntityResolver([])
    
    # Matching exact or slight variations
    candidates = ["Arsenal", "Chelsea", "Manchester Utd", "Werribee City"]
    assert resolver.resolve_team("Arsenal FC", candidates) == "Arsenal"
    assert resolver.resolve_team("Werribee City SC", candidates) == "Werribee City"
    
    # Rejecting low confidence matches
    assert resolver.resolve_team("Werribee United", candidates) is None
    assert resolver.resolve_team("Real Madrid", candidates) is None
