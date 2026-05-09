"""
run.py — CLI principal del sistema.

Uso:
  python -m sports_betting.run --home "Real Madrid" --away "Barcelona" --competition la_liga
  python -m sports_betting.run ... --paper-trade
  python -m sports_betting.run --settle-pending
  python -m sports_betting.run --performance

Flags:
  --paper-trade      Registra el pick en paper trading si hay value bet
  --settle-pending   Liquida picks pendientes (requiere API-Football key)
  --settle ID RESULT [CLOSING_ODDS]  Liquidación manual de un pick
  --performance      Muestra resumen de performance
  --no-llm           Omite la capa LLM
  --json             Output en JSON
  --debug            Logging verbose
  --competition KEY  La liga (la_liga, premier_league, etc.)

Python 3.12
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import date
from pathlib import Path


def _setup_logging(debug: bool) -> None:
    level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    # Silenciar librerías ruidosas
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("requests").setLevel(logging.WARNING)


def _build_llm(provider: str, model: str, temperature: float):
    """Construye el LLM client. Retorna None si falla."""
    try:
        from tradingagents.llm_clients import create_llm_client
        client = create_llm_client(provider=provider, model=model)
        return client.get_llm()
    except Exception:
        pass
    try:
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=model,
            temperature=temperature,
            api_key=os.getenv("OPENROUTER_API_KEY", ""),
            base_url="https://openrouter.ai/api/v1",
        )
    except Exception as exc:
        logging.getLogger(__name__).warning("LLM unavailable: %s", exc)
        return None


def cmd_analyze(args: argparse.Namespace) -> int:
    """Comando principal: analizar un partido."""
    from sports_betting.live_pipeline import LiveBettingPipeline, LivePipelineConfig

    config = LivePipelineConfig(
        api_football_key=os.getenv("API_FOOTBALL_KEY", ""),
        odds_api_key=os.getenv("ODDS_API_KEY", ""),
        competition=args.competition,
        bankroll=args.bankroll,
        kelly_fraction=args.kelly_fraction,
        min_edge=args.min_edge,
        enable_llm=not args.no_llm,
        llm_provider=os.getenv("LLM_PROVIDER", "openrouter"),
        llm_model=os.getenv("LLM_MODEL", "anthropic/claude-3-5-haiku"),
    )

    llm = None
    if not args.no_llm:
        llm = _build_llm(
            os.getenv("LLM_PROVIDER", "openrouter"),
            os.getenv("LLM_MODEL", "anthropic/claude-3-5-haiku"),
            0.1,
        )

    pipeline = LiveBettingPipeline(config=config, llm=llm)

    match_date = date.fromisoformat(args.date) if args.date else date.today()

    print(f"\n🔍 Analyzing: {args.home} vs {args.away} [{args.competition}] {match_date}\n")

    result, trace = pipeline.analyze_match(
        home_team=args.home,
        away_team=args.away,
        match_date=match_date,
        paper_trade=args.paper_trade,
    )

    if args.json:
        output = {
            "action": result.action.value,
            "market": result.market.value if result.market else None,
            "selection": result.selection_description,
            "odds": result.edge_result.best_odds if result.edge_result else None,
            "edge": result.edge_result.edge if result.edge_result else None,
            "ev": result.edge_result.expected_value if result.edge_result else None,
            "stake_pct": result.stake_result.stake_pct if result.stake_result else None,
            "stake_amount": result.stake_result.stake_amount if result.stake_result else None,
            "confidence": result.model_probs.confidence,
            "model_probs": result.model_probs.as_dict(),
            "skip_reason": result.skip_reason,
            "latency_ms": result.total_latency_ms,
            "paper_trade": args.paper_trade,
        }
        print(json.dumps(output, indent=2))
    else:
        print(result.to_report())
        if args.paper_trade:
            if result.action.value == "Bet":
                print("  📝 Pick registered in paper trading\n")
            else:
                print("  ℹ️  No pick registered (action is not BET)\n")

    return 0


def cmd_settle_pending(args: argparse.Namespace) -> int:
    """Liquida picks pendientes automáticamente."""
    from sports_betting.live_pipeline import LiveBettingPipeline, LivePipelineConfig

    config = LivePipelineConfig(
        api_football_key=os.getenv("API_FOOTBALL_KEY", ""),
        odds_api_key=os.getenv("ODDS_API_KEY", ""),
        competition=args.competition,
    )
    pipeline = LiveBettingPipeline(config=config)
    results = pipeline.settle_pending()

    if not results:
        print("No picks settled (none pending or no results available yet)")
        return 0

    print(f"\nSettled {len(results)} picks:")
    for r in results:
        emoji = "✅" if r["result"] == "won" else "❌"
        clv_str = f" | CLV={r['clv']:+.1%}" if r["clv"] is not None else ""
        print(f"  {emoji} #{r['pick_id']} {r['match']} [{r['market']}] → {r['result'].upper()} | P&L=${r['pnl']:+.2f}{clv_str}")

    return 0


def cmd_manual_settle(args: argparse.Namespace) -> int:
    """Liquidación manual de un pick."""
    from sports_betting.live_pipeline import LiveBettingPipeline, LivePipelineConfig

    config = LivePipelineConfig(competition=args.competition)
    pipeline = LiveBettingPipeline(config=config)

    closing_odds = float(args.closing_odds) if args.closing_odds else None
    result = pipeline.manual_settle(args.pick_id, args.settle_result, closing_odds)
    print(json.dumps(result, indent=2))
    return 0


def cmd_performance(args: argparse.Namespace) -> int:
    """Muestra resumen de performance del paper trading."""
    from sports_betting.live_pipeline import LiveBettingPipeline, LivePipelineConfig

    config = LivePipelineConfig(competition=args.competition)
    pipeline = LiveBettingPipeline(config=config)
    summary = pipeline.performance()
    print(str(summary))
    return 0


def cmd_pending(args: argparse.Namespace) -> int:
    """Lista picks pendientes."""
    from sports_betting.paper_trading import PaperTradingEngine
    from pathlib import Path
    engine = PaperTradingEngine(Path("sports_betting/data/paper_trading.db"))
    pending = engine.pending_picks()
    if not pending:
        print("No pending picks.")
        return 0
    print(f"\n{len(pending)} pending picks:")
    for p in pending:
        print(
            f"  #{p.id} {p.home_team} vs {p.away_team} [{p.competition} {p.match_date}]"
            f" | {p.selection} | edge={p.edge:.1%} | stake=${p.stake_amount:.2f}"
        )
    return 0


def cmd_dashboard(args: argparse.Namespace) -> int:
    """Genera el reporte de performance en HTML."""
    from sports_betting.dashboards.performance_dashboard import DashboardGenerator
    from pathlib import Path
    
    db_path = Path("sports_betting/data/paper_trading.db")
    output_path = Path("sports_betting/dashboards/output/dashboard.html")
    
    generator = DashboardGenerator(db_path)
    generator.generate_html_report(output_path)
    print(f"\n✅ Dashboard successfully generated at: {output_path.absolute()}\n")
    return 0


def cmd_daily(args: argparse.Namespace) -> int:
    """Procesa múltiples partidos usando escaneo global de fechas y ligas."""
    from sports_betting.live_pipeline import LiveBettingPipeline, LivePipelineConfig
    from sports_betting.data_collector import APIFootballClient, DataCollectorConfig
    from sports_betting.odds_engine import OddsAPIClient, OddsAPIConfig
    from sports_betting.entity_resolver import EntityResolver
    from datetime import timedelta
    import time
    
    # 1. Fetch Odds API active sports to build a dynamic mapping
    odds_cfg = OddsAPIConfig(api_key=os.getenv("ODDS_API_KEY", ""))
    odds_client = OddsAPIClient(odds_cfg)
    try:
        active_sports = odds_client.get_active_sports()
        resolver = EntityResolver(active_sports)
    except Exception as exc:
        print(f"[ERROR] Failed to fetch active sports from Odds API: {exc}")
        return 1

    # 2. Configuración
    client_cfg = DataCollectorConfig(api_football_key=os.getenv("API_FOOTBALL_KEY", ""))
    api_football = APIFootballClient(client_cfg)
    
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

    start_date = date.fromisoformat(args.date) if args.date else date.today()
    # If args.days_ahead is 1, it only scans today.
    days_to_scan = [start_date + timedelta(days=i) for i in range(args.days_ahead)]
    
    if getattr(args, "debug_leagues", False):
        from sports_betting.entity_resolver import LeagueNormalizer, normalize_unicode
        from rapidfuzz import fuzz
        
        print("\n" + "="*80)
        print("[DEBUG] LEAGUE MATCHING ANALYSIS")
        print("="*80)
        print("WHITELIST (TIER-1):")
        for k in sorted(list(TIER_1_KEYS)):
            print(f"  - {k}")
            
        print("\nFETCHING GLOBAL ODDS API EVENTS...")
        odds_api_events_by_league = {}
        for sport in resolver.active_sports:
            s_key = sport["key"]
            if s_key in TIER_1_KEYS:
                try:
                    events = odds_client.get_odds(s_key)
                    odds_api_events_by_league[s_key] = events
                except Exception as e:
                    logging.debug(f"Failed to fetch odds for {s_key}: {e}")
                    
        print("\nFETCHING FIXTURES (API-Football)...")
        all_fixtures = []
        for d in days_to_scan:
            fdata = api_football.get_fixtures_by_date(d.isoformat())
            if fdata and fdata.get("response"):
                for f in fdata["response"]:
                    if f["fixture"]["status"]["short"] == "NS":
                        all_fixtures.append(f)
                        
        print(f"Found {len(all_fixtures)} unplayed matches globally.")
        
        from sports_betting.market_intersection import MarketIntersectionLayer, MatchStatus
        intersection_layer = MarketIntersectionLayer(resolver)
        intersection_results = intersection_layer.filter_fixtures(all_fixtures, odds_api_events_by_league)
        
        total_found = len(all_fixtures)
        total_accepted = sum(1 for r in intersection_results if r.status == MatchStatus.ACCEPTED)
        total_rejected = sum(1 for r in intersection_results if r.status == MatchStatus.REJECTED)
        
        print("\nMATCHING RESULTS:")
        for r in intersection_results:
            match_name = f"{r.home_team} vs {r.away_team}"
            if r.status == MatchStatus.ACCEPTED:
                status_str = "ACCEPTED"
            else:
                status_str = f"REJECTED - {r.rejection_reason}"
                
            print(f"\n[{status_str}]")
            print(f"  Input:          {r.league_name} - {match_name}")
            print(f"  Matched Key:    {r.sport_key}")
            
        print("\n" + "-"*40)
        print("[DEBUG] FINAL COUNT")
        print("-" * 40)
        print(f"Total Matches Found (API): {total_found}")
        print(f"Total Matches Accepted:    {total_accepted}")
        print(f"Total Matches Rejected:    {total_rejected}")
        print("="*80 + "\n")
        return 0
    
    print(f"\n[INFO] Daily Betting Engine activated. Scanning {args.days_ahead} days ahead starting {start_date}...")
    
    # ------------------
    # PRODUCTION RUN
    # ------------------
    metrics = {
        "fixtures_scanned": 0,
        "matches_accepted": 0,
        "value_bets": 0,
        "errors": 0,
        "leagues_processed": set()
    }
    
    valid_picks = []
    secondary_picks = []
    skipped_summary = {
        "insufficient_data": [],
        "no_odds": [],
        "unmatched_team": [],
        "unmatched_league": [],
        "negative_ev": [],
        "other": []
    }
    
    llm = None
    if not args.no_llm:
        llm = _build_llm(os.getenv("LLM_PROVIDER", "openrouter"), os.getenv("LLM_MODEL", "anthropic/claude-3-5-haiku"), 0.1)

    start_time = time.perf_counter()
    
    from sports_betting.market_intersection import MarketIntersectionLayer, MatchStatus
    intersection_layer = MarketIntersectionLayer(resolver)
    
    for d in days_to_scan:
        date_str = d.isoformat()
        print(f"\n[INFO] Fetching global fixtures for {date_str}...")
        fixtures_data = api_football.get_fixtures_by_date(date_str)
        
        if not fixtures_data or not fixtures_data.get("response"):
            continue
            
        fixtures = [f for f in fixtures_data["response"] if f["fixture"]["status"]["short"] == "NS"]
        print(f"Found {len(fixtures)} unplayed matches.")
        
        # Prefetch Odds API for TIER_1
        odds_api_events_by_league = {}
        for s_key in TIER_1_KEYS:
            try:
                odds_api_events_by_league[s_key] = odds_client.get_odds(s_key)
            except Exception:
                pass
                
        intersection_results = intersection_layer.filter_fixtures(fixtures, odds_api_events_by_league)
        metrics["fixtures_scanned"] += len(fixtures)
        
        for r in intersection_results:
            match_name = f"{r.home_team} vs {r.away_team}"
            
            if r.status == MatchStatus.REJECTED:
                if "Tier-1" in r.rejection_reason:
                    pass # Ignore silently per user request
                elif "league" in r.rejection_reason.lower():
                    skipped_summary["unmatched_league"].append(f"[{r.league_name}] {match_name} ({r.rejection_reason})")
                elif "team" in r.rejection_reason.lower() or "wrong pairing" in r.rejection_reason.lower():
                    skipped_summary["unmatched_team"].append(f"[{r.league_name}] {match_name} ({r.rejection_reason})")
                elif "no odds" in r.rejection_reason.lower():
                    skipped_summary["no_odds"].append(f"[{r.league_name}] {match_name} ({r.rejection_reason})")
                else:
                    skipped_summary["other"].append(f"[{r.league_name}] {match_name} ({r.rejection_reason})")
                continue
                
            metrics["matches_accepted"] += 1
            metrics["leagues_processed"].add(r.league_name)
            
            config = LivePipelineConfig(
                api_football_key=os.getenv("API_FOOTBALL_KEY", ""),
                odds_api_key=os.getenv("ODDS_API_KEY", ""),
                competition=r.sport_key,
                bankroll=args.bankroll,
                kelly_fraction=args.kelly_fraction,
                min_edge=args.min_edge,
                enable_llm=not args.no_llm,
            )
            pipeline = LiveBettingPipeline(config=config, llm=llm)
            
            try:
                print(f"{'='*60}\n[MATCH] [{r.league_name}] {match_name}")
                result, trace = pipeline.analyze_match(
                    home_team=r.home_team,
                    away_team=r.away_team,
                    match_date=d,
                    paper_trade=args.paper_trade,
                )
                
                if result.action.value == "Bet" and result.edge_result and result.stake_result:
                    odds = result.edge_result.best_odds
                    if args.min_odds <= odds <= args.max_odds:
                        
                        metrics["value_bets"] += 1
                        
                        from sports_betting.ev.ev_engine import EVEngine
                        ev_res = EVEngine().calculate_ev(result.edge_result.model_probability, odds, result.model_probs.confidence)
                        score = ev_res.ev_ranking_score
                        
                        pick_data = {
                            "league": r.league_name,
                            "match": match_name,
                            "market": result.market.value if result.market else "",
                            "prob": result.edge_result.model_probability,
                            "implied": result.edge_result.raw_implied_prob,
                            "edge": result.edge_result.edge,
                            "ev": ev_res.ev_per_bet,
                            "odds": odds,
                            "confidence": result.model_probs.confidence,
                            "stake": result.stake_result.stake_amount,
                            "stake_pct": result.stake_result.stake_pct,
                            "score": score,
                            "llm_notes": result.qualitative_context.news_summary if result.qualitative_context else ""
                        }
                        
                        if result.model_probs.confidence >= 0.65:
                            valid_picks.append(pick_data)
                            print(f"  [BET_RANKED] TOP BET FOUND! Score: {score:.4f} (EV: {ev_res.ev_per_bet:.2%})")
                        else:
                            secondary_picks.append(pick_data)
                            print(f"  [BET_RANKED] SECONDARY BET FOUND. Score: {score:.4f} (EV: {ev_res.ev_per_bet:.2%})")
                    else:
                        print(f"  [INFO] Value bet ignored by odds filter (odds: {odds:.2f})")
                        skipped_summary["other"].append(f"[{r.league_name}] {match_name} (Odds {odds:.2f} out of range)")
                elif result.action.value == "Skip":
                    reason = result.skip_reason or ""
                    print(f"  [BET_SKIPPED] Reason: {reason}")
                    if "insufficient" in reason.lower():
                        skipped_summary["insufficient_data"].append(f"[{r.league_name}] {match_name}")
                    elif "ev <=" in reason.lower() or "ev <=" in reason:
                        skipped_summary["negative_ev"].append(f"[{r.league_name}] {match_name} ({reason})")
                    elif "odds" in reason.lower() or "market" in reason.lower() or "below 2% threshold" in reason.lower() or "value detected" in reason.lower():
                        skipped_summary["no_odds"].append(f"[{r.league_name}] {match_name}")
                    else:
                        skipped_summary["other"].append(f"[{r.league_name}] {match_name} ({reason})")
            except Exception as exc:
                metrics["errors"] += 1
                logging.debug(f"Error on {r.home_team} vs {r.away_team}: {exc}")
                skipped_summary["other"].append(f"[{r.league_name}] {match_name} (Error: {exc})")
                
            time.sleep(1.0)
            
    valid_picks.sort(key=lambda x: x["score"], reverse=True)
    secondary_picks.sort(key=lambda x: x["score"], reverse=True)
    
    # Export Report
    os.makedirs("bets", exist_ok=True)
    report_filename = f"bets/bets{start_date.strftime('%d-%m')}.md"
    
    # Backtest Metrics
    from sports_betting.backtest.backtest_engine import BacktestEngine
    btest = BacktestEngine().run()
    
    with open(report_filename, "w", encoding="utf-8") as f:
        f.write(f"# DAILY BETTING REPORT - {start_date.strftime('%d/%m')}\n\n")
        f.write("## SUMMARY\n")
        f.write(f"- Fixtures analizados: {metrics['fixtures_scanned']}\n")
        f.write(f"- Matches accepted (Tier-1 + Data): {metrics['matches_accepted']}\n")
        f.write(f"- Value bets detectadas: {metrics['value_bets']}\n")
        f.write(f"- Skipped (insufficient data): {len(skipped_summary['insufficient_data'])}\n")
        f.write(f"- Skipped (no odds): {len(skipped_summary['no_odds'])}\n")
        f.write(f"- Skipped (negative EV): {len(skipped_summary['negative_ev'])}\n\n")
        f.write("---\n\n")
        
        f.write("## PERFORMANCE METRICS (HISTORICAL)\n")
        f.write(f"- **Total ROI:** {btest.total_roi:+.2%} (Baseline: {btest.random_baseline_roi:+.2%})\n")
        if btest.mean_clv:
            f.write(f"- **Average CLV:** {btest.mean_clv:+.2%}\n")
        f.write(f"- **Expected Edge:** {btest.avg_edge_expected:+.2%}\n")
        f.write(f"- **Realized Edge:** {btest.avg_edge_realized:+.2%}\n")
        f.write(f"- **Win Rate:** {btest.win_rate:.1%}\n")
        f.write(f"- **Sharpe Ratio:** {btest.sharpe_ratio:.2f}\n")
        f.write(f"- **Max Drawdown:** {btest.max_drawdown:.1%}\n\n")
        f.write("---\n\n")
        
        f.write("## TOP BETS (RANKED)\n\n")
        if not valid_picks:
            f.write("*No top bets found today.*\n\n")
        for p in valid_picks:
            f.write(f"### Match: {p['match']}\n")
            f.write(f"- Competition: {p['league']}\n")
            f.write(f"- Market: {p['market']}\n")
            f.write(f"- Odds: {p['odds']:.2f}\n")
            f.write(f"- Model Probability: {p['prob']:.1%}\n")
            f.write(f"- Implied Probability: {p['implied']:.1%}\n")
            f.write(f"- Expected Value (EV): {p['ev']:+.1%}\n")
            f.write(f"- Edge: {p['edge']:+.1%}\n")
            f.write(f"- Confidence: {p['confidence']:.0%}\n")
            f.write(f"- Suggested Stake: {p['stake_pct']:.1%} (${p['stake']:.2f})\n\n")
            
        f.write("---\n\n")
        f.write("## SECONDARY BETS (OPTIONAL)\n\n")
        if not secondary_picks:
            f.write("*No secondary bets found today.*\n\n")
        for p in secondary_picks:
            f.write(f"### Match: {p['match']}\n")
            f.write(f"- Competition: {p['league']}\n")
            f.write(f"- Market: {p['market']}\n")
            f.write(f"- Odds: {p['odds']:.2f}\n")
            f.write(f"- Expected Value (EV): {p['ev']:+.1%}\n")
            f.write(f"- Edge: {p['edge']:+.1%}\n")
            f.write(f"- Confidence: {p['confidence']:.0%}\n\n")
            
        f.write("---\n\n")
        f.write("## SKIPPED MATCHES SUMMARY\n\n")
        
        f.write("### negative_ev\n")
        for s in skipped_summary["negative_ev"]: f.write(f"- {s}\n")
        f.write("\n### insufficient_data\n")
        for s in skipped_summary["insufficient_data"]: f.write(f"- {s}\n")
        f.write("\n### no_odds\n")
        for s in skipped_summary["no_odds"]: f.write(f"- {s}\n")
        f.write("\n### unmatched_team\n")
        for s in skipped_summary["unmatched_team"]: f.write(f"- {s}\n")
        f.write("\n### unmatched_league\n")
        for s in skipped_summary["unmatched_league"][:20]: f.write(f"- {s}\n")
        if len(skipped_summary["unmatched_league"]) > 20:
            f.write(f"- ...and {len(skipped_summary['unmatched_league'])-20} more\n")
            
        f.write("\n---\n\n")
        f.write("## NOTES\n")
        f.write("- All probabilities generated via deterministic Poisson+Elo engine.\n")
        f.write("- Strict no-leakage policy applied.\n")
    
    print(f"\n[DAILY_REPORT_GENERATED] Report saved to {report_filename}")
    
    elapsed = time.perf_counter() - start_time
    print("\n" + "-"*40)
    print("[METRICS] SCAN METRICS")
    print("-" * 40)
    print(f"Time Elapsed:      {elapsed:.1f}s")
    print(f"Leagues Scanned:   {len(metrics['leagues_processed'])}")
    print(f"Matches Evaluated: {metrics['fixtures_scanned']}")
    print(f"Total Value Bets:  {metrics['value_bets']}")
    print(f"API Errors:        {metrics['errors']}")
    print("-" * 40)
    
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="python -m sports_betting.run",
        description="Sports Betting Analysis System",
    )

    # Subcommands via mutually exclusive groups
    parser.add_argument("--home", help="Home team name")
    parser.add_argument("--away", help="Away team name")
    parser.add_argument("--competition", default="la_liga",
                        help="Competition key (la_liga, premier_league, serie_a, ...)")
    parser.add_argument("--date", default=None, help="Match date YYYY-MM-DD (default: today)")
    parser.add_argument("--bankroll", type=float, default=1000.0)
    parser.add_argument("--kelly-fraction", type=float, default=0.25, dest="kelly_fraction")
    parser.add_argument("--min-edge", type=float, default=0.02, dest="min_edge")

    # Modes
    parser.add_argument("--paper-trade", action="store_true", dest="paper_trade",
                        help="Register pick in paper trading if value bet")
    parser.add_argument("--settle-pending", action="store_true", dest="settle_pending",
                        help="Auto-settle pending picks via API-Football")
    parser.add_argument("--settle", nargs="+", metavar=("PICK_ID", "RESULT"),
                        help="Manual settle: --settle 42 1 [closing_odds]")
    parser.add_argument("--performance", action="store_true",
                        help="Show paper trading performance summary")
    parser.add_argument("--dashboard", action="store_true",
                        help="Generate local HTML performance dashboard")
    parser.add_argument("--pending", action="store_true",
                        help="List pending picks")
    parser.add_argument("--daily", action="store_true",
                        help="Analyze all fixtures for the given competition and date")
    
    # Global Scanner Options
    parser.add_argument("--days-ahead", type=int, default=1,
                        help="Number of days to scan ahead globally (default 1 = today)")
    parser.add_argument("--min-odds", type=float, default=1.50,
                        help="Minimum acceptable odds for a value bet")
    parser.add_argument("--max-odds", type=float, default=10.0,
                        help="Maximum acceptable odds for a value bet")
    parser.add_argument("--top-n", type=int, default=10,
                        help="Number of top value bets to report")

    # Output
    parser.add_argument("--no-llm", action="store_true", dest="no_llm")
    parser.add_argument("--json", action="store_true", help="JSON output")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--debug-leagues", action="store_true", help="Print league matching debug info and exit")

    args = parser.parse_args()
    _setup_logging(args.debug)

    # Load .env
    try:
        from dotenv import load_dotenv
        load_dotenv(Path("sports_betting/.env"), override=False)
        load_dotenv(Path(".env"), override=False)
    except ImportError:
        pass

    # Route command
    if args.settle_pending:
        return cmd_settle_pending(args)

    if args.settle:
        if len(args.settle) < 2:
            print("Usage: --settle PICK_ID RESULT [CLOSING_ODDS]")
            return 1
        args.pick_id = int(args.settle[0])
        args.settle_result = args.settle[1]
        args.closing_odds = args.settle[2] if len(args.settle) > 2 else None
        return cmd_manual_settle(args)

    if args.performance:
        return cmd_performance(args)

    if args.dashboard:
        return cmd_dashboard(args)

    if args.pending:
        return cmd_pending(args)

    if args.daily:
        return cmd_daily(args)

    if not args.home or not args.away:
        parser.print_help()
        return 1

    return cmd_analyze(args)


if __name__ == "__main__":
    sys.exit(main())
