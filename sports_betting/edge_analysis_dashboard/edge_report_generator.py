import os
from datetime import datetime
from typing import Dict, Any

class EdgeReportGenerator:
    """
    Genera un informe Markdown estructurado a partir del EdgeAnalysisEngine.
    """
    
    def generate_markdown(self, edge_state: Dict[str, Any], output_path: str = "bets/edge_report.md") -> str:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        sm = edge_state["summary_metrics"]
        sr = edge_state["segment_report"]
        
        md = []
        md.append(f"# EDGE ANALYSIS REPORT - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        md.append("\n## SYSTEM REGIME & RECOMMENDATION")
        md.append(f"- **Regime:** `{edge_state['regime']}`")
        md.append(f"- **Action:** `{edge_state['recommendation']}`")
        md.append(f"- **Confidence Decay Factor:** `{edge_state['confidence_decay_factor']}`")
        
        md.append("\n## GLOBAL METRICS")
        md.append(f"- **Total ROI:** {sm['total_roi']:+.2%}")
        md.append(f"- **Rolling ROI (50):** {sm['rolling_roi_50']:+.2%}")
        md.append(f"- **Win Rate:** {sm['win_rate_global']:.1%}")
        md.append(f"- **Sharpe Ratio:** {sm['sharpe_ratio']:.2f}")
        md.append(f"- **Max Drawdown:** {sm['max_drawdown']:.1%}")
        md.append(f"- **Avg Stake Yield:** ${sm['avg_stake_yield']:.2f}")
        
        md.append("\n## EV VS REALITY (Buckets of 20)")
        for key, count in edge_state["ev_vs_reality"].items():
            md.append(f"- **{key}:** {count} buckets")
            
        md.append("\n## SEGMENTATION: BY LEAGUE")
        for league, metrics in sr["by_league"].items():
            md.append(f"### {league}")
            md.append(f"- Bets: {metrics['bets']} | ROI: {metrics['roi']:+.2%} | Win Rate: {metrics['win_rate']:.1%} | CLV: {metrics['mean_clv']:+.2%}")
            
        md.append("\n## SEGMENTATION: BY ODDS RANGE")
        for odds, metrics in sr["by_odds"].items():
            md.append(f"### {odds}")
            md.append(f"- Bets: {metrics['bets']} | ROI: {metrics['roi']:+.2%} | Win Rate: {metrics['win_rate']:.1%} | CLV: {metrics['mean_clv']:+.2%}")
            
        md.append("\n## SEGMENTATION: BY CONFIDENCE")
        for conf, metrics in sr["by_confidence"].items():
            md.append(f"### {conf}")
            md.append(f"- Bets: {metrics['bets']} | ROI: {metrics['roi']:+.2%} | Win Rate: {metrics['win_rate']:.1%} | CLV: {metrics['mean_clv']:+.2%}")
            
        report_str = "\n".join(md)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(report_str)
            
        return report_str
