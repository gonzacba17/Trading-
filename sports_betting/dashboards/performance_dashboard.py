"""
performance_dashboard.py — Dashboard estático local para métricas.

Lee datos de paper trading y genera un reporte en HTML con gráficos base64.

Python 3.12 | pandas | matplotlib
"""

from __future__ import annotations

import logging
from pathlib import Path
import pandas as pd
import numpy as np

from .plotting import PerformancePlotter
from ..paper_trading import PaperTradingEngine
from ..edge_validation import EdgeValidator
from ..calibration import compute_reliability_diagram

logger = logging.getLogger(__name__)


class DashboardGenerator:
    """Generador de Dashboard HTML."""
    
    def __init__(self, db_path: Path):
        self.engine = PaperTradingEngine(db_path)
        self.plotter = PerformancePlotter()

    def generate_html_report(self, output_path: Path) -> None:
        """Genera el reporte HTML completo."""
        picks = self.engine.all_picks()
        settled = [p for p in picks if p.status in ("won", "lost")]
        
        if not settled:
            logger.warning("No settled picks to generate dashboard.")
            self._write_html(output_path, "<h1>Not enough data yet</h1><p>Need settled picks to generate dashboard.</p>")
            return
            
        df = pd.DataFrame([vars(p) for p in settled])
        df["match_date"] = pd.to_datetime(df["match_date"])
        df = df.sort_values("settled_at")
        
        # Extracción de datos
        dates = df["settled_at"].tolist()
        bankroll = df["bankroll_after"].tolist()
        clv_vals = df["clv"].dropna().tolist()
        
        probs = df["model_probability"].to_numpy()
        outcomes = (df["status"] == "won").astype(float).to_numpy()
        
        # Validar Edge
        validator = EdgeValidator()
        report = validator.validate(
            profits=df["profit_loss"].to_numpy(),
            stakes=df["stake_amount"].to_numpy(),
            closing_odds_available=df["clv"].notna().to_numpy(),
            clv_values=df["clv"].fillna(0.0).to_numpy(),
        )
        
        # Generar Gráficos
        eq_img = self.plotter.plot_equity_curve(dates, bankroll)
        dd_img = self.plotter.plot_drawdown(dates, bankroll)
        clv_img = self.plotter.plot_clv_distribution(clv_vals)
        
        cal_img = ""
        if len(probs) >= 10:
            rd = compute_reliability_diagram(probs, outcomes, n_bins=10)
            cal_img = self.plotter.plot_calibration_curve(
                prob_true=rd.points[:, 1].tolist(), 
                prob_pred=rd.points[:, 0].tolist()
            )

        html = self._build_html_template(
            summary=self.engine.performance_summary(),
            edge_report=report,
            eq_img=eq_img,
            dd_img=dd_img,
            clv_img=clv_img,
            cal_img=cal_img
        )
        
        self._write_html(output_path, html)
        logger.info(f"Dashboard generated at: {output_path.absolute()}")

    def _write_html(self, path: Path, content: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    def _build_html_template(
        self, summary, edge_report, eq_img, dd_img, clv_img, cal_img
    ) -> str:
        # Template HTML simple, oscuro, responsive
        edge_class = "text-success" if edge_report.roi_ci.lower_95 > 0 else ("text-danger" if edge_report.roi_ci.upper_95 < 0 else "text-warning")
        
        return f"""
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Sports Betting Performance Dashboard</title>
            <style>
                body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background-color: #121212; color: #e0e0e0; margin: 0; padding: 20px; }}
                h1, h2, h3 {{ color: #ffffff; }}
                .container {{ max-width: 1200px; margin: 0 auto; }}
                .card {{ background-color: #1e1e1e; border-radius: 8px; padding: 20px; margin-bottom: 20px; box-shadow: 0 4px 6px rgba(0,0,0,0.3); }}
                .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }}
                .grid-4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 15px; }}
                .stat-box {{ background-color: #2c2c2c; padding: 15px; border-radius: 6px; text-align: center; border-left: 4px solid #00ffcc; }}
                .stat-value {{ font-size: 24px; font-weight: bold; margin: 10px 0; color: #ffffff; }}
                .stat-label {{ font-size: 12px; text-transform: uppercase; letter-spacing: 1px; color: #aaaaaa; }}
                img {{ max-width: 100%; height: auto; border-radius: 4px; }}
                .text-success {{ color: #00ffcc; }}
                .text-danger {{ color: #ff3366; }}
                .text-warning {{ color: #ffcc00; }}
                pre {{ background: #000; padding: 15px; border-radius: 5px; overflow-x: auto; color: #00ffcc; }}
            </style>
        </head>
        <body>
            <div class="container">
                <h1>Performance Dashboard</h1>
                
                <div class="card">
                    <h2>Key Metrics</h2>
                    <div class="grid-4">
                        <div class="stat-box">
                            <div class="stat-label">Picks (Settled)</div>
                            <div class="stat-value">{summary.n_settled}</div>
                        </div>
                        <div class="stat-box">
                            <div class="stat-label">ROI</div>
                            <div class="stat-value {edge_class}">{summary.roi:+.2%}</div>
                        </div>
                        <div class="stat-box">
                            <div class="stat-label">Mean CLV</div>
                            <div class="stat-value text-success">{summary.mean_clv:+.2%}</div>
                        </div>
                        <div class="stat-box" style="border-left-color: #ff3366;">
                            <div class="stat-label">Max Drawdown</div>
                            <div class="stat-value text-danger">{summary.max_drawdown:.1%}</div>
                        </div>
                    </div>
                </div>

                <div class="card">
                    <h2>Edge Validation Report</h2>
                    <p>Based on Bootstrap Confidence Intervals (95%)</p>
                    <pre>{edge_report.summary()}</pre>
                </div>

                <div class="grid-2">
                    <div class="card">
                        <h2>Equity Curve</h2>
                        <img src="data:image/png;base64,{eq_img}" alt="Equity Curve">
                    </div>
                    <div class="card">
                        <h2>Drawdown</h2>
                        <img src="data:image/png;base64,{dd_img}" alt="Drawdown">
                    </div>
                </div>
                
                <div class="grid-2">
                    <div class="card">
                        <h2>Closing Line Value (CLV)</h2>
                        <img src="data:image/png;base64,{clv_img}" alt="CLV Distribution">
                    </div>
                    <div class="card">
                        <h2>Calibration (Reliability Diagram)</h2>
                        <img src="data:image/png;base64,{cal_img}" alt="Calibration Curve">
                    </div>
                </div>
            </div>
        </body>
        </html>
        """
