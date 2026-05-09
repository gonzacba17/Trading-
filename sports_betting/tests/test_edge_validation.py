"""
test_edge_validation.py — Tests para validación estadística del edge.
"""

import numpy as np
import pytest
from sports_betting.edge_validation import EdgeValidator

def test_bootstrap_roi_positive():
    validator = EdgeValidator(min_samples=10, bootstrap_iterations=500)
    # 25 apuestas ganadas a cuota 2.0 (profit +100), 5 perdidas (-100) -> ROI altisimo garantizado
    profits = np.array([100.0] * 25 + [-100.0] * 5)
    stakes = np.full(30, 100.0)
    
    ci = validator._bootstrap_roi(profits, stakes)
    
    assert ci.mean > 0.20
    assert ci.lower_95 >= 0.0
    assert ci.is_significant_positive()

def test_bootstrap_roi_negative():
    validator = EdgeValidator(min_samples=10, bootstrap_iterations=500)
    # 5 ganadas, 25 perdidas
    profits = np.array([100.0] * 5 + [-100.0] * 25)
    stakes = np.full(30, 100.0)
    
    ci = validator._bootstrap_roi(profits, stakes)
    
    assert ci.mean < 0
    assert ci.upper_95 < 0.0
    assert ci.is_significant_negative()

def test_edge_validation_full_report():
    validator = EdgeValidator(min_samples=20, bootstrap_iterations=100)
    profits = np.array([50.0, -100.0, 120.0] * 10)
    stakes = np.full(30, 100.0)
    
    closing_odds_mask = np.array([True, True, False] * 10)
    # CLVs positivos
    clv_values = np.array([0.05, 0.02, 0.0] * 10)
    
    report = validator.validate(profits, stakes, closing_odds_mask, clv_values)
    
    assert report.n_samples == 30
    assert report.sample_size_warning is False
    assert report.clv_ci is not None
    assert report.avg_clv == pytest.approx(0.035, abs=0.001)
    
    summary = report.summary()
    assert "EDGE VALIDATION REPORT" in summary
    assert "ROI Edge" in summary

def test_insufficient_samples_warning():
    validator = EdgeValidator(min_samples=100)
    profits = np.array([100.0])
    stakes = np.array([100.0])
    mask = np.array([True])
    clv = np.array([0.05])
    
    report = validator.validate(profits, stakes, mask, clv)
    assert report.sample_size_warning is True
