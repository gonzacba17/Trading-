"""
test_drift_detection.py — Tests para detección de drift estadístico.
"""

import numpy as np
import pytest
from sports_betting.drift_detection import DriftDetector

def test_psi_identical_distributions():
    detector = DriftDetector()
    ref = np.random.normal(0, 1, 1000)
    cur = ref.copy()
    
    psi = detector.calculate_psi(ref, cur, bins=10)
    # PSI debe ser 0 para distribuciones idénticas
    assert psi < 0.001

def test_psi_different_distributions():
    detector = DriftDetector()
    ref = np.random.normal(0, 1, 1000)
    cur = np.random.normal(2, 1, 1000) # Shift claro
    
    psi = detector.calculate_psi(ref, cur, bins=10)
    # PSI debe indicar alto drift (> 0.2)
    assert psi > 0.2

def test_detect_probability_drift_decay():
    detector = DriftDetector(brier_decay_threshold=0.02)
    
    ref_probs = np.full(500, 0.5)
    ref_out = np.array([1.0, 0.0] * 250) # Brier ~ 0.25
    
    cur_probs = np.full(500, 0.9) # Exageradamente sobreconfiado
    cur_out = np.array([1.0, 0.0] * 250) # Brier ~ 0.41
    
    report = detector.detect_probability_drift(ref_probs, cur_probs, ref_out, cur_out)
    
    assert report.has_drift_psi
    assert report.has_drift_ks
    assert report.performance_decay
    assert report.brier_reference is not None
    assert report.brier_current is not None
    assert report.brier_current > report.brier_reference
