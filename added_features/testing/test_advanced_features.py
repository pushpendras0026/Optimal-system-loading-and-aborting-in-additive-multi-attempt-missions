"""
Unit tests explicitly for the Research Extension Features: NHPP (beta) and Structural Fatigue (wear_factor).
"""

import pytest
import math

from config import get_config
from models.shock_model import P
from engines.analytical import compute_eml

def test_nhpp_beta_acceleration():
    """Test that a higher beta accelerates hazard events (lowers probability of 0 shocks)."""
    t = 2.0
    rho = 1.0
    
    # HPP (beta=1.0)
    # Expected rt = 2.0. P(0) = exp(-2) ~ 0.135
    p_hpp = P(t, 0, rho, beta=1.0)
    
    # NHPP Worsening (beta=1.5)
    # Expected rt = 2.0^1.5 ~ 2.828. P(0) = exp(-2.828) ~ 0.059
    p_nhpp = P(t, 0, rho, beta=1.5)
    
    assert p_nhpp < p_hpp, "NHPP with beta > 1 should yield lower survival probability"
    assert math.isclose(p_nhpp, math.exp(-(2.0**1.5)), rel_tol=1e-5)

def test_structural_fatigue_penalty():
    """Test that wear and tear increases Expected Mission Loss (EML) compared to perfect repair."""
    # A dummy policy that spans multiple attempts
    dummy_malp = [(2, 10.0, 1), (2, 10.0, 1), (2, 10.0, 1)]
    
    # Base Config (Perfect repair)
    cfg_base = get_config()
    cfg_base['wear_factor'] = 1.0
    eml_base = compute_eml(dummy_malp, cfg_base)
    
    # Fatigue Config (Decaying Gamma)
    cfg_fatigue = get_config()
    cfg_fatigue['wear_factor'] = 0.90
    eml_fatigue = compute_eml(dummy_malp, cfg_fatigue)
    
    # Severe Fatigue Config
    cfg_severe = get_config()
    cfg_severe['wear_factor'] = 0.50
    eml_severe = compute_eml(dummy_malp, cfg_severe)
    
    # Since Gamma degrades, the vehicle is vastly more likely to be lost in later attempts. Total EML should be higher.
    assert eml_fatigue > eml_base, "Fatigue should natively increase the Mission Loss"
    assert eml_severe > eml_fatigue, "Severe fatigue should drastically increase the Mission Loss"
