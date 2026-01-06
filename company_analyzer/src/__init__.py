"""
Company Analyzer - Comparative Analysis System

A comprehensive Python system for comparative analysis of companies
in the same sector across multiple dimensions: financial, strategic,
investments, expansion, and risks.
"""

from .analyzer import CompanyAnalyzer, ComparisonResult, CompanyData, analyze_companies
from .utils.config import Config, config
from .comparison_engine.scoring_system import ComparisonScore, PeerGroupComparison

__version__ = "1.0.0"
__author__ = "Company Analyzer Team"

__all__ = [
    "CompanyAnalyzer",
    "ComparisonResult",
    "CompanyData",
    "ComparisonScore",
    "PeerGroupComparison",
    "Config",
    "config",
    "analyze_companies"
]
