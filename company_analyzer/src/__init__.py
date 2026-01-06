"""
Company Analyzer - Comparative Analysis System

A comprehensive Python system for comparative analysis of companies
in the same sector across multiple dimensions: financial, strategic,
investments, expansion, and risks.
"""

__version__ = "1.0.0"
__author__ = "Company Analyzer Team"

# Lazy imports to avoid dependency issues
def __getattr__(name):
    if name == "CompanyAnalyzer":
        from .analyzer import CompanyAnalyzer
        return CompanyAnalyzer
    elif name == "Config":
        from .utils.config import Config
        return Config
    elif name == "config":
        from .utils.config import config
        return config
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
