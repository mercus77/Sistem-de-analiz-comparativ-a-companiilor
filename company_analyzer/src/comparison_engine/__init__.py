"""Comparison engine modules for Company Analyzer."""

from .metrics_calculator import (
    DimensionalScorer, FinancialMetricsCalculator,
    Dimension, MetricValue, DimensionResult, CompanyScorecard
)
from .difference_detector import (
    DifferenceDetector, DetectedDifference, DifferenceReport,
    DifferenceImpact, DifferenceType, explain_difference
)
from .benchmark_analyzer import (
    BenchmarkAnalyzer, BenchmarkReport, CompanyBenchmark, PeerMetrics
)
from .scoring_system import (
    ComparisonEngine, ComparisonScore, PeerGroupComparison,
    CompanyProfile, compare_companies
)

__all__ = [
    # Metrics Calculator
    "DimensionalScorer", "FinancialMetricsCalculator",
    "Dimension", "MetricValue", "DimensionResult", "CompanyScorecard",
    # Difference Detector
    "DifferenceDetector", "DetectedDifference", "DifferenceReport",
    "DifferenceImpact", "DifferenceType", "explain_difference",
    # Benchmark Analyzer
    "BenchmarkAnalyzer", "BenchmarkReport", "CompanyBenchmark", "PeerMetrics",
    # Scoring System
    "ComparisonEngine", "ComparisonScore", "PeerGroupComparison",
    "CompanyProfile", "compare_companies"
]
