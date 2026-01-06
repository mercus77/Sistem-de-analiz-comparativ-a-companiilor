"""
Benchmark Analyzer Module

This module provides peer group benchmarking and comparative analysis
functionality for evaluating companies against their industry peers.
"""

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from collections import defaultdict
import numpy as np

from loguru import logger

from ..utils.helpers import percentile_rank, z_score, safe_divide


@dataclass
class PeerMetrics:
    """Aggregated metrics for a peer group."""

    metric_name: str
    values: List[float]
    mean: float
    median: float
    std: float
    min_val: float
    max_val: float
    q25: float
    q75: float
    count: int


@dataclass
class CompanyBenchmark:
    """Benchmark results for a single company."""

    company_id: str
    metric_name: str
    value: float
    peer_percentile: float
    z_score: float
    vs_mean: float  # Percentage difference vs peer mean
    vs_median: float  # Percentage difference vs peer median
    quartile: int  # 1-4
    is_outlier: bool
    outlier_direction: Optional[str]  # 'positive' or 'negative'


@dataclass
class BenchmarkReport:
    """Complete benchmark report for a company."""

    company_id: str
    peer_group: List[str]
    benchmarks: List[CompanyBenchmark]
    overall_percentile: float
    strength_metrics: List[str]
    weakness_metrics: List[str]
    outlier_metrics: List[str]
    peer_statistics: Dict[str, PeerMetrics]
    summary: str


class BenchmarkAnalyzer:
    """
    Analyzer for benchmarking companies against peer groups.

    Provides functionality to:
    - Calculate peer group statistics
    - Benchmark individual companies
    - Identify outliers (positive and negative)
    - Track convergence/divergence trends

    Example:
        >>> analyzer = BenchmarkAnalyzer()
        >>> report = analyzer.benchmark_company(
        ...     company_id='AAPL',
        ...     company_metrics={'ebitda_margin': 0.35},
        ...     peer_metrics={'MSFT': {'ebitda_margin': 0.42}, 'GOOG': {'ebitda_margin': 0.32}}
        ... )
    """

    # Outlier thresholds (z-scores)
    OUTLIER_THRESHOLD = 2.0
    EXTREME_OUTLIER_THRESHOLD = 3.0

    def __init__(self):
        self._peer_cache: Dict[str, PeerMetrics] = {}

    def calculate_peer_statistics(
        self,
        peer_metrics: Dict[str, Dict[str, float]],
        metric_names: Optional[List[str]] = None
    ) -> Dict[str, PeerMetrics]:
        """
        Calculate aggregate statistics for peer group.

        Args:
            peer_metrics: Dictionary of company_id -> {metric_name: value}.
            metric_names: Specific metrics to analyze (optional).

        Returns:
            Dictionary of metric_name -> PeerMetrics.
        """
        # Collect all values per metric
        metric_values = defaultdict(list)

        for company_id, metrics in peer_metrics.items():
            for metric_name, value in metrics.items():
                if metric_names is None or metric_name in metric_names:
                    if value is not None:
                        metric_values[metric_name].append(value)

        # Calculate statistics for each metric
        peer_stats = {}

        for metric_name, values in metric_values.items():
            if len(values) < 2:
                continue

            values_array = np.array(values)

            peer_stats[metric_name] = PeerMetrics(
                metric_name=metric_name,
                values=values,
                mean=float(np.mean(values_array)),
                median=float(np.median(values_array)),
                std=float(np.std(values_array)),
                min_val=float(np.min(values_array)),
                max_val=float(np.max(values_array)),
                q25=float(np.percentile(values_array, 25)),
                q75=float(np.percentile(values_array, 75)),
                count=len(values)
            )

        return peer_stats

    def benchmark_company(
        self,
        company_id: str,
        company_metrics: Dict[str, float],
        peer_metrics: Dict[str, Dict[str, float]]
    ) -> BenchmarkReport:
        """
        Benchmark a company against its peer group.

        Args:
            company_id: Company identifier.
            company_metrics: Company's metric values.
            peer_metrics: Peer companies' metrics.

        Returns:
            BenchmarkReport object.
        """
        # Calculate peer statistics
        peer_stats = self.calculate_peer_statistics(peer_metrics)

        benchmarks = []
        strength_metrics = []
        weakness_metrics = []
        outlier_metrics = []
        percentiles = []

        for metric_name, value in company_metrics.items():
            if value is None or metric_name not in peer_stats:
                continue

            stats = peer_stats[metric_name]
            benchmark = self._benchmark_single_metric(
                company_id, metric_name, value, stats
            )
            benchmarks.append(benchmark)
            percentiles.append(benchmark.peer_percentile)

            # Categorize
            if benchmark.peer_percentile >= 75:
                strength_metrics.append(metric_name)
            elif benchmark.peer_percentile <= 25:
                weakness_metrics.append(metric_name)

            if benchmark.is_outlier:
                outlier_metrics.append(metric_name)

        # Calculate overall percentile
        overall_percentile = np.mean(percentiles) if percentiles else 50.0

        # Generate summary
        summary = self._generate_summary(
            company_id, overall_percentile, strength_metrics,
            weakness_metrics, outlier_metrics
        )

        return BenchmarkReport(
            company_id=company_id,
            peer_group=list(peer_metrics.keys()),
            benchmarks=benchmarks,
            overall_percentile=overall_percentile,
            strength_metrics=strength_metrics,
            weakness_metrics=weakness_metrics,
            outlier_metrics=outlier_metrics,
            peer_statistics=peer_stats,
            summary=summary
        )

    def _benchmark_single_metric(
        self,
        company_id: str,
        metric_name: str,
        value: float,
        peer_stats: PeerMetrics
    ) -> CompanyBenchmark:
        """Benchmark a single metric against peer statistics."""
        # Calculate percentile
        pct = percentile_rank(value, peer_stats.values)

        # Calculate z-score
        z = (value - peer_stats.mean) / peer_stats.std if peer_stats.std > 0 else 0

        # Calculate vs mean/median
        vs_mean = safe_divide(value - peer_stats.mean, peer_stats.mean)
        vs_median = safe_divide(value - peer_stats.median, peer_stats.median)

        # Determine quartile
        if value <= peer_stats.q25:
            quartile = 1
        elif value <= peer_stats.median:
            quartile = 2
        elif value <= peer_stats.q75:
            quartile = 3
        else:
            quartile = 4

        # Check for outliers
        is_outlier = abs(z) >= self.OUTLIER_THRESHOLD
        outlier_direction = None
        if is_outlier:
            outlier_direction = 'positive' if z > 0 else 'negative'

        return CompanyBenchmark(
            company_id=company_id,
            metric_name=metric_name,
            value=value,
            peer_percentile=pct,
            z_score=z,
            vs_mean=vs_mean,
            vs_median=vs_median,
            quartile=quartile,
            is_outlier=is_outlier,
            outlier_direction=outlier_direction
        )

    def _generate_summary(
        self,
        company_id: str,
        overall_percentile: float,
        strengths: List[str],
        weaknesses: List[str],
        outliers: List[str]
    ) -> str:
        """Generate benchmark summary."""
        # Determine overall position
        if overall_percentile >= 75:
            position = "top quartile performer"
        elif overall_percentile >= 50:
            position = "above-average performer"
        elif overall_percentile >= 25:
            position = "below-average performer"
        else:
            position = "bottom quartile performer"

        summary = f"{company_id} is a {position} vs peers (percentile: {overall_percentile:.0f}). "

        if strengths:
            summary += f"Key strengths: {', '.join(strengths[:3])}. "
        if weaknesses:
            summary += f"Key weaknesses: {', '.join(weaknesses[:3])}. "
        if outliers:
            summary += f"Outlier metrics: {', '.join(outliers[:3])}."

        return summary

    def compare_to_benchmark(
        self,
        company_id: str,
        company_metrics: Dict[str, float],
        benchmark_values: Dict[str, float],
        benchmark_type: str = "industry_average"
    ) -> Dict[str, Dict[str, float]]:
        """
        Compare company to fixed benchmark values.

        Args:
            company_id: Company identifier.
            company_metrics: Company's metrics.
            benchmark_values: Benchmark values to compare against.
            benchmark_type: Type of benchmark.

        Returns:
            Dictionary of metric comparisons.
        """
        comparisons = {}

        for metric_name, value in company_metrics.items():
            if metric_name not in benchmark_values or value is None:
                continue

            benchmark = benchmark_values[metric_name]
            diff = value - benchmark
            diff_pct = safe_divide(diff, benchmark) if benchmark != 0 else 0

            comparisons[metric_name] = {
                'company_value': value,
                'benchmark_value': benchmark,
                'difference': diff,
                'difference_percent': diff_pct,
                'benchmark_type': benchmark_type,
                'above_benchmark': value > benchmark
            }

        return comparisons

    def identify_outliers(
        self,
        peer_metrics: Dict[str, Dict[str, float]],
        threshold: float = 2.0
    ) -> Dict[str, List[Tuple[str, float, str]]]:
        """
        Identify outliers across all companies and metrics.

        Args:
            peer_metrics: All companies' metrics.
            threshold: Z-score threshold for outliers.

        Returns:
            Dictionary of metric_name -> [(company_id, z_score, direction), ...]
        """
        peer_stats = self.calculate_peer_statistics(peer_metrics)
        outliers = defaultdict(list)

        for company_id, metrics in peer_metrics.items():
            for metric_name, value in metrics.items():
                if value is None or metric_name not in peer_stats:
                    continue

                stats = peer_stats[metric_name]
                if stats.std == 0:
                    continue

                z = (value - stats.mean) / stats.std

                if abs(z) >= threshold:
                    direction = 'positive' if z > 0 else 'negative'
                    outliers[metric_name].append((company_id, z, direction))

        # Sort outliers by absolute z-score
        for metric_name in outliers:
            outliers[metric_name].sort(key=lambda x: abs(x[1]), reverse=True)

        return dict(outliers)

    def analyze_convergence(
        self,
        historical_metrics: Dict[str, Dict[str, Dict[str, float]]],
        target_company: str
    ) -> Dict[str, Any]:
        """
        Analyze whether a company is converging or diverging from peers over time.

        Args:
            historical_metrics: {period: {company_id: {metric: value}}}
            target_company: Company to analyze.

        Returns:
            Convergence analysis results.
        """
        periods = sorted(historical_metrics.keys())

        if len(periods) < 2:
            return {'error': 'Insufficient time periods for analysis'}

        convergence_analysis = {}
        all_metrics = set()

        # Collect all metrics
        for period_data in historical_metrics.values():
            for company_metrics in period_data.values():
                all_metrics.update(company_metrics.keys())

        for metric_name in all_metrics:
            z_scores_over_time = []

            for period in periods:
                period_data = historical_metrics.get(period, {})
                target_value = period_data.get(target_company, {}).get(metric_name)

                if target_value is None:
                    continue

                # Calculate peer statistics for this period
                peer_values = [
                    v.get(metric_name) for cid, v in period_data.items()
                    if cid != target_company and v.get(metric_name) is not None
                ]

                if len(peer_values) < 2:
                    continue

                mean = np.mean(peer_values)
                std = np.std(peer_values)

                if std > 0:
                    z = (target_value - mean) / std
                    z_scores_over_time.append((period, z))

            if len(z_scores_over_time) >= 2:
                # Calculate trend
                z_values = [z for _, z in z_scores_over_time]
                trend = z_values[-1] - z_values[0]  # Simple trend

                convergence_analysis[metric_name] = {
                    'z_scores': z_scores_over_time,
                    'initial_z': z_values[0],
                    'final_z': z_values[-1],
                    'trend': trend,
                    'is_converging': abs(z_values[-1]) < abs(z_values[0]),
                    'interpretation': self._interpret_trend(z_values[0], z_values[-1])
                }

        return convergence_analysis

    def _interpret_trend(self, initial_z: float, final_z: float) -> str:
        """Interpret convergence/divergence trend."""
        if abs(final_z) < 0.5 and abs(initial_z) >= 1:
            return "Strong convergence to peer average"
        elif abs(final_z) < abs(initial_z):
            return "Converging toward peer average"
        elif abs(final_z) > abs(initial_z):
            if abs(final_z) > 2:
                return "Significant divergence from peers"
            return "Diverging from peer average"
        else:
            return "Stable relative position"

    def get_peer_quartiles(
        self,
        peer_metrics: Dict[str, Dict[str, float]],
        metric_name: str
    ) -> Dict[str, List[str]]:
        """
        Group peers by quartile for a specific metric.

        Args:
            peer_metrics: All peer metrics.
            metric_name: Metric to analyze.

        Returns:
            Dictionary of quartile -> [company_ids].
        """
        values = []
        for company_id, metrics in peer_metrics.items():
            if metric_name in metrics and metrics[metric_name] is not None:
                values.append((company_id, metrics[metric_name]))

        if not values:
            return {}

        values.sort(key=lambda x: x[1], reverse=True)
        n = len(values)

        quartiles = {1: [], 2: [], 3: [], 4: []}

        for i, (company_id, value) in enumerate(values):
            quartile = min(4, (i * 4) // n + 1)
            quartiles[quartile].append(company_id)

        return quartiles

    def correlation_analysis(
        self,
        peer_metrics: Dict[str, Dict[str, float]],
        metric_x: str,
        metric_y: str
    ) -> Dict[str, Any]:
        """
        Analyze correlation between two metrics across peers.

        Args:
            peer_metrics: All peer metrics.
            metric_x: First metric.
            metric_y: Second metric.

        Returns:
            Correlation analysis results.
        """
        x_values = []
        y_values = []
        companies = []

        for company_id, metrics in peer_metrics.items():
            x = metrics.get(metric_x)
            y = metrics.get(metric_y)
            if x is not None and y is not None:
                x_values.append(x)
                y_values.append(y)
                companies.append(company_id)

        if len(x_values) < 3:
            return {'error': 'Insufficient data for correlation analysis'}

        correlation = np.corrcoef(x_values, y_values)[0, 1]

        return {
            'metric_x': metric_x,
            'metric_y': metric_y,
            'correlation': correlation,
            'interpretation': self._interpret_correlation(correlation),
            'sample_size': len(x_values),
            'companies': companies
        }

    def _interpret_correlation(self, correlation: float) -> str:
        """Interpret correlation coefficient."""
        abs_corr = abs(correlation)
        if abs_corr >= 0.7:
            strength = "strong"
        elif abs_corr >= 0.4:
            strength = "moderate"
        elif abs_corr >= 0.2:
            strength = "weak"
        else:
            return "No significant correlation"

        direction = "positive" if correlation > 0 else "negative"
        return f"{strength.title()} {direction} correlation"
