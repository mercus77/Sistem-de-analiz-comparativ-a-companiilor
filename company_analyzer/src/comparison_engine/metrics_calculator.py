"""
Metrics Calculator Module

This module provides calculation of multi-dimensional scores for company analysis,
including financial, strategic, investment, expansion, and risk dimensions.
"""

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from enum import Enum
import numpy as np

from loguru import logger

from ..utils.config import config
from ..utils.helpers import (
    normalize_value, percentile_rank, z_score, safe_divide,
    calculate_percentage_change, calculate_cagr
)


class Dimension(Enum):
    """Analysis dimensions."""
    FINANCIAL = "financial"
    STRATEGIC = "strategic"
    INVESTMENT = "investment"
    EXPANSION = "expansion"
    RISK = "risk"


@dataclass
class MetricValue:
    """Represents a single metric value with context."""

    name: str
    value: float
    unit: str
    period: str
    percentile: Optional[float] = None
    z_score: Optional[float] = None
    peer_average: Optional[float] = None
    industry_benchmark: Optional[float] = None
    normalized_score: Optional[float] = None


@dataclass
class DimensionResult:
    """Result for a single dimension."""

    dimension: Dimension
    score: float  # 0-100
    sub_scores: Dict[str, float]
    metrics: Dict[str, MetricValue]
    peer_percentile: Optional[float] = None
    interpretation: Optional[str] = None
    strengths: List[str] = field(default_factory=list)
    weaknesses: List[str] = field(default_factory=list)


@dataclass
class CompanyScorecard:
    """Complete scorecard for a company."""

    company_id: int
    company_ticker: str
    period: str
    overall_score: float
    dimension_results: Dict[Dimension, DimensionResult]
    peer_rank: Optional[int] = None
    peer_count: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class DimensionalScorer:
    """
    Calculator for multi-dimensional company scores.

    Calculates scores across 5 dimensions:
    - Financial: Revenue growth, margins, returns, cash flow
    - Strategic: Market position, pricing power, diversification
    - Investment: R&D, CapEx, M&A activity
    - Expansion: Growth rate, market entry success
    - Risk: Operational, market, execution, ESG risks

    Example:
        >>> scorer = DimensionalScorer()
        >>> result = scorer.calculate_dimension_score(
        ...     metrics={'revenue_growth_3y': 0.15, 'ebitda_margin': 0.25},
        ...     dimension=Dimension.FINANCIAL,
        ...     peer_values={'revenue_growth_3y': [0.10, 0.12, 0.18], 'ebitda_margin': [0.20, 0.22, 0.28]}
        ... )
    """

    # Dimension weights and metric configurations
    DIMENSION_CONFIGS = {
        Dimension.FINANCIAL: {
            'weight': 0.25,
            'metrics': {
                'revenue_growth_3y': {'weight': 0.25, 'higher_better': True, 'unit': '%'},
                'ebitda_margin': {'weight': 0.20, 'higher_better': True, 'unit': '%'},
                'roic': {'weight': 0.20, 'higher_better': True, 'unit': '%'},
                'fcf_conversion': {'weight': 0.20, 'higher_better': True, 'unit': '%'},
                'leverage': {'weight': 0.15, 'higher_better': False, 'unit': 'x'}
            }
        },
        Dimension.STRATEGIC: {
            'weight': 0.20,
            'metrics': {
                'pricing_power': {'weight': 0.30, 'higher_better': True, 'unit': 'score'},
                'market_position': {'weight': 0.25, 'higher_better': True, 'unit': 'score'},
                'geographic_diversity': {'weight': 0.25, 'higher_better': True, 'unit': 'score'},
                'product_mix_evolution': {'weight': 0.20, 'higher_better': True, 'unit': 'score'}
            }
        },
        Dimension.INVESTMENT: {
            'weight': 0.20,
            'metrics': {
                'capex_intensity': {'weight': 0.30, 'higher_better': True, 'unit': '%'},
                'rd_spend': {'weight': 0.25, 'higher_better': True, 'unit': '%'},
                'ma_activity': {'weight': 0.25, 'higher_better': True, 'unit': 'score'},
                'digital_investment': {'weight': 0.20, 'higher_better': True, 'unit': 'score'}
            }
        },
        Dimension.EXPANSION: {
            'weight': 0.20,
            'metrics': {
                'growth_rate': {'weight': 0.35, 'higher_better': True, 'unit': '%'},
                'expansion_method': {'weight': 0.30, 'higher_better': True, 'unit': 'score'},
                'market_entry_success': {'weight': 0.35, 'higher_better': True, 'unit': 'score'}
            }
        },
        Dimension.RISK: {
            'weight': 0.15,
            'metrics': {
                'operational_risks': {'weight': 0.30, 'higher_better': False, 'unit': 'score'},
                'market_risks': {'weight': 0.25, 'higher_better': False, 'unit': 'score'},
                'execution_risks': {'weight': 0.25, 'higher_better': False, 'unit': 'score'},
                'esg_risks': {'weight': 0.20, 'higher_better': False, 'unit': 'score'}
            }
        }
    }

    def __init__(self, custom_weights: Optional[Dict[str, float]] = None):
        """
        Initialize the scorer.

        Args:
            custom_weights: Optional custom weights for dimensions.
        """
        self.dimension_weights = custom_weights or config.scoring.dimension_weights

    def calculate_dimension_score(
        self,
        metrics: Dict[str, float],
        dimension: Dimension,
        peer_values: Optional[Dict[str, List[float]]] = None
    ) -> DimensionResult:
        """
        Calculate score for a single dimension.

        Args:
            metrics: Dictionary of metric_name -> value.
            dimension: Dimension to calculate.
            peer_values: Optional peer values for normalization.

        Returns:
            DimensionResult object.
        """
        dim_config = self.DIMENSION_CONFIGS[dimension]
        metric_configs = dim_config['metrics']

        sub_scores = {}
        metric_values = {}
        weights_sum = 0
        weighted_score = 0

        for metric_name, metric_config in metric_configs.items():
            if metric_name not in metrics or metrics[metric_name] is None:
                continue

            value = metrics[metric_name]
            weight = metric_config['weight']
            higher_better = metric_config['higher_better']

            # Get peer values for this metric
            peer_vals = peer_values.get(metric_name) if peer_values else None

            # Calculate normalized score
            normalized = self._normalize_metric(value, peer_vals, higher_better)

            sub_scores[metric_name] = normalized
            weights_sum += weight
            weighted_score += normalized * weight

            # Create metric value object
            metric_values[metric_name] = MetricValue(
                name=metric_name,
                value=value,
                unit=metric_config['unit'],
                period='TTM',
                percentile=percentile_rank(value, peer_vals) if peer_vals else None,
                z_score=z_score(value, peer_vals) if peer_vals else None,
                peer_average=np.mean(peer_vals) if peer_vals else None,
                normalized_score=normalized
            )

        # Calculate final dimension score
        if weights_sum > 0:
            dimension_score = (weighted_score / weights_sum)
        else:
            dimension_score = 50.0  # Default neutral score

        # Generate interpretation
        interpretation = self._interpret_dimension_score(dimension, dimension_score, sub_scores)

        # Identify strengths and weaknesses
        strengths, weaknesses = self._identify_strengths_weaknesses(sub_scores, metric_configs)

        return DimensionResult(
            dimension=dimension,
            score=dimension_score,
            sub_scores=sub_scores,
            metrics=metric_values,
            interpretation=interpretation,
            strengths=strengths,
            weaknesses=weaknesses
        )

    def calculate_all_dimensions(
        self,
        metrics: Dict[str, float],
        peer_values: Optional[Dict[str, List[float]]] = None
    ) -> Dict[Dimension, DimensionResult]:
        """
        Calculate scores for all dimensions.

        Args:
            metrics: Dictionary of all metric values.
            peer_values: Optional peer values for all metrics.

        Returns:
            Dictionary of dimension -> DimensionResult.
        """
        results = {}
        for dimension in Dimension:
            results[dimension] = self.calculate_dimension_score(
                metrics, dimension, peer_values
            )
        return results

    def calculate_overall_score(
        self,
        dimension_results: Dict[Dimension, DimensionResult]
    ) -> float:
        """
        Calculate overall score from dimension results.

        Args:
            dimension_results: Dictionary of dimension results.

        Returns:
            Overall score (0-100).
        """
        weighted_sum = 0
        weight_total = 0

        for dimension, result in dimension_results.items():
            weight = self.dimension_weights.get(dimension.value, 0.20)
            weighted_sum += result.score * weight
            weight_total += weight

        if weight_total > 0:
            return weighted_sum / weight_total
        return 50.0

    def create_scorecard(
        self,
        company_id: int,
        company_ticker: str,
        metrics: Dict[str, float],
        peer_values: Optional[Dict[str, List[float]]] = None,
        period: str = "TTM"
    ) -> CompanyScorecard:
        """
        Create a complete scorecard for a company.

        Args:
            company_id: Company database ID.
            company_ticker: Company ticker symbol.
            metrics: All metric values.
            peer_values: Peer values for normalization.
            period: Analysis period.

        Returns:
            CompanyScorecard object.
        """
        dimension_results = self.calculate_all_dimensions(metrics, peer_values)
        overall_score = self.calculate_overall_score(dimension_results)

        return CompanyScorecard(
            company_id=company_id,
            company_ticker=company_ticker,
            period=period,
            overall_score=overall_score,
            dimension_results=dimension_results,
            metadata={
                'metrics_count': len(metrics),
                'has_peer_comparison': peer_values is not None
            }
        )

    def _normalize_metric(
        self,
        value: float,
        peer_values: Optional[List[float]],
        higher_better: bool
    ) -> float:
        """
        Normalize a metric value to 0-100 scale.

        Args:
            value: Metric value.
            peer_values: Peer values for context.
            higher_better: Whether higher values are better.

        Returns:
            Normalized score (0-100).
        """
        if peer_values and len(peer_values) > 1:
            # Use percentile-based normalization
            pct = percentile_rank(value, peer_values)
            if not higher_better:
                pct = 100 - pct
            return pct
        else:
            # Use simple normalization based on reasonable bounds
            # This is a fallback when peer data isn't available
            if higher_better:
                # Assume reasonable range and normalize
                normalized = min(max(value * 100, 0), 100) if abs(value) < 1 else min(max(value, 0), 100)
            else:
                # Invert for lower-is-better metrics
                normalized = max(100 - (value * 10), 0) if value > 0 else 100

            return normalized

    def _interpret_dimension_score(
        self,
        dimension: Dimension,
        score: float,
        sub_scores: Dict[str, float]
    ) -> str:
        """Generate interpretation of dimension score."""
        if score >= 80:
            strength = "excellent"
        elif score >= 60:
            strength = "strong"
        elif score >= 40:
            strength = "moderate"
        elif score >= 20:
            strength = "weak"
        else:
            strength = "very weak"

        # Find best and worst metrics
        if sub_scores:
            best_metric = max(sub_scores.items(), key=lambda x: x[1])
            worst_metric = min(sub_scores.items(), key=lambda x: x[1])

            return (f"{strength.title()} {dimension.value} performance. "
                    f"Best: {best_metric[0].replace('_', ' ')} ({best_metric[1]:.0f}/100). "
                    f"Weakest: {worst_metric[0].replace('_', ' ')} ({worst_metric[1]:.0f}/100).")

        return f"{strength.title()} {dimension.value} performance."

    def _identify_strengths_weaknesses(
        self,
        sub_scores: Dict[str, float],
        metric_configs: Dict[str, Dict]
    ) -> Tuple[List[str], List[str]]:
        """Identify strengths and weaknesses from sub-scores."""
        strengths = []
        weaknesses = []

        for metric_name, score in sub_scores.items():
            display_name = metric_name.replace('_', ' ').title()
            if score >= 70:
                strengths.append(f"{display_name} ({score:.0f}/100)")
            elif score <= 30:
                weaknesses.append(f"{display_name} ({score:.0f}/100)")

        return strengths, weaknesses


class FinancialMetricsCalculator:
    """
    Calculator for financial metrics from raw financial data.
    """

    def calculate_growth_metrics(
        self,
        revenues: List[float],
        years: int = 3
    ) -> Dict[str, float]:
        """
        Calculate growth-related metrics.

        Args:
            revenues: List of revenue values (oldest to newest).
            years: Number of years for CAGR.

        Returns:
            Dictionary of growth metrics.
        """
        if len(revenues) < 2:
            return {}

        metrics = {}

        # Year-over-year growth
        if len(revenues) >= 2:
            metrics['revenue_growth_yoy'] = calculate_percentage_change(
                revenues[-1], revenues[-2]
            )

        # 3-year CAGR
        if len(revenues) >= years + 1:
            cagr = calculate_cagr(revenues[-(years+1)], revenues[-1], years)
            if cagr is not None:
                metrics['revenue_growth_3y'] = cagr

        return metrics

    def calculate_profitability_metrics(
        self,
        revenue: float,
        gross_profit: Optional[float],
        operating_income: Optional[float],
        ebitda: Optional[float],
        net_income: Optional[float]
    ) -> Dict[str, float]:
        """
        Calculate profitability metrics.

        Args:
            revenue: Total revenue.
            gross_profit: Gross profit.
            operating_income: Operating income.
            ebitda: EBITDA.
            net_income: Net income.

        Returns:
            Dictionary of profitability metrics.
        """
        metrics = {}

        if revenue and revenue > 0:
            if gross_profit is not None:
                metrics['gross_margin'] = gross_profit / revenue
            if operating_income is not None:
                metrics['operating_margin'] = operating_income / revenue
            if ebitda is not None:
                metrics['ebitda_margin'] = ebitda / revenue
            if net_income is not None:
                metrics['net_margin'] = net_income / revenue

        return metrics

    def calculate_return_metrics(
        self,
        net_income: float,
        total_equity: Optional[float],
        total_assets: Optional[float],
        invested_capital: Optional[float]
    ) -> Dict[str, float]:
        """
        Calculate return metrics.

        Args:
            net_income: Net income.
            total_equity: Total shareholders' equity.
            total_assets: Total assets.
            invested_capital: Invested capital.

        Returns:
            Dictionary of return metrics.
        """
        metrics = {}

        if net_income:
            if total_equity and total_equity > 0:
                metrics['roe'] = net_income / total_equity
            if total_assets and total_assets > 0:
                metrics['roa'] = net_income / total_assets
            if invested_capital and invested_capital > 0:
                metrics['roic'] = net_income / invested_capital

        return metrics

    def calculate_cash_flow_metrics(
        self,
        operating_cash_flow: float,
        capex: float,
        net_income: Optional[float],
        revenue: Optional[float]
    ) -> Dict[str, float]:
        """
        Calculate cash flow metrics.

        Args:
            operating_cash_flow: Operating cash flow.
            capex: Capital expenditures.
            net_income: Net income.
            revenue: Revenue.

        Returns:
            Dictionary of cash flow metrics.
        """
        metrics = {}

        # Free cash flow
        fcf = operating_cash_flow + capex  # capex is usually negative
        metrics['free_cash_flow'] = fcf

        # FCF conversion (FCF / Net Income)
        if net_income and net_income > 0:
            metrics['fcf_conversion'] = fcf / net_income

        # FCF margin
        if revenue and revenue > 0:
            metrics['fcf_margin'] = fcf / revenue

        # CapEx intensity
        if revenue and revenue > 0:
            metrics['capex_intensity'] = abs(capex) / revenue

        return metrics

    def calculate_leverage_metrics(
        self,
        total_debt: float,
        total_equity: float,
        ebitda: Optional[float]
    ) -> Dict[str, float]:
        """
        Calculate leverage metrics.

        Args:
            total_debt: Total debt.
            total_equity: Total equity.
            ebitda: EBITDA.

        Returns:
            Dictionary of leverage metrics.
        """
        metrics = {}

        if total_equity and total_equity > 0:
            metrics['debt_to_equity'] = total_debt / total_equity

        if ebitda and ebitda > 0:
            metrics['leverage'] = total_debt / ebitda  # Debt/EBITDA

        metrics['net_debt'] = total_debt  # Simplified, would subtract cash

        return metrics

    def calculate_all_metrics(
        self,
        financial_data: Dict[str, Any]
    ) -> Dict[str, float]:
        """
        Calculate all financial metrics from raw data.

        Args:
            financial_data: Dictionary containing financial data.

        Returns:
            Dictionary of all calculated metrics.
        """
        metrics = {}

        # Growth metrics
        if 'revenues' in financial_data:
            metrics.update(self.calculate_growth_metrics(financial_data['revenues']))

        # Profitability
        if 'revenue' in financial_data:
            metrics.update(self.calculate_profitability_metrics(
                financial_data['revenue'],
                financial_data.get('gross_profit'),
                financial_data.get('operating_income'),
                financial_data.get('ebitda'),
                financial_data.get('net_income')
            ))

        # Returns
        if 'net_income' in financial_data:
            metrics.update(self.calculate_return_metrics(
                financial_data['net_income'],
                financial_data.get('total_equity'),
                financial_data.get('total_assets'),
                financial_data.get('invested_capital')
            ))

        # Cash flow
        if 'operating_cash_flow' in financial_data:
            metrics.update(self.calculate_cash_flow_metrics(
                financial_data['operating_cash_flow'],
                financial_data.get('capex', 0),
                financial_data.get('net_income'),
                financial_data.get('revenue')
            ))

        # Leverage
        if 'total_debt' in financial_data:
            metrics.update(self.calculate_leverage_metrics(
                financial_data['total_debt'],
                financial_data.get('total_equity', 1),
                financial_data.get('ebitda')
            ))

        return metrics
