"""
Difference Detector Module

This module identifies and categorizes material differences between companies
across multiple dimensions, with explanations for each difference.
"""

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from enum import Enum
import numpy as np

from loguru import logger

from ..utils.config import config
from ..utils.helpers import calculate_percentage_change, safe_divide


class DifferenceImpact(Enum):
    """Impact level of a difference."""
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    NEGLIGIBLE = "negligible"


class DifferenceType(Enum):
    """Type of difference identified."""
    QUANTITATIVE = "quantitative"
    QUALITATIVE = "qualitative"
    STRATEGIC = "strategic"
    OPERATIONAL = "operational"
    FINANCIAL = "financial"
    RISK = "risk"


@dataclass
class DetectedDifference:
    """Represents a detected difference between companies."""

    metric_name: str
    dimension: str
    company_a_value: Any
    company_b_value: Any
    difference_amount: float
    difference_percentage: Optional[float]
    impact: DifferenceImpact
    difference_type: DifferenceType
    direction: str  # 'A_higher', 'B_higher', 'equal'
    explanation: str
    implications: List[str] = field(default_factory=list)
    confidence: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_material(self) -> bool:
        """Check if difference is material (medium impact or higher)."""
        return self.impact in [DifferenceImpact.CRITICAL, DifferenceImpact.HIGH, DifferenceImpact.MEDIUM]


@dataclass
class DifferenceReport:
    """Complete difference analysis report."""

    company_a_id: str
    company_b_id: str
    all_differences: List[DetectedDifference]
    material_differences: List[DetectedDifference]
    by_dimension: Dict[str, List[DetectedDifference]]
    by_impact: Dict[DifferenceImpact, List[DetectedDifference]]
    summary: str
    key_insights: List[str]
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def critical_count(self) -> int:
        return len(self.by_impact.get(DifferenceImpact.CRITICAL, []))

    @property
    def high_count(self) -> int:
        return len(self.by_impact.get(DifferenceImpact.HIGH, []))


class DifferenceDetector:
    """
    Detector for identifying material differences between companies.

    Analyzes metrics across dimensions and identifies significant differences
    with categorization by impact level and explanatory context.

    Example:
        >>> detector = DifferenceDetector()
        >>> report = detector.detect_differences(
        ...     metrics_a={'ebitda_margin': 0.35, 'revenue_growth': 0.15},
        ...     metrics_b={'ebitda_margin': 0.18, 'revenue_growth': 0.08},
        ...     company_a_id='AAPL', company_b_id='MSFT'
        ... )
    """

    # Default thresholds for difference impact
    THRESHOLDS = {
        'critical': 0.50,    # >50% difference
        'high': 0.30,        # >30% difference
        'medium': 0.20,      # >20% difference
        'low': 0.10          # >10% difference
    }

    # Metric-specific configurations
    METRIC_CONFIG = {
        'revenue_growth_3y': {
            'dimension': 'financial',
            'type': DifferenceType.FINANCIAL,
            'display_name': 'Revenue Growth (3Y CAGR)',
            'format': 'percentage',
            'higher_better': True
        },
        'ebitda_margin': {
            'dimension': 'financial',
            'type': DifferenceType.FINANCIAL,
            'display_name': 'EBITDA Margin',
            'format': 'percentage',
            'higher_better': True
        },
        'roic': {
            'dimension': 'financial',
            'type': DifferenceType.FINANCIAL,
            'display_name': 'Return on Invested Capital',
            'format': 'percentage',
            'higher_better': True
        },
        'fcf_conversion': {
            'dimension': 'financial',
            'type': DifferenceType.FINANCIAL,
            'display_name': 'Free Cash Flow Conversion',
            'format': 'percentage',
            'higher_better': True
        },
        'leverage': {
            'dimension': 'financial',
            'type': DifferenceType.FINANCIAL,
            'display_name': 'Debt/EBITDA Leverage',
            'format': 'ratio',
            'higher_better': False
        },
        'market_position': {
            'dimension': 'strategic',
            'type': DifferenceType.STRATEGIC,
            'display_name': 'Market Position Score',
            'format': 'score',
            'higher_better': True
        },
        'pricing_power': {
            'dimension': 'strategic',
            'type': DifferenceType.STRATEGIC,
            'display_name': 'Pricing Power',
            'format': 'score',
            'higher_better': True
        },
        'rd_spend': {
            'dimension': 'investment',
            'type': DifferenceType.STRATEGIC,
            'display_name': 'R&D Spending (% of Revenue)',
            'format': 'percentage',
            'higher_better': True
        },
        'capex_intensity': {
            'dimension': 'investment',
            'type': DifferenceType.OPERATIONAL,
            'display_name': 'CapEx Intensity',
            'format': 'percentage',
            'higher_better': True
        },
        'operational_risks': {
            'dimension': 'risk',
            'type': DifferenceType.RISK,
            'display_name': 'Operational Risk Score',
            'format': 'score',
            'higher_better': False
        },
        'market_risks': {
            'dimension': 'risk',
            'type': DifferenceType.RISK,
            'display_name': 'Market Risk Score',
            'format': 'score',
            'higher_better': False
        }
    }

    def __init__(
        self,
        thresholds: Optional[Dict[str, float]] = None
    ):
        """
        Initialize the detector.

        Args:
            thresholds: Custom impact thresholds.
        """
        self.thresholds = thresholds or config.scoring.difference_thresholds or self.THRESHOLDS

    def detect_differences(
        self,
        metrics_a: Dict[str, float],
        metrics_b: Dict[str, float],
        company_a_id: str,
        company_b_id: str,
        include_qualitative: bool = True
    ) -> DifferenceReport:
        """
        Detect all differences between two companies.

        Args:
            metrics_a: Metrics for company A.
            metrics_b: Metrics for company B.
            company_a_id: Identifier for company A.
            company_b_id: Identifier for company B.
            include_qualitative: Include qualitative differences.

        Returns:
            DifferenceReport object.
        """
        all_differences = []

        # Get all metrics present in either company
        all_metrics = set(metrics_a.keys()) | set(metrics_b.keys())

        for metric_name in all_metrics:
            value_a = metrics_a.get(metric_name)
            value_b = metrics_b.get(metric_name)

            if value_a is None or value_b is None:
                continue

            difference = self._analyze_difference(
                metric_name, value_a, value_b,
                company_a_id, company_b_id
            )

            if difference:
                all_differences.append(difference)

        # Sort by impact
        all_differences.sort(key=lambda x: self._impact_priority(x.impact))

        # Categorize differences
        material_differences = [d for d in all_differences if d.is_material]

        by_dimension = self._group_by_dimension(all_differences)
        by_impact = self._group_by_impact(all_differences)

        # Generate summary and insights
        summary = self._generate_summary(company_a_id, company_b_id, all_differences)
        key_insights = self._extract_key_insights(material_differences)

        return DifferenceReport(
            company_a_id=company_a_id,
            company_b_id=company_b_id,
            all_differences=all_differences,
            material_differences=material_differences,
            by_dimension=by_dimension,
            by_impact=by_impact,
            summary=summary,
            key_insights=key_insights,
            metadata={
                'total_metrics_compared': len(all_metrics),
                'material_difference_count': len(material_differences)
            }
        )

    def _analyze_difference(
        self,
        metric_name: str,
        value_a: float,
        value_b: float,
        company_a_id: str,
        company_b_id: str
    ) -> Optional[DetectedDifference]:
        """Analyze a single metric difference."""
        # Get metric configuration
        config = self.METRIC_CONFIG.get(metric_name, {
            'dimension': 'other',
            'type': DifferenceType.QUANTITATIVE,
            'display_name': metric_name.replace('_', ' ').title(),
            'format': 'number',
            'higher_better': True
        })

        # Calculate difference
        difference_amount = value_a - value_b
        abs_diff = abs(difference_amount)

        # Calculate percentage difference
        avg_value = (abs(value_a) + abs(value_b)) / 2
        if avg_value > 0:
            difference_percentage = abs_diff / avg_value
        else:
            difference_percentage = 0

        # Determine direction
        if difference_amount > 0:
            direction = 'A_higher'
        elif difference_amount < 0:
            direction = 'B_higher'
        else:
            direction = 'equal'

        # Determine impact
        impact = self._determine_impact(difference_percentage)

        # Skip negligible differences
        if impact == DifferenceImpact.NEGLIGIBLE:
            return None

        # Generate explanation
        explanation = self._generate_explanation(
            metric_name, value_a, value_b,
            company_a_id, company_b_id,
            config, difference_percentage
        )

        # Generate implications
        implications = self._generate_implications(
            metric_name, direction, impact, config
        )

        return DetectedDifference(
            metric_name=metric_name,
            dimension=config['dimension'],
            company_a_value=value_a,
            company_b_value=value_b,
            difference_amount=difference_amount,
            difference_percentage=difference_percentage,
            impact=impact,
            difference_type=config['type'],
            direction=direction,
            explanation=explanation,
            implications=implications,
            metadata={
                'display_name': config['display_name'],
                'format': config['format'],
                'higher_better': config['higher_better']
            }
        )

    def _determine_impact(self, percentage_diff: float) -> DifferenceImpact:
        """Determine impact level from percentage difference."""
        if percentage_diff >= self.thresholds['critical']:
            return DifferenceImpact.CRITICAL
        elif percentage_diff >= self.thresholds['high']:
            return DifferenceImpact.HIGH
        elif percentage_diff >= self.thresholds['medium']:
            return DifferenceImpact.MEDIUM
        elif percentage_diff >= self.thresholds['low']:
            return DifferenceImpact.LOW
        else:
            return DifferenceImpact.NEGLIGIBLE

    def _impact_priority(self, impact: DifferenceImpact) -> int:
        """Get sort priority for impact level."""
        priorities = {
            DifferenceImpact.CRITICAL: 0,
            DifferenceImpact.HIGH: 1,
            DifferenceImpact.MEDIUM: 2,
            DifferenceImpact.LOW: 3,
            DifferenceImpact.NEGLIGIBLE: 4
        }
        return priorities.get(impact, 5)

    def _generate_explanation(
        self,
        metric_name: str,
        value_a: float,
        value_b: float,
        company_a: str,
        company_b: str,
        config: Dict,
        diff_pct: float
    ) -> str:
        """Generate human-readable explanation for a difference."""
        display_name = config['display_name']
        format_type = config['format']
        higher_better = config['higher_better']

        # Format values
        if format_type == 'percentage':
            val_a_str = f"{value_a * 100:.1f}%"
            val_b_str = f"{value_b * 100:.1f}%"
        elif format_type == 'ratio':
            val_a_str = f"{value_a:.1f}x"
            val_b_str = f"{value_b:.1f}x"
        else:
            val_a_str = f"{value_a:.2f}"
            val_b_str = f"{value_b:.2f}"

        # Determine which is better
        if value_a > value_b:
            better = company_a if higher_better else company_b
            diff_direction = "higher" if higher_better else "lower"
        else:
            better = company_b if higher_better else company_a
            diff_direction = "higher" if higher_better else "lower"

        explanation = (
            f"{company_a} has {display_name} of {val_a_str} vs {company_b}'s {val_b_str}, "
            f"a {diff_pct * 100:.0f}% difference. "
        )

        if higher_better:
            if value_a > value_b:
                explanation += f"{company_a} demonstrates stronger performance on this metric."
            else:
                explanation += f"{company_b} demonstrates stronger performance on this metric."
        else:
            if value_a < value_b:
                explanation += f"{company_a} has a more favorable position on this metric."
            else:
                explanation += f"{company_b} has a more favorable position on this metric."

        return explanation

    def _generate_implications(
        self,
        metric_name: str,
        direction: str,
        impact: DifferenceImpact,
        config: Dict
    ) -> List[str]:
        """Generate implications of a difference."""
        implications = []
        dimension = config['dimension']
        higher_better = config['higher_better']

        # Generic implications by dimension
        dimension_implications = {
            'financial': [
                "May indicate different capital allocation strategies",
                "Could reflect varying operational efficiency",
                "May impact valuation multiples"
            ],
            'strategic': [
                "Suggests different competitive positioning",
                "May indicate varying market power",
                "Could affect long-term growth trajectory"
            ],
            'investment': [
                "Reflects different investment priorities",
                "May indicate varying growth strategies",
                "Could impact future competitive position"
            ],
            'risk': [
                "May require different risk management approaches",
                "Could affect cost of capital",
                "May impact investor perception"
            ]
        }

        # Add dimension-specific implications
        if dimension in dimension_implications:
            if impact in [DifferenceImpact.CRITICAL, DifferenceImpact.HIGH]:
                implications.extend(dimension_implications[dimension][:2])
            else:
                implications.append(dimension_implications[dimension][0])

        return implications

    def _group_by_dimension(
        self,
        differences: List[DetectedDifference]
    ) -> Dict[str, List[DetectedDifference]]:
        """Group differences by dimension."""
        by_dimension = {}
        for diff in differences:
            if diff.dimension not in by_dimension:
                by_dimension[diff.dimension] = []
            by_dimension[diff.dimension].append(diff)
        return by_dimension

    def _group_by_impact(
        self,
        differences: List[DetectedDifference]
    ) -> Dict[DifferenceImpact, List[DetectedDifference]]:
        """Group differences by impact level."""
        by_impact = {}
        for diff in differences:
            if diff.impact not in by_impact:
                by_impact[diff.impact] = []
            by_impact[diff.impact].append(diff)
        return by_impact

    def _generate_summary(
        self,
        company_a: str,
        company_b: str,
        differences: List[DetectedDifference]
    ) -> str:
        """Generate executive summary of differences."""
        total = len(differences)
        critical = sum(1 for d in differences if d.impact == DifferenceImpact.CRITICAL)
        high = sum(1 for d in differences if d.impact == DifferenceImpact.HIGH)
        medium = sum(1 for d in differences if d.impact == DifferenceImpact.MEDIUM)

        # Count A vs B advantages
        a_advantages = sum(1 for d in differences
                         if d.direction == 'A_higher' and d.metadata.get('higher_better', True))
        b_advantages = sum(1 for d in differences
                         if d.direction == 'B_higher' and d.metadata.get('higher_better', True))

        summary = f"Comparison of {company_a} vs {company_b} identified {total} differences. "

        if critical > 0:
            summary += f"{critical} critical, "
        if high > 0:
            summary += f"{high} high-impact, "
        if medium > 0:
            summary += f"{medium} medium-impact differences. "

        if a_advantages > b_advantages:
            summary += f"{company_a} shows advantages in more metrics ({a_advantages} vs {b_advantages})."
        elif b_advantages > a_advantages:
            summary += f"{company_b} shows advantages in more metrics ({b_advantages} vs {a_advantages})."
        else:
            summary += "Both companies show similar numbers of advantages."

        return summary

    def _extract_key_insights(
        self,
        material_differences: List[DetectedDifference]
    ) -> List[str]:
        """Extract key insights from material differences."""
        insights = []

        for diff in material_differences[:5]:  # Top 5 differences
            display_name = diff.metadata.get('display_name', diff.metric_name)
            insights.append(
                f"{display_name}: {diff.impact.value.upper()} impact - {diff.explanation[:100]}..."
            )

        return insights


def explain_difference(
    company_a_metric: float,
    company_b_metric: float,
    metric_name: str,
    context: Optional[Dict[str, Any]] = None
) -> str:
    """
    Generate a human-readable explanation for a metric difference.

    Args:
        company_a_metric: Metric value for company A.
        company_b_metric: Metric value for company B.
        metric_name: Name of the metric.
        context: Optional additional context.

    Returns:
        Explanation string.

    Example:
        >>> explain_difference(0.35, 0.18, 'ebitda_margin')
        "Company A has 35% EBITDA margin vs Company B's 18%, primarily due to..."
    """
    context = context or {}
    company_a = context.get('company_a_name', 'Company A')
    company_b = context.get('company_b_name', 'Company B')

    detector = DifferenceDetector()
    diff = detector._analyze_difference(
        metric_name,
        company_a_metric,
        company_b_metric,
        company_a,
        company_b
    )

    if diff:
        return diff.explanation

    return f"{metric_name}: {company_a} has {company_a_metric} vs {company_b}'s {company_b_metric}."
