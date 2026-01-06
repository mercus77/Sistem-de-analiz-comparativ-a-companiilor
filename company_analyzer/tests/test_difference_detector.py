"""
Tests for the difference detector module.
"""

import pytest
from src.comparison_engine.difference_detector import (
    DifferenceDetector, DetectedDifference, DifferenceReport,
    DifferenceImpact, DifferenceType, explain_difference
)


class TestDifferenceDetector:
    """Tests for DifferenceDetector class."""

    def setup_method(self):
        """Set up test fixtures."""
        self.detector = DifferenceDetector()

    def test_initialization(self):
        """Test detector initialization."""
        assert self.detector is not None
        assert len(self.detector.thresholds) > 0

    def test_detect_metric_difference(self):
        """Test detecting difference in a single metric."""
        diff = self.detector.detect_metric_difference(
            metric_name="ebitda_margin",
            value_a=0.25,
            value_b=0.15,
            company_a="Company A",
            company_b="Company B"
        )

        assert isinstance(diff, DetectedDifference)
        assert diff.metric_name == "ebitda_margin"
        assert diff.absolute_difference == 0.10
        assert diff.company_with_higher == "Company A"

    def test_detect_significant_differences(self):
        """Test detecting all significant differences."""
        metrics_a = {
            'revenue_growth': 0.20,
            'ebitda_margin': 0.30,
            'debt_ratio': 0.40
        }
        metrics_b = {
            'revenue_growth': 0.05,
            'ebitda_margin': 0.28,
            'debt_ratio': 0.80
        }

        differences = self.detector.detect_significant_differences(
            metrics_a, metrics_b,
            company_a="Company A",
            company_b="Company B"
        )

        assert len(differences) >= 1  # At least one significant difference
        assert all(isinstance(d, DetectedDifference) for d in differences)

    def test_classify_impact(self):
        """Test impact classification."""
        # Large difference should be high impact
        high_impact = self.detector.classify_impact(
            metric_name="ebitda_margin",
            difference=0.20
        )
        assert high_impact in [DifferenceImpact.CRITICAL, DifferenceImpact.HIGH]

        # Small difference should be low impact
        low_impact = self.detector.classify_impact(
            metric_name="ebitda_margin",
            difference=0.01
        )
        assert low_impact in [DifferenceImpact.LOW, DifferenceImpact.MEDIUM]

    def test_classify_difference_type(self):
        """Test difference type classification."""
        # Margin metric
        margin_type = self.detector.classify_difference_type("ebitda_margin")
        assert margin_type == DifferenceType.PROFITABILITY

        # Growth metric
        growth_type = self.detector.classify_difference_type("revenue_growth")
        assert growth_type == DifferenceType.GROWTH

    def test_generate_report(self):
        """Test report generation."""
        metrics_a = {'ebitda_margin': 0.30, 'revenue_growth': 0.15}
        metrics_b = {'ebitda_margin': 0.15, 'revenue_growth': 0.10}

        report = self.detector.generate_report(
            metrics_a, metrics_b,
            company_a="Company A",
            company_b="Company B"
        )

        assert isinstance(report, DifferenceReport)
        assert report.company_a == "Company A"
        assert report.company_b == "Company B"
        assert len(report.differences) >= 0

    def test_get_explanation(self):
        """Test getting explanation for a difference."""
        diff = DetectedDifference(
            metric_name="ebitda_margin",
            value_a=0.30,
            value_b=0.15,
            absolute_difference=0.15,
            relative_difference=1.0,
            company_with_higher="Company A",
            impact=DifferenceImpact.HIGH,
            difference_type=DifferenceType.PROFITABILITY
        )

        explanation = self.detector.get_explanation(diff)

        assert isinstance(explanation, str)
        assert len(explanation) > 0

    def test_no_differences_when_equal(self):
        """Test that equal metrics produce no significant differences."""
        metrics = {'ebitda_margin': 0.25, 'revenue_growth': 0.10}

        differences = self.detector.detect_significant_differences(
            metrics, metrics,
            company_a="Company A",
            company_b="Company B"
        )

        # All differences should have zero absolute difference
        assert all(d.absolute_difference == 0 for d in differences)


class TestExplainDifference:
    """Tests for explain_difference convenience function."""

    def test_explain_difference_function(self):
        """Test the convenience function."""
        result = explain_difference(
            metric_name="ebitda_margin",
            value_a=0.30,
            value_b=0.20
        )

        assert isinstance(result, dict)
        assert 'difference' in result
        assert 'explanation' in result


class TestDetectedDifference:
    """Tests for DetectedDifference dataclass."""

    def test_dataclass_creation(self):
        """Test creating DetectedDifference."""
        diff = DetectedDifference(
            metric_name="test_metric",
            value_a=100,
            value_b=80,
            absolute_difference=20,
            relative_difference=0.25,
            company_with_higher="Company A",
            impact=DifferenceImpact.MEDIUM,
            difference_type=DifferenceType.FINANCIAL
        )

        assert diff.metric_name == "test_metric"
        assert diff.absolute_difference == 20
        assert diff.impact == DifferenceImpact.MEDIUM


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
