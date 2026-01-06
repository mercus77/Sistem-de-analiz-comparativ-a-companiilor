"""
Tests for the metrics calculator module.
"""

import pytest
from src.comparison_engine.metrics_calculator import (
    DimensionalScorer, FinancialMetricsCalculator, Dimension,
    MetricValue, DimensionResult, CompanyScorecard
)


class TestDimensionalScorer:
    """Tests for DimensionalScorer class."""

    def setup_method(self):
        """Set up test fixtures."""
        self.scorer = DimensionalScorer()

    def test_initialization(self):
        """Test scorer initialization."""
        assert self.scorer is not None
        assert len(self.scorer.DIMENSION_CONFIGS) == 5

    def test_calculate_financial_dimension(self):
        """Test financial dimension calculation."""
        metrics = {
            'revenue_growth_3y': 0.15,
            'ebitda_margin': 0.25,
            'roic': 0.18,
            'fcf_conversion': 0.90,
            'leverage': 2.0
        }

        result = self.scorer.calculate_dimension_score(
            metrics, Dimension.FINANCIAL
        )

        assert isinstance(result, DimensionResult)
        assert result.dimension == Dimension.FINANCIAL
        assert 0 <= result.score <= 100
        assert len(result.sub_scores) > 0

    def test_calculate_with_peer_values(self):
        """Test calculation with peer normalization."""
        metrics = {
            'ebitda_margin': 0.30
        }
        peer_values = {
            'ebitda_margin': [0.15, 0.20, 0.25, 0.35]
        }

        result = self.scorer.calculate_dimension_score(
            metrics, Dimension.FINANCIAL, peer_values
        )

        assert result.score > 50  # Above median

    def test_calculate_all_dimensions(self):
        """Test calculating all dimensions at once."""
        metrics = {
            'revenue_growth_3y': 0.10,
            'ebitda_margin': 0.20,
            'market_position': 70,
            'capex_intensity': 0.05,
            'growth_rate': 0.08,
            'operational_risks': 30
        }

        results = self.scorer.calculate_all_dimensions(metrics)

        assert len(results) == 5
        assert all(isinstance(r, DimensionResult) for r in results.values())

    def test_calculate_overall_score(self):
        """Test overall score calculation."""
        dimension_results = {
            Dimension.FINANCIAL: DimensionResult(
                dimension=Dimension.FINANCIAL,
                score=80,
                sub_scores={},
                metrics={}
            ),
            Dimension.STRATEGIC: DimensionResult(
                dimension=Dimension.STRATEGIC,
                score=60,
                sub_scores={},
                metrics={}
            )
        }

        overall = self.scorer.calculate_overall_score(dimension_results)

        assert 0 <= overall <= 100

    def test_create_scorecard(self):
        """Test scorecard creation."""
        metrics = {
            'revenue_growth_3y': 0.12,
            'ebitda_margin': 0.22
        }

        scorecard = self.scorer.create_scorecard(
            company_id=1,
            company_ticker="TEST",
            metrics=metrics,
            period="FY2023"
        )

        assert isinstance(scorecard, CompanyScorecard)
        assert scorecard.company_ticker == "TEST"
        assert scorecard.period == "FY2023"

    def test_empty_metrics(self):
        """Test handling of empty metrics."""
        result = self.scorer.calculate_dimension_score(
            {}, Dimension.FINANCIAL
        )

        assert result.score == 50.0  # Default neutral score


class TestFinancialMetricsCalculator:
    """Tests for FinancialMetricsCalculator class."""

    def setup_method(self):
        """Set up test fixtures."""
        self.calculator = FinancialMetricsCalculator()

    def test_calculate_growth_metrics(self):
        """Test growth metrics calculation."""
        revenues = [100, 110, 125, 140]

        metrics = self.calculator.calculate_growth_metrics(revenues, years=3)

        assert 'revenue_growth_yoy' in metrics
        assert 'revenue_growth_3y' in metrics

    def test_calculate_profitability_metrics(self):
        """Test profitability metrics calculation."""
        metrics = self.calculator.calculate_profitability_metrics(
            revenue=1000,
            gross_profit=400,
            operating_income=200,
            ebitda=250,
            net_income=150
        )

        assert metrics['gross_margin'] == 0.4
        assert metrics['operating_margin'] == 0.2
        assert metrics['ebitda_margin'] == 0.25
        assert metrics['net_margin'] == 0.15

    def test_calculate_return_metrics(self):
        """Test return metrics calculation."""
        metrics = self.calculator.calculate_return_metrics(
            net_income=100,
            total_equity=500,
            total_assets=1000,
            invested_capital=600
        )

        assert metrics['roe'] == 0.2
        assert metrics['roa'] == 0.1
        assert abs(metrics['roic'] - 0.167) < 0.01

    def test_calculate_cash_flow_metrics(self):
        """Test cash flow metrics calculation."""
        metrics = self.calculator.calculate_cash_flow_metrics(
            operating_cash_flow=200,
            capex=-50,
            net_income=150,
            revenue=1000
        )

        assert metrics['free_cash_flow'] == 150
        assert metrics['fcf_conversion'] == 1.0
        assert metrics['capex_intensity'] == 0.05

    def test_calculate_leverage_metrics(self):
        """Test leverage metrics calculation."""
        metrics = self.calculator.calculate_leverage_metrics(
            total_debt=300,
            total_equity=600,
            ebitda=100
        )

        assert metrics['debt_to_equity'] == 0.5
        assert metrics['leverage'] == 3.0

    def test_calculate_all_metrics(self):
        """Test comprehensive metrics calculation."""
        financial_data = {
            'revenues': [100, 110, 125, 140],
            'revenue': 140,
            'gross_profit': 60,
            'operating_income': 30,
            'ebitda': 40,
            'net_income': 20,
            'total_equity': 200,
            'total_assets': 400,
            'operating_cash_flow': 50,
            'capex': -10,
            'total_debt': 100
        }

        metrics = self.calculator.calculate_all_metrics(financial_data)

        assert len(metrics) > 10
        assert 'revenue_growth_yoy' in metrics
        assert 'ebitda_margin' in metrics


class TestMetricValue:
    """Tests for MetricValue dataclass."""

    def test_metric_value_creation(self):
        """Test MetricValue creation."""
        metric = MetricValue(
            name="ebitda_margin",
            value=0.25,
            unit="%",
            period="FY2023",
            percentile=75.0,
            normalized_score=75.0
        )

        assert metric.name == "ebitda_margin"
        assert metric.value == 0.25
        assert metric.percentile == 75.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
