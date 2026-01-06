"""
Scoring System Module

This module provides the overall scoring system that combines all analysis
dimensions into a comprehensive company comparison framework.
"""

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime
import numpy as np

from loguru import logger

from .metrics_calculator import DimensionalScorer, Dimension, CompanyScorecard
from .difference_detector import DifferenceDetector, DifferenceReport
from .benchmark_analyzer import BenchmarkAnalyzer, BenchmarkReport


@dataclass
class CompanyProfile:
    """Complete profile for a company in comparison."""

    company_id: str
    ticker: str
    name: str
    sector: str
    metrics: Dict[str, float]
    scorecard: Optional[CompanyScorecard] = None
    benchmark: Optional[BenchmarkReport] = None
    qualitative_data: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ComparisonScore:
    """Scoring result for a company comparison."""

    company_a: CompanyProfile
    company_b: CompanyProfile
    difference_report: DifferenceReport
    similarity_score: float  # 0-100, higher = more similar
    dimension_comparison: Dict[str, Dict[str, Any]]
    winner_by_dimension: Dict[str, str]
    overall_winner: Optional[str]
    key_differentiators: List[str]
    investment_implications: List[str]
    confidence_score: float
    analysis_date: datetime = field(default_factory=datetime.now)


@dataclass
class PeerGroupComparison:
    """Comparison result for a peer group."""

    target_company: CompanyProfile
    peer_companies: List[CompanyProfile]
    rankings: Dict[str, List[Tuple[str, float]]]  # metric -> [(company, value), ...]
    target_position: Dict[str, int]  # metric -> rank
    overall_rank: int
    percentile: float
    strengths: List[str]
    weaknesses: List[str]
    peer_insights: List[str]


class ComparisonEngine:
    """
    Main engine for company comparison and scoring.

    Orchestrates all comparison components to provide comprehensive
    analysis between companies or against peer groups.

    Example:
        >>> engine = ComparisonEngine()
        >>> result = engine.compare_two_companies(
        ...     company_a={'ticker': 'AAPL', 'metrics': {...}},
        ...     company_b={'ticker': 'MSFT', 'metrics': {...}}
        ... )
    """

    def __init__(
        self,
        dimension_weights: Optional[Dict[str, float]] = None
    ):
        """
        Initialize the comparison engine.

        Args:
            dimension_weights: Optional custom weights for dimensions.
        """
        self.scorer = DimensionalScorer(dimension_weights)
        self.difference_detector = DifferenceDetector()
        self.benchmark_analyzer = BenchmarkAnalyzer()

    def compare_two_companies(
        self,
        company_a: Dict[str, Any],
        company_b: Dict[str, Any],
        include_qualitative: bool = True
    ) -> ComparisonScore:
        """
        Compare two companies comprehensively.

        Args:
            company_a: First company data.
            company_b: Second company data.
            include_qualitative: Include qualitative analysis.

        Returns:
            ComparisonScore object.
        """
        # Create company profiles
        profile_a = self._create_profile(company_a)
        profile_b = self._create_profile(company_b)

        # Calculate scorecards
        profile_a.scorecard = self.scorer.create_scorecard(
            company_id=hash(profile_a.ticker),
            company_ticker=profile_a.ticker,
            metrics=profile_a.metrics,
            peer_values=self._create_peer_values(profile_a.metrics, profile_b.metrics)
        )

        profile_b.scorecard = self.scorer.create_scorecard(
            company_id=hash(profile_b.ticker),
            company_ticker=profile_b.ticker,
            metrics=profile_b.metrics,
            peer_values=self._create_peer_values(profile_b.metrics, profile_a.metrics)
        )

        # Detect differences
        difference_report = self.difference_detector.detect_differences(
            metrics_a=profile_a.metrics,
            metrics_b=profile_b.metrics,
            company_a_id=profile_a.ticker,
            company_b_id=profile_b.ticker,
            include_qualitative=include_qualitative
        )

        # Calculate similarity score
        similarity = self._calculate_similarity(
            profile_a.scorecard, profile_b.scorecard
        )

        # Dimension-by-dimension comparison
        dimension_comparison = self._compare_dimensions(
            profile_a.scorecard, profile_b.scorecard
        )

        # Determine winners
        winner_by_dimension = self._determine_dimension_winners(dimension_comparison)
        overall_winner = self._determine_overall_winner(
            profile_a, profile_b, winner_by_dimension
        )

        # Extract key differentiators
        key_differentiators = self._extract_differentiators(difference_report)

        # Generate investment implications
        investment_implications = self._generate_investment_implications(
            profile_a, profile_b, difference_report, dimension_comparison
        )

        # Calculate confidence score
        confidence = self._calculate_confidence(
            profile_a.metrics, profile_b.metrics
        )

        return ComparisonScore(
            company_a=profile_a,
            company_b=profile_b,
            difference_report=difference_report,
            similarity_score=similarity,
            dimension_comparison=dimension_comparison,
            winner_by_dimension=winner_by_dimension,
            overall_winner=overall_winner,
            key_differentiators=key_differentiators,
            investment_implications=investment_implications,
            confidence_score=confidence
        )

    def compare_to_peer_group(
        self,
        target_company: Dict[str, Any],
        peer_companies: List[Dict[str, Any]]
    ) -> PeerGroupComparison:
        """
        Compare a company against its peer group.

        Args:
            target_company: Target company data.
            peer_companies: List of peer company data.

        Returns:
            PeerGroupComparison object.
        """
        # Create profiles
        target_profile = self._create_profile(target_company)
        peer_profiles = [self._create_profile(p) for p in peer_companies]

        # Create peer metrics dictionary
        peer_metrics = {
            p.ticker: p.metrics for p in peer_profiles
        }

        # Benchmark target against peers
        benchmark = self.benchmark_analyzer.benchmark_company(
            company_id=target_profile.ticker,
            company_metrics=target_profile.metrics,
            peer_metrics=peer_metrics
        )
        target_profile.benchmark = benchmark

        # Create rankings for each metric
        all_companies = [target_profile] + peer_profiles
        rankings = self._create_rankings(all_companies)

        # Get target position in each ranking
        target_position = {
            metric: self._get_rank(target_profile.ticker, ranking)
            for metric, ranking in rankings.items()
        }

        # Calculate overall rank
        avg_position = np.mean(list(target_position.values()))
        overall_rank = int(avg_position)
        percentile = 100 - (avg_position / len(all_companies) * 100)

        # Identify strengths and weaknesses
        strengths = [m for m, r in target_position.items() if r <= len(all_companies) * 0.25]
        weaknesses = [m for m, r in target_position.items() if r >= len(all_companies) * 0.75]

        # Generate peer insights
        peer_insights = self._generate_peer_insights(
            target_profile, peer_profiles, rankings, target_position
        )

        return PeerGroupComparison(
            target_company=target_profile,
            peer_companies=peer_profiles,
            rankings=rankings,
            target_position=target_position,
            overall_rank=overall_rank,
            percentile=percentile,
            strengths=strengths,
            weaknesses=weaknesses,
            peer_insights=peer_insights
        )

    def _create_profile(self, company_data: Dict[str, Any]) -> CompanyProfile:
        """Create a CompanyProfile from raw data."""
        return CompanyProfile(
            company_id=company_data.get('id', company_data.get('ticker', '')),
            ticker=company_data.get('ticker', ''),
            name=company_data.get('name', ''),
            sector=company_data.get('sector', ''),
            metrics=company_data.get('metrics', {}),
            qualitative_data=company_data.get('qualitative', {})
        )

    def _create_peer_values(
        self,
        metrics_a: Dict[str, float],
        metrics_b: Dict[str, float]
    ) -> Dict[str, List[float]]:
        """Create peer values dictionary for normalization."""
        peer_values = {}
        all_metrics = set(metrics_a.keys()) | set(metrics_b.keys())

        for metric in all_metrics:
            values = []
            if metric in metrics_a and metrics_a[metric] is not None:
                values.append(metrics_a[metric])
            if metric in metrics_b and metrics_b[metric] is not None:
                values.append(metrics_b[metric])
            if values:
                peer_values[metric] = values

        return peer_values

    def _calculate_similarity(
        self,
        scorecard_a: CompanyScorecard,
        scorecard_b: CompanyScorecard
    ) -> float:
        """Calculate similarity score between two companies."""
        if not scorecard_a or not scorecard_b:
            return 50.0

        score_diffs = []

        for dimension in Dimension:
            if dimension in scorecard_a.dimension_results and dimension in scorecard_b.dimension_results:
                score_a = scorecard_a.dimension_results[dimension].score
                score_b = scorecard_b.dimension_results[dimension].score
                diff = abs(score_a - score_b)
                score_diffs.append(diff)

        if not score_diffs:
            return 50.0

        avg_diff = np.mean(score_diffs)
        similarity = 100 - avg_diff  # Higher similarity = lower difference

        return max(0, min(100, similarity))

    def _compare_dimensions(
        self,
        scorecard_a: CompanyScorecard,
        scorecard_b: CompanyScorecard
    ) -> Dict[str, Dict[str, Any]]:
        """Compare companies dimension by dimension."""
        comparison = {}

        for dimension in Dimension:
            result_a = scorecard_a.dimension_results.get(dimension) if scorecard_a else None
            result_b = scorecard_b.dimension_results.get(dimension) if scorecard_b else None

            if result_a and result_b:
                comparison[dimension.value] = {
                    'score_a': result_a.score,
                    'score_b': result_b.score,
                    'difference': result_a.score - result_b.score,
                    'winner': 'A' if result_a.score > result_b.score else 'B' if result_b.score > result_a.score else 'Tie',
                    'strengths_a': result_a.strengths,
                    'strengths_b': result_b.strengths,
                    'weaknesses_a': result_a.weaknesses,
                    'weaknesses_b': result_b.weaknesses
                }

        return comparison

    def _determine_dimension_winners(
        self,
        dimension_comparison: Dict[str, Dict[str, Any]]
    ) -> Dict[str, str]:
        """Determine winner for each dimension."""
        return {
            dim: data['winner']
            for dim, data in dimension_comparison.items()
        }

    def _determine_overall_winner(
        self,
        profile_a: CompanyProfile,
        profile_b: CompanyProfile,
        winner_by_dimension: Dict[str, str]
    ) -> Optional[str]:
        """Determine overall winner of comparison."""
        a_wins = sum(1 for w in winner_by_dimension.values() if w == 'A')
        b_wins = sum(1 for w in winner_by_dimension.values() if w == 'B')

        if a_wins > b_wins:
            return profile_a.ticker
        elif b_wins > a_wins:
            return profile_b.ticker
        else:
            # Use overall scores to break tie
            if profile_a.scorecard and profile_b.scorecard:
                if profile_a.scorecard.overall_score > profile_b.scorecard.overall_score:
                    return profile_a.ticker
                elif profile_b.scorecard.overall_score > profile_a.scorecard.overall_score:
                    return profile_b.ticker
            return None  # True tie

    def _extract_differentiators(
        self,
        difference_report: DifferenceReport
    ) -> List[str]:
        """Extract key differentiators from difference report."""
        differentiators = []

        for diff in difference_report.material_differences[:5]:
            display_name = diff.metadata.get('display_name', diff.metric_name)
            differentiators.append(
                f"{display_name}: {diff.impact.value} impact ({diff.difference_percentage*100:.0f}% difference)"
            )

        return differentiators

    def _generate_investment_implications(
        self,
        profile_a: CompanyProfile,
        profile_b: CompanyProfile,
        difference_report: DifferenceReport,
        dimension_comparison: Dict[str, Dict[str, Any]]
    ) -> List[str]:
        """Generate investment implications from comparison."""
        implications = []

        # Financial dimension implications
        if 'financial' in dimension_comparison:
            fin_comp = dimension_comparison['financial']
            if abs(fin_comp['difference']) > 10:
                winner = profile_a.ticker if fin_comp['winner'] == 'A' else profile_b.ticker
                implications.append(
                    f"{winner} shows stronger financial fundamentals, suggesting potentially better risk-adjusted returns"
                )

        # Strategic dimension implications
        if 'strategic' in dimension_comparison:
            strat_comp = dimension_comparison['strategic']
            if abs(strat_comp['difference']) > 10:
                winner = profile_a.ticker if strat_comp['winner'] == 'A' else profile_b.ticker
                implications.append(
                    f"{winner} has stronger strategic positioning, which may drive sustainable competitive advantage"
                )

        # Risk dimension implications
        if 'risk' in dimension_comparison:
            risk_comp = dimension_comparison['risk']
            if abs(risk_comp['difference']) > 10:
                # Lower is better for risk
                winner = profile_b.ticker if risk_comp['winner'] == 'A' else profile_a.ticker
                implications.append(
                    f"{winner} has lower risk exposure, potentially suitable for risk-averse investors"
                )

        # Add implications from major differences
        for diff in difference_report.material_differences[:3]:
            if diff.implications:
                implications.append(diff.implications[0])

        return implications[:5]  # Top 5 implications

    def _calculate_confidence(
        self,
        metrics_a: Dict[str, float],
        metrics_b: Dict[str, float]
    ) -> float:
        """Calculate confidence score for comparison."""
        # Based on data completeness
        total_expected = 15  # Expected number of metrics
        available_a = len([v for v in metrics_a.values() if v is not None])
        available_b = len([v for v in metrics_b.values() if v is not None])

        completeness = (available_a + available_b) / (2 * total_expected)
        confidence = min(100, completeness * 100)

        return confidence

    def _create_rankings(
        self,
        companies: List[CompanyProfile]
    ) -> Dict[str, List[Tuple[str, float]]]:
        """Create metric rankings across companies."""
        rankings = {}

        # Get all metrics
        all_metrics = set()
        for company in companies:
            all_metrics.update(company.metrics.keys())

        for metric in all_metrics:
            values = []
            for company in companies:
                value = company.metrics.get(metric)
                if value is not None:
                    values.append((company.ticker, value))

            if values:
                # Sort descending (higher is better, can be adjusted per metric)
                values.sort(key=lambda x: x[1], reverse=True)
                rankings[metric] = values

        return rankings

    def _get_rank(
        self,
        ticker: str,
        ranking: List[Tuple[str, float]]
    ) -> int:
        """Get rank of a company in a ranking."""
        for i, (t, _) in enumerate(ranking):
            if t == ticker:
                return i + 1
        return len(ranking) + 1

    def _generate_peer_insights(
        self,
        target: CompanyProfile,
        peers: List[CompanyProfile],
        rankings: Dict[str, List[Tuple[str, float]]],
        target_position: Dict[str, int]
    ) -> List[str]:
        """Generate insights from peer comparison."""
        insights = []
        total_companies = len(peers) + 1

        # Best performing metrics
        best_metrics = [m for m, r in target_position.items() if r == 1]
        if best_metrics:
            insights.append(
                f"{target.ticker} leads peers in: {', '.join(best_metrics[:3])}"
            )

        # Worst performing metrics
        worst_metrics = [m for m, r in target_position.items() if r == total_companies]
        if worst_metrics:
            insights.append(
                f"{target.ticker} lags peers in: {', '.join(worst_metrics[:3])}"
            )

        # Biggest gaps
        for metric, ranking in rankings.items():
            if len(ranking) >= 2:
                leader_value = ranking[0][1]
                target_value = next((v for t, v in ranking if t == target.ticker), None)
                if target_value and leader_value:
                    gap = (leader_value - target_value) / leader_value * 100 if leader_value != 0 else 0
                    if gap > 30:
                        insights.append(
                            f"Significant gap in {metric}: {target.ticker} trails leader {ranking[0][0]} by {gap:.0f}%"
                        )

        return insights[:5]


def compare_companies(
    company_a: Dict[str, Any],
    company_b: Dict[str, Any]
) -> ComparisonScore:
    """
    Convenience function to compare two companies.

    Args:
        company_a: First company data.
        company_b: Second company data.

    Returns:
        ComparisonScore object.
    """
    engine = ComparisonEngine()
    return engine.compare_two_companies(company_a, company_b)
