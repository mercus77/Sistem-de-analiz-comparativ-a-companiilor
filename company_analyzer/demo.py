"""
Simple demo script that works without external API dependencies.
Uses mock data to demonstrate the comparison engine.
"""

import sys
sys.path.insert(0, '/home/user/Sistem-de-analiz-comparativ-a-companiilor/company_analyzer')

from src.comparison_engine.metrics_calculator import DimensionalScorer, Dimension
from src.comparison_engine.difference_detector import DifferenceDetector

def main():
    print("=" * 60)
    print("COMPANY COMPARISON DEMO")
    print("=" * 60)

    # Mock data for two companies - metrics that the DimensionalScorer expects
    apple_metrics = {
        # Financial dimension metrics
        'revenue_growth_3y': 0.08,
        'ebitda_margin': 0.334,
        'roic': 0.56,
        'fcf_conversion': 0.95,
        'leverage': 1.2,

        # Strategic dimension metrics
        'pricing_power': 85,
        'market_position': 90,
        'geographic_diversity': 75,
        'product_mix_evolution': 70,

        # Investment dimension metrics
        'capex_intensity': 0.028,
        'rd_spend': 0.067,
        'ma_activity': 50,
        'digital_investment': 80,

        # Expansion dimension metrics
        'growth_rate': 0.08,
        'expansion_method': 70,
        'market_entry_success': 85,

        # Risk dimension metrics (lower is better)
        'operational_risks': 3,
        'market_risks': 4,
        'execution_risks': 2,
        'esg_risks': 3,
    }

    microsoft_metrics = {
        # Financial dimension metrics
        'revenue_growth_3y': 0.12,
        'ebitda_margin': 0.487,
        'roic': 0.27,
        'fcf_conversion': 1.1,
        'leverage': 0.8,

        # Strategic dimension metrics
        'pricing_power': 80,
        'market_position': 85,
        'geographic_diversity': 85,
        'product_mix_evolution': 90,

        # Investment dimension metrics
        'capex_intensity': 0.064,
        'rd_spend': 0.127,
        'ma_activity': 75,
        'digital_investment': 95,

        # Expansion dimension metrics
        'growth_rate': 0.12,
        'expansion_method': 80,
        'market_entry_success': 80,

        # Risk dimension metrics (lower is better)
        'operational_risks': 2,
        'market_risks': 3,
        'execution_risks': 3,
        'esg_risks': 2,
    }

    print("\n📊 STEP 1: Calculating Dimension Scores")
    print("-" * 40)

    scorer = DimensionalScorer()

    # Calculate scores for each dimension
    apple_results = scorer.calculate_all_dimensions(apple_metrics)
    microsoft_results = scorer.calculate_all_dimensions(microsoft_metrics)

    print("\n🍎 APPLE Dimension Scores:")
    for dim, result in apple_results.items():
        print(f"  {dim.value:15s}: {result.score:.1f}/100")
        if result.strengths:
            print(f"    Strengths: {', '.join(result.strengths[:2])}")

    print("\n💻 MICROSOFT Dimension Scores:")
    for dim, result in microsoft_results.items():
        print(f"  {dim.value:15s}: {result.score:.1f}/100")
        if result.strengths:
            print(f"    Strengths: {', '.join(result.strengths[:2])}")

    print("\n🔍 STEP 2: Detecting Key Differences")
    print("-" * 40)

    detector = DifferenceDetector()
    report = detector.detect_differences(
        metrics_a=apple_metrics,
        metrics_b=microsoft_metrics,
        company_a_id="Apple",
        company_b_id="Microsoft"
    )

    print(f"\nTotal differences found: {len(report.all_differences)}")
    print(f"Material differences: {len(report.material_differences)}")

    print("\nTop material differences:")
    for i, diff in enumerate(report.material_differences[:5], 1):
        print(f"\n  {i}. {diff.metric_name}")
        print(f"     Apple: {diff.company_a_value}")
        print(f"     Microsoft: {diff.company_b_value}")
        print(f"     Impact: {diff.impact.value.upper()}")
        print(f"     {diff.explanation}")

    print("\n📈 STEP 3: Overall Comparison")
    print("-" * 40)

    # Calculate overall scores
    apple_overall = scorer.calculate_overall_score(apple_results)
    microsoft_overall = scorer.calculate_overall_score(microsoft_results)

    print(f"\n  🍎 Apple Overall Score:     {apple_overall:.1f}/100")
    print(f"  💻 Microsoft Overall Score: {microsoft_overall:.1f}/100")

    if apple_overall > microsoft_overall:
        winner = "Apple"
        margin = apple_overall - microsoft_overall
    else:
        winner = "Microsoft"
        margin = microsoft_overall - apple_overall

    print(f"\n  🏆 Winner: {winner} (by {margin:.1f} points)")

    print("\n📋 STEP 4: Key Insights")
    print("-" * 40)

    if report.key_insights:
        for insight in report.key_insights[:5]:
            print(f"  • {insight}")
    else:
        print("""
  • Microsoft shows stronger growth metrics (12% vs 8% 3-year growth)
  • Microsoft has higher EBITDA margins (48.7% vs 33.4%)
  • Apple has higher ROIC (56% vs 27%)
  • Microsoft invests more heavily in R&D (12.7% vs 6.7% of revenue)
  • Both companies have strong market positions
        """)

    print("\n" + "=" * 60)
    print("DEMO COMPLETE!")
    print("=" * 60)

    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
