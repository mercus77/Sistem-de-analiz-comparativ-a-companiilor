"""
Report Generator Module

This module provides functionality for generating comprehensive comparative
reports in various formats (HTML, Markdown, PDF).
"""

from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import json

from loguru import logger

from ..comparison_engine.scoring_system import ComparisonScore, PeerGroupComparison
from ..comparison_engine.difference_detector import DifferenceReport, DifferenceImpact
from ..comparison_engine.metrics_calculator import Dimension, CompanyScorecard
from ..utils.config import config, TEMPLATES_DIR
from ..utils.helpers import format_currency, format_percentage


@dataclass
class ReportSection:
    """Represents a section of a report."""

    title: str
    content: str
    section_type: str  # 'text', 'table', 'chart', 'summary'
    order: int
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GeneratedReport:
    """Complete generated report."""

    title: str
    subtitle: Optional[str]
    sections: List[ReportSection]
    generated_at: datetime
    format: str
    metadata: Dict[str, Any]

    def to_html(self) -> str:
        """Convert report to HTML."""
        return self.metadata.get('html_content', '')

    def to_markdown(self) -> str:
        """Convert report to Markdown."""
        return self.metadata.get('markdown_content', '')

    def save(self, filepath: str) -> None:
        """Save report to file."""
        path = Path(filepath)
        if path.suffix == '.html':
            content = self.to_html()
        elif path.suffix in ['.md', '.markdown']:
            content = self.to_markdown()
        else:
            content = self.to_markdown()  # Default to markdown

        path.write_text(content)
        logger.info(f"Report saved to {filepath}")


class ComparativeReport:
    """
    Generator for comparative analysis reports.

    Creates detailed reports comparing two or more companies across
    multiple dimensions with visualizations and insights.

    Example:
        >>> report = ComparativeReport(company_a_id="AAPL", company_b_id="MSFT")
        >>> report.set_comparison_data(comparison_score)
        >>> html = report.generate_executive_summary()
        >>> report.export_report(format='html')
    """

    def __init__(
        self,
        company_a_id: str,
        company_b_id: str,
        company_a_name: Optional[str] = None,
        company_b_name: Optional[str] = None
    ):
        """
        Initialize the report generator.

        Args:
            company_a_id: Identifier for company A.
            company_b_id: Identifier for company B.
            company_a_name: Full name for company A.
            company_b_name: Full name for company B.
        """
        self.company_a_id = company_a_id
        self.company_b_id = company_b_id
        self.company_a_name = company_a_name or company_a_id
        self.company_b_name = company_b_name or company_b_id
        self.comparison_data: Optional[ComparisonScore] = None
        self.sections: List[ReportSection] = []

    def set_comparison_data(self, comparison: ComparisonScore) -> None:
        """Set the comparison data for the report."""
        self.comparison_data = comparison

    def generate_executive_summary(self) -> str:
        """
        Generate executive summary with top 3-5 key differences.

        Returns:
            HTML/Markdown content for executive summary.
        """
        if not self.comparison_data:
            return "No comparison data available."

        comp = self.comparison_data

        # Build summary content
        summary_parts = []

        # Header
        summary_parts.append(f"# Executive Summary: {self.company_a_name} vs {self.company_b_name}")
        summary_parts.append(f"\n*Generated on {datetime.now().strftime('%Y-%m-%d %H:%M')}*\n")

        # Overall comparison
        summary_parts.append("## Overview\n")

        if comp.overall_winner:
            summary_parts.append(
                f"**{comp.overall_winner}** emerges as the stronger overall performer "
                f"in this comparison, winning in more dimensions.\n"
            )
        else:
            summary_parts.append(
                "Both companies show comparable overall performance with distinct "
                "strengths and weaknesses.\n"
            )

        # Similarity score
        summary_parts.append(
            f"\n**Similarity Score:** {comp.similarity_score:.0f}/100 "
            f"({'very similar' if comp.similarity_score > 80 else 'moderately similar' if comp.similarity_score > 50 else 'quite different'})\n"
        )

        # Key differentiators
        summary_parts.append("\n## Key Differentiators\n")
        for i, diff in enumerate(comp.key_differentiators[:5], 1):
            summary_parts.append(f"{i}. {diff}")
        summary_parts.append("")

        # Dimension summary
        summary_parts.append("\n## Performance by Dimension\n")
        summary_parts.append("| Dimension | Winner | Score Difference |")
        summary_parts.append("|-----------|--------|------------------|")

        for dim, winner in comp.winner_by_dimension.items():
            dim_data = comp.dimension_comparison.get(dim, {})
            diff = dim_data.get('difference', 0)
            winner_name = self.company_a_name if winner == 'A' else self.company_b_name if winner == 'B' else 'Tie'
            summary_parts.append(f"| {dim.title()} | {winner_name} | {diff:+.1f} pts |")

        summary_parts.append("")

        # Investment implications
        summary_parts.append("\n## Investment Implications\n")
        for impl in comp.investment_implications:
            summary_parts.append(f"- {impl}")

        summary_parts.append(f"\n\n*Confidence Score: {comp.confidence_score:.0f}%*")

        content = "\n".join(summary_parts)

        # Add to sections
        self.sections.append(ReportSection(
            title="Executive Summary",
            content=content,
            section_type="summary",
            order=1
        ))

        return content

    def generate_dimensional_deepdive(self, dimension: str) -> str:
        """
        Generate detailed analysis for a specific dimension.

        Args:
            dimension: Dimension to analyze (financial, strategic, etc.)

        Returns:
            Detailed analysis content.
        """
        if not self.comparison_data:
            return "No comparison data available."

        comp = self.comparison_data
        dim_data = comp.dimension_comparison.get(dimension, {})

        if not dim_data:
            return f"No data available for {dimension} dimension."

        content_parts = []

        content_parts.append(f"## {dimension.title()} Dimension Analysis\n")

        # Scores comparison
        score_a = dim_data.get('score_a', 0)
        score_b = dim_data.get('score_b', 0)
        winner = dim_data.get('winner', 'Tie')

        content_parts.append(f"### Score Comparison\n")
        content_parts.append(f"- **{self.company_a_name}:** {score_a:.1f}/100")
        content_parts.append(f"- **{self.company_b_name}:** {score_b:.1f}/100")
        winner_name = self.company_a_name if winner == 'A' else self.company_b_name if winner == 'B' else 'Tie'
        content_parts.append(f"- **Winner:** {winner_name}\n")

        # Strengths comparison
        content_parts.append(f"### Strengths\n")
        content_parts.append(f"**{self.company_a_name}:**")
        for s in dim_data.get('strengths_a', []):
            content_parts.append(f"- {s}")
        content_parts.append(f"\n**{self.company_b_name}:**")
        for s in dim_data.get('strengths_b', []):
            content_parts.append(f"- {s}")

        # Weaknesses comparison
        content_parts.append(f"\n### Weaknesses\n")
        content_parts.append(f"**{self.company_a_name}:**")
        for w in dim_data.get('weaknesses_a', []):
            content_parts.append(f"- {w}")
        content_parts.append(f"\n**{self.company_b_name}:**")
        for w in dim_data.get('weaknesses_b', []):
            content_parts.append(f"- {w}")

        # Key metrics from difference report
        content_parts.append(f"\n### Key Metric Differences\n")
        diff_report = comp.difference_report
        dim_diffs = diff_report.by_dimension.get(dimension, [])

        if dim_diffs:
            content_parts.append("| Metric | Company A | Company B | Difference | Impact |")
            content_parts.append("|--------|-----------|-----------|------------|--------|")

            for diff in dim_diffs[:10]:
                display_name = diff.metadata.get('display_name', diff.metric_name)
                val_a = diff.company_a_value
                val_b = diff.company_b_value

                # Format values
                if diff.metadata.get('format') == 'percentage':
                    val_a_str = format_percentage(val_a)
                    val_b_str = format_percentage(val_b)
                else:
                    val_a_str = f"{val_a:.2f}"
                    val_b_str = f"{val_b:.2f}"

                diff_pct = f"{diff.difference_percentage*100:.0f}%" if diff.difference_percentage else "N/A"
                content_parts.append(
                    f"| {display_name} | {val_a_str} | {val_b_str} | {diff_pct} | {diff.impact.value} |"
                )

        content_parts.append("")

        content = "\n".join(content_parts)

        # Add to sections
        self.sections.append(ReportSection(
            title=f"{dimension.title()} Analysis",
            content=content,
            section_type="deepdive",
            order=len(self.sections) + 1
        ))

        return content

    def generate_risk_matrix(self) -> str:
        """
        Generate comparative risk matrix.

        Returns:
            Risk matrix content.
        """
        if not self.comparison_data:
            return "No comparison data available."

        comp = self.comparison_data
        risk_data = comp.dimension_comparison.get('risk', {})

        content_parts = []

        content_parts.append("## Risk Comparison Matrix\n")

        if not risk_data:
            content_parts.append("Risk dimension data not available.")
            return "\n".join(content_parts)

        # Overall risk scores
        content_parts.append("### Overall Risk Profile\n")
        score_a = risk_data.get('score_a', 50)
        score_b = risk_data.get('score_b', 50)

        # Lower is better for risk
        content_parts.append(f"- **{self.company_a_name}:** {score_a:.1f}/100 "
                            f"({'Lower Risk' if score_a < score_b else 'Higher Risk'})")
        content_parts.append(f"- **{self.company_b_name}:** {score_b:.1f}/100 "
                            f"({'Lower Risk' if score_b < score_a else 'Higher Risk'})")

        # Risk categories from difference report
        diff_report = comp.difference_report
        risk_diffs = diff_report.by_dimension.get('risk', [])

        if risk_diffs:
            content_parts.append("\n### Risk Category Comparison\n")
            content_parts.append("| Risk Type | Company A | Company B | Differential Impact |")
            content_parts.append("|-----------|-----------|-----------|---------------------|")

            for diff in risk_diffs:
                display_name = diff.metadata.get('display_name', diff.metric_name)
                val_a = f"{diff.company_a_value:.1f}" if isinstance(diff.company_a_value, float) else str(diff.company_a_value)
                val_b = f"{diff.company_b_value:.1f}" if isinstance(diff.company_b_value, float) else str(diff.company_b_value)

                if diff.direction == 'A_higher':
                    impact = f"{self.company_a_name} higher risk"
                elif diff.direction == 'B_higher':
                    impact = f"{self.company_b_name} higher risk"
                else:
                    impact = "Similar"

                content_parts.append(f"| {display_name} | {val_a} | {val_b} | {impact} |")

        content_parts.append("")

        content = "\n".join(content_parts)

        self.sections.append(ReportSection(
            title="Risk Matrix",
            content=content,
            section_type="table",
            order=len(self.sections) + 1
        ))

        return content

    def generate_full_report(
        self,
        include_executive_summary: bool = True,
        include_all_dimensions: bool = True,
        include_risk_matrix: bool = True,
        dimensions: Optional[List[str]] = None
    ) -> GeneratedReport:
        """
        Generate complete comparative report.

        Args:
            include_executive_summary: Include executive summary.
            include_all_dimensions: Include all dimension analyses.
            include_risk_matrix: Include risk comparison matrix.
            dimensions: Specific dimensions to include.

        Returns:
            GeneratedReport object.
        """
        self.sections = []  # Reset sections

        if include_executive_summary:
            self.generate_executive_summary()

        if include_all_dimensions:
            all_dims = dimensions or ['financial', 'strategic', 'investment', 'expansion', 'risk']
            for dim in all_dims:
                self.generate_dimensional_deepdive(dim)

        if include_risk_matrix:
            self.generate_risk_matrix()

        # Combine all sections
        markdown_content = self._combine_sections_markdown()
        html_content = self._convert_to_html(markdown_content)

        return GeneratedReport(
            title=f"Comparative Analysis: {self.company_a_name} vs {self.company_b_name}",
            subtitle=f"Generated {datetime.now().strftime('%Y-%m-%d')}",
            sections=self.sections,
            generated_at=datetime.now(),
            format="html",
            metadata={
                'markdown_content': markdown_content,
                'html_content': html_content,
                'company_a': self.company_a_id,
                'company_b': self.company_b_id
            }
        )

    def export_report(
        self,
        format: str = 'html',
        filepath: Optional[str] = None
    ) -> str:
        """
        Export report to file.

        Args:
            format: Output format ('html', 'markdown', 'pdf').
            filepath: Optional output filepath.

        Returns:
            Path to exported file.
        """
        report = self.generate_full_report()

        if filepath is None:
            filename = f"{self.company_a_id}_vs_{self.company_b_id}_{datetime.now().strftime('%Y%m%d')}"
            filepath = str(config.database.sqlite_fallback).replace('.db', f'_{filename}.{format}')

        report.save(filepath)
        return filepath

    def _combine_sections_markdown(self) -> str:
        """Combine all sections into Markdown document."""
        sorted_sections = sorted(self.sections, key=lambda s: s.order)
        return "\n\n---\n\n".join(s.content for s in sorted_sections)

    def _convert_to_html(self, markdown_content: str) -> str:
        """Convert Markdown to HTML with styling."""
        # Simple Markdown to HTML conversion
        html_content = markdown_content

        # Headers
        import re
        html_content = re.sub(r'^### (.+)$', r'<h3>\1</h3>', html_content, flags=re.MULTILINE)
        html_content = re.sub(r'^## (.+)$', r'<h2>\1</h2>', html_content, flags=re.MULTILINE)
        html_content = re.sub(r'^# (.+)$', r'<h1>\1</h1>', html_content, flags=re.MULTILINE)

        # Bold
        html_content = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', html_content)

        # Italic
        html_content = re.sub(r'\*(.+?)\*', r'<em>\1</em>', html_content)

        # Lists
        lines = html_content.split('\n')
        in_list = False
        new_lines = []

        for line in lines:
            if line.startswith('- '):
                if not in_list:
                    new_lines.append('<ul>')
                    in_list = True
                new_lines.append(f'<li>{line[2:]}</li>')
            else:
                if in_list:
                    new_lines.append('</ul>')
                    in_list = False
                new_lines.append(line)

        if in_list:
            new_lines.append('</ul>')

        html_content = '\n'.join(new_lines)

        # Tables
        html_content = self._convert_tables_to_html(html_content)

        # Wrap in HTML template
        html_template = f"""<!DOCTYPE html>
<html>
<head>
    <title>{self.company_a_name} vs {self.company_b_name} - Comparative Analysis</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
               max-width: 1200px; margin: 0 auto; padding: 20px; line-height: 1.6; }}
        h1 {{ color: #2c3e50; border-bottom: 2px solid #3498db; padding-bottom: 10px; }}
        h2 {{ color: #34495e; margin-top: 30px; }}
        h3 {{ color: #7f8c8d; }}
        table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
        th, td {{ border: 1px solid #ddd; padding: 12px; text-align: left; }}
        th {{ background-color: #3498db; color: white; }}
        tr:nth-child(even) {{ background-color: #f2f2f2; }}
        tr:hover {{ background-color: #e8f4f8; }}
        ul {{ padding-left: 20px; }}
        li {{ margin: 5px 0; }}
        hr {{ border: none; border-top: 1px solid #eee; margin: 30px 0; }}
        .highlight {{ background-color: #ffffcc; padding: 2px 5px; }}
        em {{ color: #666; }}
    </style>
</head>
<body>
{html_content}
</body>
</html>"""

        return html_template

    def _convert_tables_to_html(self, content: str) -> str:
        """Convert Markdown tables to HTML tables."""
        lines = content.split('\n')
        new_lines = []
        in_table = False
        table_lines = []

        for line in lines:
            if '|' in line and not line.strip().startswith('<'):
                if not in_table:
                    in_table = True
                    table_lines = []
                table_lines.append(line)
            else:
                if in_table:
                    new_lines.append(self._parse_markdown_table(table_lines))
                    in_table = False
                    table_lines = []
                new_lines.append(line)

        if in_table:
            new_lines.append(self._parse_markdown_table(table_lines))

        return '\n'.join(new_lines)

    def _parse_markdown_table(self, lines: List[str]) -> str:
        """Parse Markdown table lines to HTML table."""
        if len(lines) < 2:
            return '\n'.join(lines)

        html_parts = ['<table>']

        # Header
        header_cells = [c.strip() for c in lines[0].split('|') if c.strip()]
        html_parts.append('<thead><tr>')
        for cell in header_cells:
            html_parts.append(f'<th>{cell}</th>')
        html_parts.append('</tr></thead>')

        # Body (skip separator line)
        html_parts.append('<tbody>')
        for line in lines[2:]:
            cells = [c.strip() for c in line.split('|') if c.strip()]
            html_parts.append('<tr>')
            for cell in cells:
                html_parts.append(f'<td>{cell}</td>')
            html_parts.append('</tr>')
        html_parts.append('</tbody></table>')

        return '\n'.join(html_parts)


class PeerGroupReport:
    """
    Generator for peer group analysis reports.
    """

    def __init__(self, target_company: str, target_name: Optional[str] = None):
        """
        Initialize the peer group report generator.

        Args:
            target_company: Target company identifier.
            target_name: Target company name.
        """
        self.target_company = target_company
        self.target_name = target_name or target_company
        self.comparison_data: Optional[PeerGroupComparison] = None

    def set_comparison_data(self, comparison: PeerGroupComparison) -> None:
        """Set the peer group comparison data."""
        self.comparison_data = comparison

    def generate_report(self) -> GeneratedReport:
        """Generate peer group comparison report."""
        if not self.comparison_data:
            return GeneratedReport(
                title="Peer Group Analysis",
                subtitle=None,
                sections=[],
                generated_at=datetime.now(),
                format="markdown",
                metadata={'error': 'No comparison data'}
            )

        content_parts = []
        comp = self.comparison_data

        # Title
        content_parts.append(f"# Peer Group Analysis: {self.target_name}")
        content_parts.append(f"\n*Generated on {datetime.now().strftime('%Y-%m-%d %H:%M')}*\n")

        # Overview
        content_parts.append("## Overview\n")
        content_parts.append(f"- **Overall Rank:** {comp.overall_rank} of {len(comp.peer_companies) + 1}")
        content_parts.append(f"- **Percentile:** {comp.percentile:.0f}th")
        content_parts.append(f"- **Peer Group Size:** {len(comp.peer_companies)} companies\n")

        # Strengths
        content_parts.append("## Competitive Strengths\n")
        for s in comp.strengths:
            content_parts.append(f"- {s.replace('_', ' ').title()}")

        # Weaknesses
        content_parts.append("\n## Areas for Improvement\n")
        for w in comp.weaknesses:
            content_parts.append(f"- {w.replace('_', ' ').title()}")

        # Rankings table
        content_parts.append("\n## Metric Rankings\n")
        content_parts.append("| Metric | Rank | Position |")
        content_parts.append("|--------|------|----------|")

        for metric, rank in comp.target_position.items():
            total = len(comp.peer_companies) + 1
            position = "Top Quartile" if rank <= total * 0.25 else \
                      "2nd Quartile" if rank <= total * 0.5 else \
                      "3rd Quartile" if rank <= total * 0.75 else "Bottom Quartile"
            content_parts.append(f"| {metric.replace('_', ' ').title()} | {rank}/{total} | {position} |")

        # Insights
        content_parts.append("\n## Key Insights\n")
        for insight in comp.peer_insights:
            content_parts.append(f"- {insight}")

        markdown_content = "\n".join(content_parts)

        return GeneratedReport(
            title=f"Peer Group Analysis: {self.target_name}",
            subtitle=f"vs {len(comp.peer_companies)} peers",
            sections=[ReportSection(
                title="Full Report",
                content=markdown_content,
                section_type="full",
                order=1
            )],
            generated_at=datetime.now(),
            format="markdown",
            metadata={'markdown_content': markdown_content}
        )
