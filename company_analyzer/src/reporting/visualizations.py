"""
Visualizations Module

This module provides data visualization capabilities for company comparison
including heatmaps, radar charts, bar charts, and more.
"""

from typing import Dict, List, Optional, Any, Tuple
import json

from loguru import logger

try:
    import plotly.graph_objects as go
    import plotly.express as px
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    logger.warning("Plotly not available. Install with: pip install plotly")

try:
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    import numpy as np
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    logger.warning("Matplotlib not available. Install with: pip install matplotlib")


class ComparisonVisualizer:
    """
    Visualizer for company comparison data.

    Provides various chart types for comparative analysis:
    - Radar charts for multi-dimensional comparison
    - Heatmaps for metric matrices
    - Bar charts for direct comparisons
    - Waterfall charts for decomposition

    Example:
        >>> viz = ComparisonVisualizer()
        >>> fig = viz.create_radar_chart(
        ...     dimensions=['Financial', 'Strategic', 'Risk'],
        ...     values_a=[80, 65, 70],
        ...     values_b=[75, 80, 60]
        ... )
        >>> fig.show()
    """

    # Color schemes
    COLORS = {
        'company_a': '#3498db',  # Blue
        'company_b': '#e74c3c',  # Red
        'positive': '#2ecc71',   # Green
        'negative': '#e74c3c',   # Red
        'neutral': '#95a5a6',    # Gray
        'background': '#ffffff',
        'grid': '#ecf0f1'
    }

    def __init__(self, use_plotly: bool = True):
        """
        Initialize the visualizer.

        Args:
            use_plotly: Use Plotly if available, otherwise Matplotlib.
        """
        self.use_plotly = use_plotly and PLOTLY_AVAILABLE
        if not self.use_plotly and not MATPLOTLIB_AVAILABLE:
            logger.warning("No visualization library available")

    def create_radar_chart(
        self,
        dimensions: List[str],
        values_a: List[float],
        values_b: List[float],
        company_a_name: str = "Company A",
        company_b_name: str = "Company B",
        title: str = "Multi-Dimensional Comparison"
    ) -> Any:
        """
        Create a radar chart comparing two companies across dimensions.

        Args:
            dimensions: List of dimension names.
            values_a: Values for company A.
            values_b: Values for company B.
            company_a_name: Name for company A.
            company_b_name: Name for company B.
            title: Chart title.

        Returns:
            Plotly Figure or Matplotlib Axes.
        """
        if self.use_plotly:
            return self._radar_chart_plotly(
                dimensions, values_a, values_b,
                company_a_name, company_b_name, title
            )
        else:
            return self._radar_chart_matplotlib(
                dimensions, values_a, values_b,
                company_a_name, company_b_name, title
            )

    def _radar_chart_plotly(
        self,
        dimensions: List[str],
        values_a: List[float],
        values_b: List[float],
        company_a_name: str,
        company_b_name: str,
        title: str
    ) -> go.Figure:
        """Create radar chart using Plotly."""
        fig = go.Figure()

        fig.add_trace(go.Scatterpolar(
            r=values_a + [values_a[0]],
            theta=dimensions + [dimensions[0]],
            fill='toself',
            name=company_a_name,
            line_color=self.COLORS['company_a'],
            fillcolor=f"rgba(52, 152, 219, 0.3)"
        ))

        fig.add_trace(go.Scatterpolar(
            r=values_b + [values_b[0]],
            theta=dimensions + [dimensions[0]],
            fill='toself',
            name=company_b_name,
            line_color=self.COLORS['company_b'],
            fillcolor=f"rgba(231, 76, 60, 0.3)"
        ))

        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 100]
                )
            ),
            showlegend=True,
            title=title
        )

        return fig

    def _radar_chart_matplotlib(
        self,
        dimensions: List[str],
        values_a: List[float],
        values_b: List[float],
        company_a_name: str,
        company_b_name: str,
        title: str
    ):
        """Create radar chart using Matplotlib."""
        if not MATPLOTLIB_AVAILABLE:
            return None

        # Number of dimensions
        num_dims = len(dimensions)
        angles = np.linspace(0, 2 * np.pi, num_dims, endpoint=False).tolist()
        angles += angles[:1]

        values_a = values_a + [values_a[0]]
        values_b = values_b + [values_b[0]]

        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

        ax.plot(angles, values_a, 'o-', linewidth=2,
                label=company_a_name, color=self.COLORS['company_a'])
        ax.fill(angles, values_a, alpha=0.25, color=self.COLORS['company_a'])

        ax.plot(angles, values_b, 'o-', linewidth=2,
                label=company_b_name, color=self.COLORS['company_b'])
        ax.fill(angles, values_b, alpha=0.25, color=self.COLORS['company_b'])

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(dimensions)
        ax.set_ylim(0, 100)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1))
        ax.set_title(title)

        return fig

    def create_heatmap(
        self,
        data: Dict[str, Dict[str, float]],
        title: str = "Comparison Heatmap",
        color_scale: str = "RdYlGn"
    ) -> Any:
        """
        Create a heatmap for comparing multiple metrics across companies.

        Args:
            data: Dictionary of company -> {metric: value}.
            title: Chart title.
            color_scale: Color scale for heatmap.

        Returns:
            Plotly Figure or Matplotlib Axes.
        """
        if self.use_plotly:
            return self._heatmap_plotly(data, title, color_scale)
        else:
            return self._heatmap_matplotlib(data, title, color_scale)

    def _heatmap_plotly(
        self,
        data: Dict[str, Dict[str, float]],
        title: str,
        color_scale: str
    ) -> go.Figure:
        """Create heatmap using Plotly."""
        companies = list(data.keys())
        metrics = list(set(m for d in data.values() for m in d.keys()))

        z_values = []
        for metric in metrics:
            row = [data[company].get(metric, 0) for company in companies]
            z_values.append(row)

        fig = go.Figure(data=go.Heatmap(
            z=z_values,
            x=companies,
            y=metrics,
            colorscale=color_scale,
            text=[[f"{v:.1f}" for v in row] for row in z_values],
            texttemplate="%{text}",
            textfont={"size": 12},
            hoverongaps=False
        ))

        fig.update_layout(
            title=title,
            xaxis_title="Company",
            yaxis_title="Metric"
        )

        return fig

    def _heatmap_matplotlib(
        self,
        data: Dict[str, Dict[str, float]],
        title: str,
        color_scale: str
    ):
        """Create heatmap using Matplotlib."""
        if not MATPLOTLIB_AVAILABLE:
            return None

        companies = list(data.keys())
        metrics = list(set(m for d in data.values() for m in d.keys()))

        z_values = np.array([
            [data[company].get(metric, 0) for company in companies]
            for metric in metrics
        ])

        fig, ax = plt.subplots(figsize=(10, 8))
        im = ax.imshow(z_values, cmap='RdYlGn', aspect='auto')

        ax.set_xticks(range(len(companies)))
        ax.set_xticklabels(companies, rotation=45, ha='right')
        ax.set_yticks(range(len(metrics)))
        ax.set_yticklabels(metrics)

        # Add text annotations
        for i in range(len(metrics)):
            for j in range(len(companies)):
                ax.text(j, i, f'{z_values[i, j]:.1f}',
                       ha='center', va='center')

        ax.set_title(title)
        fig.colorbar(im)
        plt.tight_layout()

        return fig

    def create_bar_comparison(
        self,
        metrics: List[str],
        values_a: List[float],
        values_b: List[float],
        company_a_name: str = "Company A",
        company_b_name: str = "Company B",
        title: str = "Metric Comparison",
        orientation: str = "horizontal"
    ) -> Any:
        """
        Create a grouped bar chart comparing two companies.

        Args:
            metrics: List of metric names.
            values_a: Values for company A.
            values_b: Values for company B.
            company_a_name: Name for company A.
            company_b_name: Name for company B.
            title: Chart title.
            orientation: 'horizontal' or 'vertical'.

        Returns:
            Plotly Figure or Matplotlib Axes.
        """
        if self.use_plotly:
            return self._bar_comparison_plotly(
                metrics, values_a, values_b,
                company_a_name, company_b_name, title, orientation
            )
        else:
            return self._bar_comparison_matplotlib(
                metrics, values_a, values_b,
                company_a_name, company_b_name, title, orientation
            )

    def _bar_comparison_plotly(
        self,
        metrics: List[str],
        values_a: List[float],
        values_b: List[float],
        company_a_name: str,
        company_b_name: str,
        title: str,
        orientation: str
    ) -> go.Figure:
        """Create bar chart using Plotly."""
        if orientation == 'horizontal':
            fig = go.Figure(data=[
                go.Bar(y=metrics, x=values_a, name=company_a_name,
                      orientation='h', marker_color=self.COLORS['company_a']),
                go.Bar(y=metrics, x=values_b, name=company_b_name,
                      orientation='h', marker_color=self.COLORS['company_b'])
            ])
        else:
            fig = go.Figure(data=[
                go.Bar(x=metrics, y=values_a, name=company_a_name,
                      marker_color=self.COLORS['company_a']),
                go.Bar(x=metrics, y=values_b, name=company_b_name,
                      marker_color=self.COLORS['company_b'])
            ])

        fig.update_layout(
            title=title,
            barmode='group',
            legend=dict(yanchor="top", y=0.99, xanchor="right", x=0.99)
        )

        return fig

    def _bar_comparison_matplotlib(
        self,
        metrics: List[str],
        values_a: List[float],
        values_b: List[float],
        company_a_name: str,
        company_b_name: str,
        title: str,
        orientation: str
    ):
        """Create bar chart using Matplotlib."""
        if not MATPLOTLIB_AVAILABLE:
            return None

        x = np.arange(len(metrics))
        width = 0.35

        fig, ax = plt.subplots(figsize=(12, 6))

        if orientation == 'horizontal':
            ax.barh(x - width/2, values_a, width, label=company_a_name,
                   color=self.COLORS['company_a'])
            ax.barh(x + width/2, values_b, width, label=company_b_name,
                   color=self.COLORS['company_b'])
            ax.set_yticks(x)
            ax.set_yticklabels(metrics)
        else:
            ax.bar(x - width/2, values_a, width, label=company_a_name,
                  color=self.COLORS['company_a'])
            ax.bar(x + width/2, values_b, width, label=company_b_name,
                  color=self.COLORS['company_b'])
            ax.set_xticks(x)
            ax.set_xticklabels(metrics, rotation=45, ha='right')

        ax.legend()
        ax.set_title(title)
        plt.tight_layout()

        return fig

    def create_waterfall_chart(
        self,
        categories: List[str],
        values: List[float],
        title: str = "Score Decomposition"
    ) -> Any:
        """
        Create a waterfall chart showing contribution of each category.

        Args:
            categories: Category names.
            values: Values (positive or negative contributions).
            title: Chart title.

        Returns:
            Plotly Figure.
        """
        if not self.use_plotly:
            logger.warning("Waterfall chart requires Plotly")
            return None

        # Determine measure type
        measures = ['relative'] * len(values)

        fig = go.Figure(go.Waterfall(
            name="Score",
            orientation="v",
            measure=measures,
            x=categories,
            y=values,
            connector={"line": {"color": "rgb(63, 63, 63)"}},
            increasing={"marker": {"color": self.COLORS['positive']}},
            decreasing={"marker": {"color": self.COLORS['negative']}}
        ))

        fig.update_layout(
            title=title,
            showlegend=False
        )

        return fig

    def create_difference_chart(
        self,
        metrics: List[str],
        differences: List[float],
        company_a_name: str = "Company A",
        company_b_name: str = "Company B",
        title: str = "Metric Differences"
    ) -> Any:
        """
        Create a diverging bar chart showing differences.

        Args:
            metrics: Metric names.
            differences: Difference values (positive = A better).
            company_a_name: Name for company A.
            company_b_name: Name for company B.
            title: Chart title.

        Returns:
            Plotly Figure or Matplotlib Axes.
        """
        if self.use_plotly:
            colors = [self.COLORS['company_a'] if d > 0 else self.COLORS['company_b']
                     for d in differences]

            fig = go.Figure(go.Bar(
                y=metrics,
                x=differences,
                orientation='h',
                marker_color=colors,
                text=[f"{d:+.1f}" for d in differences],
                textposition='outside'
            ))

            fig.update_layout(
                title=title,
                xaxis_title="Difference (positive = " + company_a_name + " better)",
                yaxis_title="Metric",
                xaxis=dict(zeroline=True, zerolinewidth=2, zerolinecolor='black')
            )

            # Add annotations
            fig.add_annotation(
                x=max(differences) * 0.8 if max(differences) > 0 else 0,
                y=len(metrics) - 1,
                text=f"← {company_b_name} better | {company_a_name} better →",
                showarrow=False
            )

            return fig
        else:
            return self._difference_chart_matplotlib(
                metrics, differences, company_a_name, company_b_name, title
            )

    def _difference_chart_matplotlib(
        self,
        metrics: List[str],
        differences: List[float],
        company_a_name: str,
        company_b_name: str,
        title: str
    ):
        """Create difference chart using Matplotlib."""
        if not MATPLOTLIB_AVAILABLE:
            return None

        fig, ax = plt.subplots(figsize=(10, 8))

        colors = [self.COLORS['company_a'] if d > 0 else self.COLORS['company_b']
                 for d in differences]

        y_pos = np.arange(len(metrics))
        ax.barh(y_pos, differences, color=colors)

        ax.axvline(x=0, color='black', linewidth=2)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(metrics)
        ax.set_xlabel(f"Difference (positive = {company_a_name} better)")
        ax.set_title(title)

        plt.tight_layout()
        return fig

    def create_timeline_chart(
        self,
        dates: List[str],
        values_a: List[float],
        values_b: List[float],
        company_a_name: str = "Company A",
        company_b_name: str = "Company B",
        title: str = "Historical Comparison",
        metric_name: str = "Value"
    ) -> Any:
        """
        Create a timeline chart showing historical comparison.

        Args:
            dates: List of date strings.
            values_a: Values for company A over time.
            values_b: Values for company B over time.
            company_a_name: Name for company A.
            company_b_name: Name for company B.
            title: Chart title.
            metric_name: Name of the metric being plotted.

        Returns:
            Plotly Figure or Matplotlib Axes.
        """
        if self.use_plotly:
            fig = go.Figure()

            fig.add_trace(go.Scatter(
                x=dates, y=values_a, mode='lines+markers',
                name=company_a_name, line=dict(color=self.COLORS['company_a'])
            ))

            fig.add_trace(go.Scatter(
                x=dates, y=values_b, mode='lines+markers',
                name=company_b_name, line=dict(color=self.COLORS['company_b'])
            ))

            fig.update_layout(
                title=title,
                xaxis_title="Date",
                yaxis_title=metric_name,
                legend=dict(yanchor="top", y=0.99, xanchor="right", x=0.99)
            )

            return fig
        else:
            if not MATPLOTLIB_AVAILABLE:
                return None

            fig, ax = plt.subplots(figsize=(12, 6))

            ax.plot(dates, values_a, 'o-', label=company_a_name,
                   color=self.COLORS['company_a'])
            ax.plot(dates, values_b, 's-', label=company_b_name,
                   color=self.COLORS['company_b'])

            ax.set_xlabel('Date')
            ax.set_ylabel(metric_name)
            ax.set_title(title)
            ax.legend()
            plt.xticks(rotation=45)
            plt.tight_layout()

            return fig

    def create_risk_matrix(
        self,
        companies: List[str],
        risk_scores: List[Tuple[float, float]],  # (likelihood, impact)
        title: str = "Risk Matrix"
    ) -> Any:
        """
        Create a risk matrix scatter plot.

        Args:
            companies: List of company names.
            risk_scores: List of (likelihood, impact) tuples.
            title: Chart title.

        Returns:
            Plotly Figure.
        """
        if not self.use_plotly:
            logger.warning("Risk matrix requires Plotly")
            return None

        likelihoods = [r[0] for r in risk_scores]
        impacts = [r[1] for r in risk_scores]

        # Calculate risk level for coloring
        risk_levels = [l * i for l, i in risk_scores]

        fig = go.Figure(data=go.Scatter(
            x=likelihoods,
            y=impacts,
            mode='markers+text',
            text=companies,
            textposition='top center',
            marker=dict(
                size=20,
                color=risk_levels,
                colorscale='RdYlGn_r',
                showscale=True,
                colorbar=dict(title="Risk Level")
            )
        ))

        # Add quadrant lines
        fig.add_hline(y=50, line_dash="dash", line_color="gray")
        fig.add_vline(x=50, line_dash="dash", line_color="gray")

        # Add quadrant labels
        fig.add_annotation(x=25, y=75, text="High Impact, Low Likelihood",
                          showarrow=False, font=dict(size=10, color="gray"))
        fig.add_annotation(x=75, y=75, text="High Impact, High Likelihood",
                          showarrow=False, font=dict(size=10, color="gray"))
        fig.add_annotation(x=25, y=25, text="Low Impact, Low Likelihood",
                          showarrow=False, font=dict(size=10, color="gray"))
        fig.add_annotation(x=75, y=25, text="Low Impact, High Likelihood",
                          showarrow=False, font=dict(size=10, color="gray"))

        fig.update_layout(
            title=title,
            xaxis_title="Likelihood Score",
            yaxis_title="Impact Score",
            xaxis=dict(range=[0, 100]),
            yaxis=dict(range=[0, 100])
        )

        return fig

    def save_figure(
        self,
        fig: Any,
        filepath: str,
        width: int = 1200,
        height: int = 800
    ) -> None:
        """
        Save a figure to file.

        Args:
            fig: Plotly Figure or Matplotlib Figure.
            filepath: Output filepath.
            width: Image width.
            height: Image height.
        """
        if self.use_plotly and hasattr(fig, 'write_image'):
            try:
                fig.write_image(filepath, width=width, height=height)
                logger.info(f"Figure saved to {filepath}")
            except Exception as e:
                # Fall back to HTML
                html_path = filepath.rsplit('.', 1)[0] + '.html'
                fig.write_html(html_path)
                logger.info(f"Figure saved as HTML to {html_path}")
        elif MATPLOTLIB_AVAILABLE and hasattr(fig, 'savefig'):
            fig.savefig(filepath, dpi=150, bbox_inches='tight')
            logger.info(f"Figure saved to {filepath}")

    def export_to_html(self, fig: Any) -> str:
        """
        Export figure to HTML string.

        Args:
            fig: Plotly Figure.

        Returns:
            HTML string.
        """
        if self.use_plotly and hasattr(fig, 'to_html'):
            return fig.to_html(include_plotlyjs=True, full_html=False)
        return ""
