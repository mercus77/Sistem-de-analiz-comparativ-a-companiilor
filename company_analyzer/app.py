"""
Company Analyzer - Streamlit Dashboard

Interactive web dashboard for comparative company analysis.

Run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
from typing import Dict, List, Optional, Any

# Import analyzer components
try:
    from src.analyzer import CompanyAnalyzer, ComparisonResult
    from src.comparison_engine.metrics_calculator import Dimension
    from src.reporting.visualizations import ComparisonVisualizer
    IMPORTS_OK = True
except ImportError as e:
    IMPORTS_OK = False
    IMPORT_ERROR = str(e)


# Page configuration
st.set_page_config(
    page_title="Company Analyzer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 20px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .score-big {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
    }
    .winner-badge {
        background-color: #28a745;
        color: white;
        padding: 5px 15px;
        border-radius: 20px;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)


def init_session_state():
    """Initialize session state variables."""
    if 'analyzer' not in st.session_state:
        st.session_state.analyzer = None
    if 'companies' not in st.session_state:
        st.session_state.companies = []
    if 'comparison_result' not in st.session_state:
        st.session_state.comparison_result = None
    if 'data_collected' not in st.session_state:
        st.session_state.data_collected = False


def sidebar_config():
    """Configure sidebar with analysis options."""
    st.sidebar.markdown("## ⚙️ Configuration")

    # Sector selection
    sectors = [
        "Technology", "Healthcare", "Financial Services",
        "Consumer Discretionary", "Industrials", "Energy",
        "Materials", "Utilities", "Real Estate", "Other"
    ]
    sector = st.sidebar.selectbox("Select Sector", sectors)

    # Company input
    st.sidebar.markdown("### 📋 Add Companies")
    ticker_input = st.sidebar.text_input(
        "Enter Ticker Symbol",
        placeholder="e.g., AAPL"
    ).upper()

    if st.sidebar.button("Add Company", type="primary"):
        if ticker_input and ticker_input not in st.session_state.companies:
            st.session_state.companies.append(ticker_input)
            st.sidebar.success(f"Added {ticker_input}")

    # Display added companies
    if st.session_state.companies:
        st.sidebar.markdown("### Companies Added:")
        for comp in st.session_state.companies:
            col1, col2 = st.sidebar.columns([3, 1])
            col1.write(f"• {comp}")
            if col2.button("❌", key=f"remove_{comp}"):
                st.session_state.companies.remove(comp)
                st.rerun()

    # Analysis options
    st.sidebar.markdown("### 📊 Analysis Options")
    years = st.sidebar.slider("Years of Data", 1, 5, 3)
    include_docs = st.sidebar.checkbox("Include Document Analysis", value=False)

    return sector, years, include_docs


def run_analysis(sector: str, years: int, include_docs: bool):
    """Run the company analysis."""
    if len(st.session_state.companies) < 2:
        st.warning("Please add at least 2 companies to compare.")
        return

    with st.spinner("Initializing analyzer..."):
        analyzer = CompanyAnalyzer(sector=sector, use_database=True)
        st.session_state.analyzer = analyzer

    # Add companies
    progress_bar = st.progress(0)
    status_text = st.empty()

    for i, ticker in enumerate(st.session_state.companies):
        status_text.text(f"Adding {ticker}...")
        analyzer.add_company(ticker)
        progress_bar.progress((i + 1) / (len(st.session_state.companies) * 2))

    # Collect financial data
    for i, ticker in enumerate(st.session_state.companies):
        status_text.text(f"Collecting financial data for {ticker}...")
        try:
            analyzer.collect_financial_data(tickers=[ticker], years=years)
        except Exception as e:
            st.warning(f"Could not collect data for {ticker}: {e}")
        progress_bar.progress(0.5 + (i + 1) / (len(st.session_state.companies) * 2))

    progress_bar.progress(1.0)
    status_text.text("Analysis complete!")
    st.session_state.data_collected = True

    st.success("Data collection complete!")


def display_comparison(ticker_a: str, ticker_b: str):
    """Display comparison results."""
    analyzer = st.session_state.analyzer

    if not analyzer:
        st.error("Please run analysis first.")
        return

    try:
        comparison = analyzer.compare_companies(ticker_a, ticker_b)
        st.session_state.comparison_result = comparison

        # Header
        st.markdown(f"<h1 class='main-header'>📊 {ticker_a} vs {ticker_b}</h1>",
                   unsafe_allow_html=True)

        # Winner announcement
        if comparison.winner:
            st.markdown(
                f"<p style='font-size:1.2rem;'>Overall Winner: "
                f"<span class='winner-badge'>{comparison.winner}</span></p>",
                unsafe_allow_html=True
            )

        # Key metrics row
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Similarity Score",
                f"{comparison.similarity:.0f}%",
                delta=None
            )

        with col2:
            st.metric(
                "Key Differences",
                len(comparison.key_differences),
                delta=None
            )

        with col3:
            st.metric(
                "Confidence",
                f"{comparison.comparison_score.confidence_score:.0f}%",
                delta=None
            )

        st.markdown("---")

        # Dimension comparison
        st.markdown("## 📈 Dimension Scores")

        dim_data = comparison.comparison_score.dimension_comparison
        if dim_data:
            # Prepare data for radar chart
            dimensions = list(dim_data.keys())
            scores_a = [dim_data[d].get('score_a', 50) for d in dimensions]
            scores_b = [dim_data[d].get('score_b', 50) for d in dimensions]

            # Create radar chart
            fig = go.Figure()

            fig.add_trace(go.Scatterpolar(
                r=scores_a + [scores_a[0]],
                theta=[d.title() for d in dimensions] + [dimensions[0].title()],
                fill='toself',
                name=ticker_a,
                line_color='#1f77b4'
            ))

            fig.add_trace(go.Scatterpolar(
                r=scores_b + [scores_b[0]],
                theta=[d.title() for d in dimensions] + [dimensions[0].title()],
                fill='toself',
                name=ticker_b,
                line_color='#d62728'
            ))

            fig.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                showlegend=True,
                height=500
            )

            st.plotly_chart(fig, use_container_width=True)

            # Dimension details table
            dim_df = pd.DataFrame([
                {
                    'Dimension': d.title(),
                    f'{ticker_a} Score': f"{dim_data[d].get('score_a', 0):.1f}",
                    f'{ticker_b} Score': f"{dim_data[d].get('score_b', 0):.1f}",
                    'Winner': dim_data[d].get('winner', 'Tie'),
                    'Difference': f"{dim_data[d].get('difference', 0):+.1f}"
                }
                for d in dimensions
            ])
            st.dataframe(dim_df, use_container_width=True)

        st.markdown("---")

        # Key differences
        st.markdown("## 🔍 Key Differentiators")

        for i, diff in enumerate(comparison.key_differences[:5], 1):
            st.markdown(f"**{i}.** {diff}")

        st.markdown("---")

        # Investment implications
        st.markdown("## 💡 Investment Implications")

        for impl in comparison.comparison_score.investment_implications:
            st.info(impl)

    except Exception as e:
        st.error(f"Comparison failed: {e}")


def display_peer_analysis(target_ticker: str):
    """Display peer group analysis."""
    analyzer = st.session_state.analyzer

    if not analyzer or len(st.session_state.companies) < 2:
        st.warning("Add at least 2 companies for peer analysis.")
        return

    try:
        peer_comparison = analyzer.compare_to_peers(target_ticker)

        st.markdown(f"## 🏆 {target_ticker} vs Peer Group")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Overall Rank", f"#{peer_comparison.overall_rank}")
        with col2:
            st.metric("Percentile", f"{peer_comparison.percentile:.0f}th")
        with col3:
            st.metric("Peers Analyzed", len(peer_comparison.peer_companies))

        # Strengths and weaknesses
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### 💪 Strengths")
            for s in peer_comparison.strengths[:5]:
                st.success(s.replace('_', ' ').title())

        with col2:
            st.markdown("### ⚠️ Areas for Improvement")
            for w in peer_comparison.weaknesses[:5]:
                st.warning(w.replace('_', ' ').title())

        # Peer insights
        st.markdown("### 📊 Key Insights")
        for insight in peer_comparison.peer_insights:
            st.info(insight)

    except Exception as e:
        st.error(f"Peer analysis failed: {e}")


def export_report():
    """Export comparison report."""
    if not st.session_state.comparison_result:
        st.warning("No comparison available to export.")
        return

    comparison = st.session_state.comparison_result

    # Generate report
    report = comparison.generate_report(format='html')

    # Download button
    st.download_button(
        label="📥 Download Report (HTML)",
        data=report.to_html(),
        file_name=f"comparison_report_{datetime.now().strftime('%Y%m%d')}.html",
        mime="text/html"
    )

    # Markdown version
    st.download_button(
        label="📥 Download Report (Markdown)",
        data=report.to_markdown(),
        file_name=f"comparison_report_{datetime.now().strftime('%Y%m%d')}.md",
        mime="text/markdown"
    )


def main():
    """Main application entry point."""
    init_session_state()

    # Check imports
    if not IMPORTS_OK:
        st.error(f"Import error: {IMPORT_ERROR}")
        st.info("Please ensure all dependencies are installed: pip install -r requirements.txt")
        return

    # Sidebar configuration
    sector, years, include_docs = sidebar_config()

    # Main content area
    st.markdown("<h1 class='main-header'>📊 Company Comparative Analyzer</h1>",
               unsafe_allow_html=True)
    st.markdown("<p class='sub-header'>Compare companies across financial, strategic, "
               "investment, expansion, and risk dimensions.</p>",
               unsafe_allow_html=True)

    # Tabs for different views
    tab1, tab2, tab3, tab4 = st.tabs([
        "🔄 Run Analysis", "📊 Compare Two", "👥 Peer Analysis", "📄 Export"
    ])

    with tab1:
        st.markdown("### Start Analysis")
        st.write(f"**Sector:** {sector}")
        st.write(f"**Companies:** {', '.join(st.session_state.companies) or 'None added'}")
        st.write(f"**Years of Data:** {years}")

        if st.button("🚀 Run Analysis", type="primary", disabled=len(st.session_state.companies) < 2):
            run_analysis(sector, years, include_docs)

        if st.session_state.data_collected:
            st.success("✅ Data ready for comparison!")

    with tab2:
        if st.session_state.data_collected and len(st.session_state.companies) >= 2:
            st.markdown("### Select Companies to Compare")

            col1, col2 = st.columns(2)
            with col1:
                company_a = st.selectbox(
                    "Company A",
                    st.session_state.companies,
                    key="comp_a"
                )
            with col2:
                company_b = st.selectbox(
                    "Company B",
                    [c for c in st.session_state.companies if c != company_a],
                    key="comp_b"
                )

            if st.button("Compare", type="primary"):
                display_comparison(company_a, company_b)

            if st.session_state.comparison_result:
                display_comparison(
                    st.session_state.comparison_result.company_a.ticker,
                    st.session_state.comparison_result.company_b.ticker
                )
        else:
            st.info("Run analysis first to enable comparison.")

    with tab3:
        if st.session_state.data_collected and len(st.session_state.companies) >= 2:
            st.markdown("### Peer Group Analysis")

            target = st.selectbox(
                "Select Target Company",
                st.session_state.companies,
                key="peer_target"
            )

            if st.button("Analyze vs Peers", type="primary"):
                display_peer_analysis(target)
        else:
            st.info("Run analysis first to enable peer comparison.")

    with tab4:
        st.markdown("### Export Reports")

        if st.session_state.comparison_result:
            export_report()
        else:
            st.info("Run a comparison first to enable export.")


if __name__ == "__main__":
    main()
