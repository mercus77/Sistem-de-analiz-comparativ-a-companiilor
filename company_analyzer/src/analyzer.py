"""
Company Analyzer - Main Orchestration Module

This module provides the main CompanyAnalyzer class that orchestrates
all components of the company analysis system.
"""

from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from loguru import logger

from .utils.config import config, Config
from .data_storage.database import (
    init_database, DatabaseManager, CompanyRepository,
    FinancialMetricRepository, DocumentRepository
)
from .data_storage.vector_store import VectorStore
from .data_collection.financial_api import FinancialDataCollector, CompanyInfo, FinancialData
from .data_collection.document_scraper import DocumentScraper, ScrapedDocument
from .data_collection.news_collector import NewsCollector, NewsArticle
from .nlp_processing.document_parser import DocumentParser, ParsedDocument
from .nlp_processing.entity_extraction import EntityExtractor, EntityExtractionResult
from .nlp_processing.topic_modeling import TopicModeler, TopicModelResult
from .nlp_processing.sentiment_analyzer import SentimentAnalyzer, DocumentSentimentAnalysis
from .comparison_engine.scoring_system import (
    ComparisonEngine, ComparisonScore, PeerGroupComparison
)
from .comparison_engine.metrics_calculator import (
    DimensionalScorer, FinancialMetricsCalculator
)
from .reporting.report_generator import ComparativeReport, GeneratedReport
from .reporting.visualizations import ComparisonVisualizer


@dataclass
class CompanyData:
    """Container for all collected data about a company."""

    ticker: str
    name: str
    info: Optional[CompanyInfo] = None
    financials: List[FinancialData] = field(default_factory=list)
    documents: List[ScrapedDocument] = field(default_factory=list)
    parsed_documents: List[ParsedDocument] = field(default_factory=list)
    news: List[NewsArticle] = field(default_factory=list)
    entities: Optional[EntityExtractionResult] = None
    topics: Optional[TopicModelResult] = None
    sentiment: Optional[DocumentSentimentAnalysis] = None
    metrics: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


class CompanyAnalyzer:
    """
    Main orchestrator for company analysis.

    Provides a unified interface for:
    - Adding and managing companies
    - Collecting financial and document data
    - Processing documents with NLP
    - Running comparative analysis
    - Generating reports and visualizations

    Example:
        >>> analyzer = CompanyAnalyzer(sector="Technology")
        >>> analyzer.add_company("AAPL", "Apple Inc.")
        >>> analyzer.add_company("MSFT", "Microsoft Corp.")
        >>> analyzer.collect_financial_data(years=3)
        >>> comparison = analyzer.compare_companies("AAPL", "MSFT")
        >>> report = comparison.generate_report(format='html')
    """

    def __init__(
        self,
        sector: Optional[str] = None,
        use_database: bool = True,
        database_path: Optional[str] = None
    ):
        """
        Initialize the Company Analyzer.

        Args:
            sector: Industry sector for analysis.
            use_database: Whether to use persistent database storage.
            database_path: Custom database path.
        """
        self.sector = sector
        self.companies: Dict[str, CompanyData] = {}

        # Initialize components
        self._init_database(use_database, database_path)
        self._init_collectors()
        self._init_processors()
        self._init_engines()

        logger.info(f"CompanyAnalyzer initialized for sector: {sector or 'All'}")

    def _init_database(self, use_database: bool, database_path: Optional[str]) -> None:
        """Initialize database connection."""
        if use_database:
            try:
                self.db = init_database(
                    connection_string=database_path,
                    use_sqlite=True,
                    create_tables=True
                )
                self.company_repo = CompanyRepository(self.db)
                self.financial_repo = FinancialMetricRepository(self.db)
                self.document_repo = DocumentRepository(self.db)
                logger.info("Database initialized successfully")
            except Exception as e:
                logger.warning(f"Database initialization failed: {e}")
                self.db = None
                self.company_repo = None
        else:
            self.db = None
            self.company_repo = None

    def _init_collectors(self) -> None:
        """Initialize data collectors."""
        self.financial_collector = FinancialDataCollector()
        self.document_scraper = DocumentScraper()
        self.news_collector = NewsCollector()

    def _init_processors(self) -> None:
        """Initialize NLP processors."""
        self.document_parser = DocumentParser()
        self.entity_extractor = EntityExtractor()
        self.topic_modeler = TopicModeler()
        self.sentiment_analyzer = SentimentAnalyzer()

    def _init_engines(self) -> None:
        """Initialize analysis engines."""
        self.comparison_engine = ComparisonEngine()
        self.scorer = DimensionalScorer()
        self.metrics_calculator = FinancialMetricsCalculator()
        self.visualizer = ComparisonVisualizer()

    def add_company(
        self,
        ticker: str,
        name: Optional[str] = None,
        fetch_info: bool = True
    ) -> CompanyData:
        """
        Add a company to the analysis.

        Args:
            ticker: Stock ticker symbol.
            name: Company name (fetched if not provided).
            fetch_info: Whether to fetch company info from API.

        Returns:
            CompanyData object.
        """
        ticker = ticker.upper()

        if ticker in self.companies:
            logger.info(f"Company {ticker} already added")
            return self.companies[ticker]

        # Fetch company info if needed
        info = None
        if fetch_info:
            info = self.financial_collector.get_company_info(ticker)
            if info and not name:
                name = info.name

        company_data = CompanyData(
            ticker=ticker,
            name=name or ticker,
            info=info
        )
        self.companies[ticker] = company_data

        # Save to database if available
        if self.company_repo:
            try:
                self.company_repo.create(
                    ticker=ticker,
                    name=name or ticker,
                    sector=info.sector if info else self.sector,
                    industry=info.industry if info else None,
                    market_cap=info.market_cap if info else None
                )
            except Exception as e:
                logger.debug(f"Company may already exist in database: {e}")

        logger.info(f"Added company: {ticker} ({name or 'Name not available'})")
        return company_data

    def remove_company(self, ticker: str) -> bool:
        """
        Remove a company from the analysis.

        Args:
            ticker: Stock ticker symbol.

        Returns:
            True if removed, False if not found.
        """
        ticker = ticker.upper()
        if ticker in self.companies:
            del self.companies[ticker]
            logger.info(f"Removed company: {ticker}")
            return True
        return False

    def collect_financial_data(
        self,
        tickers: Optional[List[str]] = None,
        years: int = 3,
        include_quarterly: bool = False
    ) -> Dict[str, List[FinancialData]]:
        """
        Collect financial data for companies.

        Args:
            tickers: List of tickers (all if None).
            years: Number of years of data.
            include_quarterly: Include quarterly data.

        Returns:
            Dictionary of ticker -> financial data.
        """
        tickers = tickers or list(self.companies.keys())
        results = {}

        for ticker in tickers:
            if ticker not in self.companies:
                logger.warning(f"Company {ticker} not added. Skipping.")
                continue

            try:
                financials = self.financial_collector.get_full_financials(
                    ticker=ticker,
                    years=years,
                    include_quarterly=include_quarterly
                )
                self.companies[ticker].financials = financials
                results[ticker] = financials

                # Calculate derived metrics
                if financials:
                    metrics = self._calculate_metrics(financials)
                    self.companies[ticker].metrics.update(metrics)

                logger.info(f"Collected {len(financials)} periods of financial data for {ticker}")

            except Exception as e:
                logger.error(f"Failed to collect financial data for {ticker}: {e}")

        return results

    def collect_documents(
        self,
        tickers: Optional[List[str]] = None,
        doc_types: List[str] = ["10-K"],
        years: int = 3
    ) -> Dict[str, List[ScrapedDocument]]:
        """
        Collect documents for companies.

        Args:
            tickers: List of tickers (all if None).
            doc_types: Types of documents to collect.
            years: Number of years of documents.

        Returns:
            Dictionary of ticker -> documents.
        """
        tickers = tickers or list(self.companies.keys())
        results = {}

        for ticker in tickers:
            if ticker not in self.companies:
                continue

            try:
                # Get company website for IR scraping
                company_website = None
                if self.companies[ticker].info:
                    company_website = self.companies[ticker].info.website

                documents = self.document_scraper.scrape_all(
                    ticker=ticker,
                    company_website=company_website,
                    years=years,
                    include_quarterly="10-Q" in doc_types
                )
                self.companies[ticker].documents = documents
                results[ticker] = documents

                logger.info(f"Collected {len(documents)} documents for {ticker}")

            except Exception as e:
                logger.error(f"Failed to collect documents for {ticker}: {e}")

        return results

    def process_documents(
        self,
        tickers: Optional[List[str]] = None,
        extract_entities: bool = True,
        analyze_topics: bool = True,
        analyze_sentiment: bool = True
    ) -> None:
        """
        Process collected documents with NLP.

        Args:
            tickers: List of tickers (all if None).
            extract_entities: Run entity extraction.
            analyze_topics: Run topic modeling.
            analyze_sentiment: Run sentiment analysis.
        """
        tickers = tickers or list(self.companies.keys())

        for ticker in tickers:
            company = self.companies.get(ticker)
            if not company or not company.documents:
                continue

            # Parse documents
            parsed_docs = []
            all_text = ""

            for doc in company.documents:
                if doc.content:
                    parsed = self.document_parser.parse(doc.content)
                    parsed_docs.append(parsed)
                    all_text += " " + doc.content

            company.parsed_documents = parsed_docs

            # Entity extraction
            if extract_entities and all_text:
                try:
                    company.entities = self.entity_extractor.extract(all_text)
                    logger.debug(f"Extracted {len(company.entities.entities)} entities for {ticker}")
                except Exception as e:
                    logger.warning(f"Entity extraction failed for {ticker}: {e}")

            # Topic modeling
            if analyze_topics and len(parsed_docs) > 1:
                try:
                    doc_texts = [d.cleaned_content for d in parsed_docs]
                    company.topics = self.topic_modeler.fit_transform(doc_texts)
                    logger.debug(f"Identified {len(company.topics.topics)} topics for {ticker}")
                except Exception as e:
                    logger.warning(f"Topic modeling failed for {ticker}: {e}")

            # Sentiment analysis
            if analyze_sentiment and all_text:
                try:
                    company.sentiment = self.sentiment_analyzer.analyze_document(all_text)
                    logger.debug(f"Sentiment analysis complete for {ticker}")
                except Exception as e:
                    logger.warning(f"Sentiment analysis failed for {ticker}: {e}")

            logger.info(f"Processed documents for {ticker}")

    def compare_companies(
        self,
        ticker_a: str,
        ticker_b: str
    ) -> ComparisonResult:
        """
        Compare two companies.

        Args:
            ticker_a: First company ticker.
            ticker_b: Second company ticker.

        Returns:
            ComparisonResult object with methods to generate reports.
        """
        ticker_a = ticker_a.upper()
        ticker_b = ticker_b.upper()

        if ticker_a not in self.companies:
            raise ValueError(f"Company {ticker_a} not found. Add it first.")
        if ticker_b not in self.companies:
            raise ValueError(f"Company {ticker_b} not found. Add it first.")

        company_a = self.companies[ticker_a]
        company_b = self.companies[ticker_b]

        # Prepare comparison data
        data_a = {
            'ticker': ticker_a,
            'name': company_a.name,
            'sector': company_a.info.sector if company_a.info else self.sector,
            'metrics': company_a.metrics,
            'qualitative': {
                'sentiment': company_a.sentiment.overall_sentiment if company_a.sentiment else None,
                'entities_count': len(company_a.entities.entities) if company_a.entities else 0
            }
        }

        data_b = {
            'ticker': ticker_b,
            'name': company_b.name,
            'sector': company_b.info.sector if company_b.info else self.sector,
            'metrics': company_b.metrics,
            'qualitative': {
                'sentiment': company_b.sentiment.overall_sentiment if company_b.sentiment else None,
                'entities_count': len(company_b.entities.entities) if company_b.entities else 0
            }
        }

        # Run comparison
        comparison_score = self.comparison_engine.compare_two_companies(data_a, data_b)

        return ComparisonResult(
            analyzer=self,
            company_a=company_a,
            company_b=company_b,
            comparison_score=comparison_score
        )

    def compare_to_peers(
        self,
        target_ticker: str,
        peer_tickers: Optional[List[str]] = None
    ) -> PeerGroupComparison:
        """
        Compare a company to its peer group.

        Args:
            target_ticker: Target company ticker.
            peer_tickers: List of peer tickers (all others if None).

        Returns:
            PeerGroupComparison object.
        """
        target_ticker = target_ticker.upper()

        if target_ticker not in self.companies:
            raise ValueError(f"Company {target_ticker} not found")

        if peer_tickers is None:
            peer_tickers = [t for t in self.companies.keys() if t != target_ticker]

        target_company = self.companies[target_ticker]
        peer_companies = [self.companies[t] for t in peer_tickers if t in self.companies]

        target_data = {
            'ticker': target_ticker,
            'name': target_company.name,
            'metrics': target_company.metrics
        }

        peer_data = [
            {
                'ticker': p.ticker,
                'name': p.name,
                'metrics': p.metrics
            }
            for p in peer_companies
        ]

        return self.comparison_engine.compare_to_peer_group(target_data, peer_data)

    def _calculate_metrics(self, financials: List[FinancialData]) -> Dict[str, float]:
        """Calculate derived metrics from financial data."""
        if not financials:
            return {}

        latest = financials[0]  # Most recent
        metrics = {}

        # Basic metrics from latest data
        if latest.ebitda_margin is not None:
            metrics['ebitda_margin'] = latest.ebitda_margin
        if latest.gross_margin is not None:
            metrics['gross_margin'] = latest.gross_margin
        if latest.net_margin is not None:
            metrics['net_margin'] = latest.net_margin
        if latest.roe is not None:
            metrics['roe'] = latest.roe
        if latest.roa is not None:
            metrics['roa'] = latest.roa
        if latest.roic is not None:
            metrics['roic'] = latest.roic
        if latest.debt_to_equity is not None:
            metrics['leverage'] = latest.debt_to_equity

        # Growth metrics
        if len(financials) >= 2:
            revenues = [f.revenue for f in financials if f.revenue]
            if len(revenues) >= 2:
                from .utils.helpers import calculate_percentage_change, calculate_cagr
                metrics['revenue_growth_yoy'] = calculate_percentage_change(
                    revenues[0], revenues[1]
                )
                if len(revenues) >= 4:
                    cagr = calculate_cagr(revenues[-1], revenues[0], len(revenues) - 1)
                    if cagr:
                        metrics['revenue_growth_3y'] = cagr

        # Cash flow metrics
        if latest.operating_cash_flow and latest.capital_expenditure:
            metrics['fcf'] = latest.operating_cash_flow + latest.capital_expenditure
            if latest.net_income and latest.net_income > 0:
                metrics['fcf_conversion'] = metrics['fcf'] / latest.net_income

        # Investment intensity
        if latest.capital_expenditure and latest.revenue:
            metrics['capex_intensity'] = abs(latest.capital_expenditure) / latest.revenue

        return metrics

    def get_company(self, ticker: str) -> Optional[CompanyData]:
        """Get company data by ticker."""
        return self.companies.get(ticker.upper())

    @property
    def company_list(self) -> List[str]:
        """Get list of all company tickers."""
        return list(self.companies.keys())


class ComparisonResult:
    """
    Wrapper for comparison results with report generation methods.
    """

    def __init__(
        self,
        analyzer: CompanyAnalyzer,
        company_a: CompanyData,
        company_b: CompanyData,
        comparison_score: ComparisonScore
    ):
        self.analyzer = analyzer
        self.company_a = company_a
        self.company_b = company_b
        self.comparison_score = comparison_score

    def generate_report(
        self,
        format: str = 'html',
        include_visualizations: bool = True,
        dimensions: Optional[List[str]] = None
    ) -> GeneratedReport:
        """
        Generate comparison report.

        Args:
            format: Output format ('html', 'markdown').
            include_visualizations: Include charts.
            dimensions: Specific dimensions to include.

        Returns:
            GeneratedReport object.
        """
        report_gen = ComparativeReport(
            company_a_id=self.company_a.ticker,
            company_b_id=self.company_b.ticker,
            company_a_name=self.company_a.name,
            company_b_name=self.company_b.name
        )
        report_gen.set_comparison_data(self.comparison_score)

        return report_gen.generate_full_report(
            include_executive_summary=True,
            include_all_dimensions=True,
            include_risk_matrix=True,
            dimensions=dimensions
        )

    def save_report(self, filepath: str, format: str = 'html') -> str:
        """
        Save report to file.

        Args:
            filepath: Output filepath.
            format: Output format.

        Returns:
            Path to saved file.
        """
        report = self.generate_report(format=format)
        report.save(filepath)
        return filepath

    @property
    def winner(self) -> Optional[str]:
        """Get overall winner ticker."""
        return self.comparison_score.overall_winner

    @property
    def similarity(self) -> float:
        """Get similarity score."""
        return self.comparison_score.similarity_score

    @property
    def key_differences(self) -> List[str]:
        """Get key differentiators."""
        return self.comparison_score.key_differentiators

    def summary(self) -> str:
        """Get text summary of comparison."""
        return self.comparison_score.difference_report.summary


# Convenience function for quick analysis
def analyze_companies(
    tickers: List[str],
    sector: Optional[str] = None,
    years: int = 3
) -> CompanyAnalyzer:
    """
    Quick function to analyze multiple companies.

    Args:
        tickers: List of stock tickers.
        sector: Industry sector.
        years: Years of data to collect.

    Returns:
        Configured CompanyAnalyzer instance.

    Example:
        >>> analyzer = analyze_companies(['AAPL', 'MSFT', 'GOOG'], sector='Technology')
        >>> comparison = analyzer.compare_companies('AAPL', 'MSFT')
    """
    analyzer = CompanyAnalyzer(sector=sector)

    for ticker in tickers:
        analyzer.add_company(ticker)

    analyzer.collect_financial_data(years=years)

    return analyzer
