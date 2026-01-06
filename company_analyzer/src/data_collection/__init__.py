"""Data collection modules for Company Analyzer."""

from .financial_api import (
    FinancialAPIBase, YFinanceAPI, AlphaVantageAPI, FinancialModelingPrepAPI,
    FinancialDataCollector, FinancialData, CompanyInfo
)
from .document_scraper import (
    DocumentScraper, SECEdgarScraper, PDFDocumentParser,
    InvestorRelationsScraper, ScrapedDocument
)
from .news_collector import (
    NewsCollector, NewsAPICollector, RSSFeedCollector,
    PressReleaseScraper, NewsArticle
)

__all__ = [
    # Financial APIs
    "FinancialAPIBase", "YFinanceAPI", "AlphaVantageAPI", "FinancialModelingPrepAPI",
    "FinancialDataCollector", "FinancialData", "CompanyInfo",
    # Document Scraping
    "DocumentScraper", "SECEdgarScraper", "PDFDocumentParser",
    "InvestorRelationsScraper", "ScrapedDocument",
    # News Collection
    "NewsCollector", "NewsAPICollector", "RSSFeedCollector",
    "PressReleaseScraper", "NewsArticle"
]
