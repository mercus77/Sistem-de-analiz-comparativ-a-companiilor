"""
Document Scraper Module

This module provides functionality for scraping and downloading corporate
documents including annual reports (10-K), quarterly reports (10-Q),
earnings call transcripts, and investor presentations.
"""

import os
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
from urllib.parse import urljoin, urlparse
import hashlib
import time

import requests
from bs4 import BeautifulSoup
from loguru import logger

try:
    import pdfplumber
    PDFPLUMBER_AVAILABLE = True
except ImportError:
    PDFPLUMBER_AVAILABLE = False
    logger.warning("pdfplumber not available. Install with: pip install pdfplumber")

try:
    from PyPDF2 import PdfReader
    PYPDF2_AVAILABLE = True
except ImportError:
    PYPDF2_AVAILABLE = False
    logger.warning("PyPDF2 not available. Install with: pip install PyPDF2")

from ..utils.config import config, DATA_DIR
from ..utils.helpers import (
    retry_with_backoff, clean_text, remove_boilerplate,
    generate_hash, RateLimiter
)


@dataclass
class ScrapedDocument:
    """Container for scraped document data."""

    company_ticker: str
    doc_type: str
    title: str
    date: Optional[datetime]
    fiscal_year: Optional[int]
    fiscal_quarter: Optional[int]
    url: Optional[str]
    file_path: Optional[str]
    content: Optional[str]
    content_hash: str
    metadata: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'company_ticker': self.company_ticker,
            'doc_type': self.doc_type,
            'title': self.title,
            'date': self.date.isoformat() if self.date else None,
            'fiscal_year': self.fiscal_year,
            'fiscal_quarter': self.fiscal_quarter,
            'url': self.url,
            'file_path': self.file_path,
            'content': self.content,
            'content_hash': self.content_hash,
            'metadata': self.metadata
        }


class SECEdgarScraper:
    """
    SEC EDGAR document scraper for 10-K, 10-Q, and 8-K filings.

    Provides access to official SEC filings for US public companies.
    """

    BASE_URL = "https://www.sec.gov"
    EDGAR_SEARCH_URL = "https://efts.sec.gov/LATEST/search-index"
    EDGAR_BROWSE_URL = "https://www.sec.gov/cgi-bin/browse-edgar"

    HEADERS = {
        'User-Agent': 'CompanyAnalyzer research@example.com',
        'Accept-Encoding': 'gzip, deflate',
        'Host': 'www.sec.gov'
    }

    def __init__(self):
        self.rate_limiter = RateLimiter(max_calls=10, period=1)  # SEC rate limit
        self.session = requests.Session()
        self.session.headers.update(self.HEADERS)
        self.documents_dir = DATA_DIR / "documents" / "sec"
        self.documents_dir.mkdir(parents=True, exist_ok=True)

    def _make_request(self, url: str, params: Optional[Dict] = None) -> Optional[requests.Response]:
        """Make HTTP request with rate limiting."""
        self.rate_limiter.wait_if_needed()
        try:
            response = self.session.get(url, params=params, timeout=30)
            response.raise_for_status()
            return response
        except Exception as e:
            logger.error(f"Request failed for {url}: {e}")
            return None

    def get_cik(self, ticker: str) -> Optional[str]:
        """
        Get CIK (Central Index Key) for a ticker.

        Args:
            ticker: Stock ticker symbol.

        Returns:
            CIK string or None.
        """
        url = f"{self.BASE_URL}/cgi-bin/browse-edgar"
        params = {
            'action': 'getcompany',
            'company': ticker,
            'type': '',
            'dateb': '',
            'owner': 'include',
            'count': '10',
            'output': 'atom'
        }

        response = self._make_request(url, params)
        if not response:
            return None

        soup = BeautifulSoup(response.content, 'xml')
        cik_tag = soup.find('cik')
        if cik_tag:
            return cik_tag.text.zfill(10)

        return None

    @retry_with_backoff(max_retries=3, base_delay=1.0)
    def get_filings_list(
        self,
        ticker: str,
        filing_type: str = "10-K",
        limit: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Get list of filings for a company.

        Args:
            ticker: Stock ticker symbol.
            filing_type: Type of filing (10-K, 10-Q, 8-K).
            limit: Maximum number of filings to return.

        Returns:
            List of filing metadata dictionaries.
        """
        cik = self.get_cik(ticker)
        if not cik:
            logger.warning(f"Could not find CIK for {ticker}")
            return []

        # Use SEC's EDGAR full-text search API
        url = f"{self.BASE_URL}/cgi-bin/browse-edgar"
        params = {
            'action': 'getcompany',
            'CIK': cik,
            'type': filing_type,
            'dateb': '',
            'owner': 'include',
            'count': str(limit),
            'output': 'atom'
        }

        response = self._make_request(url, params)
        if not response:
            return []

        soup = BeautifulSoup(response.content, 'xml')
        entries = soup.find_all('entry')

        filings = []
        for entry in entries[:limit]:
            try:
                filing_date = entry.find('filing-date')
                filing_href = entry.find('filing-href')

                filings.append({
                    'ticker': ticker,
                    'cik': cik,
                    'filing_type': filing_type,
                    'title': entry.find('title').text if entry.find('title') else '',
                    'filing_date': filing_date.text if filing_date else None,
                    'filing_url': filing_href.text if filing_href else None,
                    'accession_number': entry.find('accession-number').text if entry.find('accession-number') else None
                })
            except Exception as e:
                logger.warning(f"Error parsing filing entry: {e}")
                continue

        return filings

    def download_filing(
        self,
        filing_url: str,
        ticker: str,
        filing_type: str
    ) -> Optional[ScrapedDocument]:
        """
        Download and parse a SEC filing.

        Args:
            filing_url: URL to the filing index page.
            ticker: Company ticker.
            filing_type: Type of filing.

        Returns:
            ScrapedDocument or None.
        """
        # Get the filing index page
        response = self._make_request(filing_url)
        if not response:
            return None

        soup = BeautifulSoup(response.content, 'html.parser')

        # Find the main document (usually the first .htm file or the filing itself)
        doc_table = soup.find('table', class_='tableFile')
        if not doc_table:
            return None

        # Find the primary document link
        doc_link = None
        for row in doc_table.find_all('tr')[1:]:
            cells = row.find_all('td')
            if len(cells) >= 4:
                doc_type = cells[3].text.strip()
                if filing_type in doc_type or 'Complete submission' in cells[1].text:
                    link = cells[2].find('a')
                    if link:
                        doc_link = urljoin(self.BASE_URL, link['href'])
                        break

        if not doc_link:
            logger.warning(f"Could not find document link in {filing_url}")
            return None

        # Download the document
        doc_response = self._make_request(doc_link)
        if not doc_response:
            return None

        content = doc_response.text

        # Clean HTML content
        doc_soup = BeautifulSoup(content, 'html.parser')
        text_content = doc_soup.get_text(separator='\n')
        text_content = clean_text(text_content)
        text_content = remove_boilerplate(text_content)

        # Extract date from URL or content
        date_match = re.search(r'(\d{4}-\d{2}-\d{2})', filing_url)
        filing_date = datetime.strptime(date_match.group(1), '%Y-%m-%d') if date_match else None

        # Extract fiscal year
        fiscal_year = None
        if filing_date:
            fiscal_year = filing_date.year
        else:
            fy_match = re.search(r'fiscal year ended.*?(\d{4})', text_content, re.IGNORECASE)
            if fy_match:
                fiscal_year = int(fy_match.group(1))

        content_hash = generate_hash(text_content)

        return ScrapedDocument(
            company_ticker=ticker,
            doc_type=filing_type,
            title=f"{ticker} {filing_type} {filing_date.year if filing_date else ''}",
            date=filing_date,
            fiscal_year=fiscal_year,
            fiscal_quarter=None if filing_type == '10-K' else self._extract_quarter(text_content),
            url=doc_link,
            file_path=None,
            content=text_content,
            content_hash=content_hash,
            metadata={
                'source': 'SEC EDGAR',
                'filing_url': filing_url
            }
        )

    def _extract_quarter(self, content: str) -> Optional[int]:
        """Extract quarter number from content."""
        patterns = [
            r'Q([1-4])\s*\d{4}',
            r'quarter ended.*?(first|second|third|fourth)',
            r'([1-4])(?:st|nd|rd|th)\s*quarter'
        ]

        quarter_map = {'first': 1, 'second': 2, 'third': 3, 'fourth': 4}

        for pattern in patterns:
            match = re.search(pattern, content, re.IGNORECASE)
            if match:
                q = match.group(1)
                if q.isdigit():
                    return int(q)
                return quarter_map.get(q.lower())

        return None

    def scrape_filings(
        self,
        ticker: str,
        filing_types: List[str] = ["10-K"],
        years: int = 3
    ) -> List[ScrapedDocument]:
        """
        Scrape multiple filings for a company.

        Args:
            ticker: Stock ticker symbol.
            filing_types: List of filing types to scrape.
            years: Number of years of filings.

        Returns:
            List of ScrapedDocument objects.
        """
        documents = []

        for filing_type in filing_types:
            limit = years if filing_type == "10-K" else years * 4

            filings = self.get_filings_list(ticker, filing_type, limit)
            logger.info(f"Found {len(filings)} {filing_type} filings for {ticker}")

            for filing in filings:
                if filing.get('filing_url'):
                    doc = self.download_filing(
                        filing['filing_url'],
                        ticker,
                        filing_type
                    )
                    if doc:
                        documents.append(doc)
                        logger.debug(f"Downloaded {filing_type} for {ticker}: {doc.title}")

        return documents


class PDFDocumentParser:
    """
    PDF document parser for annual reports and presentations.

    Extracts text content from PDF files with section identification.
    """

    # Common section markers in annual reports
    SECTION_PATTERNS = {
        'business': [
            r'(?:item\s*1\.?\s*)?business\s*$',
            r'description of (?:the )?business',
            r'our business'
        ],
        'risk_factors': [
            r'(?:item\s*1a\.?\s*)?risk factors',
            r'risks and uncertainties'
        ],
        'mda': [
            r"(?:item\s*7\.?\s*)?management'?s discussion and analysis",
            r'md&a',
            r'management discussion'
        ],
        'strategy': [
            r'strategic (?:overview|priorities|direction)',
            r'business strategy',
            r'our strategy'
        ],
        'financial_statements': [
            r'consolidated financial statements',
            r'financial statements and supplementary data'
        ],
        'notes': [
            r'notes to (?:consolidated )?financial statements',
            r'notes to the financial statements'
        ]
    }

    def __init__(self):
        self.documents_dir = DATA_DIR / "documents" / "pdf"
        self.documents_dir.mkdir(parents=True, exist_ok=True)

    def download_pdf(self, url: str, filename: str) -> Optional[Path]:
        """
        Download a PDF file.

        Args:
            url: URL to download from.
            filename: Local filename to save as.

        Returns:
            Path to downloaded file or None.
        """
        try:
            response = requests.get(url, timeout=60, stream=True)
            response.raise_for_status()

            filepath = self.documents_dir / filename
            with open(filepath, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)

            logger.info(f"Downloaded PDF: {filepath}")
            return filepath

        except Exception as e:
            logger.error(f"Failed to download PDF from {url}: {e}")
            return None

    def extract_text_pdfplumber(self, filepath: Path) -> Tuple[str, Dict[str, Any]]:
        """
        Extract text from PDF using pdfplumber.

        Args:
            filepath: Path to PDF file.

        Returns:
            Tuple of (extracted text, metadata).
        """
        if not PDFPLUMBER_AVAILABLE:
            raise ImportError("pdfplumber is not installed")

        text_parts = []
        metadata = {'pages': 0, 'tables_found': 0}

        try:
            with pdfplumber.open(filepath) as pdf:
                metadata['pages'] = len(pdf.pages)

                for i, page in enumerate(pdf.pages):
                    # Extract text
                    page_text = page.extract_text() or ''
                    text_parts.append(f"\n--- Page {i + 1} ---\n")
                    text_parts.append(page_text)

                    # Count tables
                    tables = page.extract_tables()
                    metadata['tables_found'] += len(tables)

        except Exception as e:
            logger.error(f"Error extracting text with pdfplumber: {e}")

        return '\n'.join(text_parts), metadata

    def extract_text_pypdf2(self, filepath: Path) -> Tuple[str, Dict[str, Any]]:
        """
        Extract text from PDF using PyPDF2.

        Args:
            filepath: Path to PDF file.

        Returns:
            Tuple of (extracted text, metadata).
        """
        if not PYPDF2_AVAILABLE:
            raise ImportError("PyPDF2 is not installed")

        text_parts = []
        metadata = {'pages': 0}

        try:
            reader = PdfReader(filepath)
            metadata['pages'] = len(reader.pages)

            for i, page in enumerate(reader.pages):
                page_text = page.extract_text() or ''
                text_parts.append(f"\n--- Page {i + 1} ---\n")
                text_parts.append(page_text)

        except Exception as e:
            logger.error(f"Error extracting text with PyPDF2: {e}")

        return '\n'.join(text_parts), metadata

    def extract_text(self, filepath: Path) -> Tuple[str, Dict[str, Any]]:
        """
        Extract text from PDF using best available method.

        Args:
            filepath: Path to PDF file.

        Returns:
            Tuple of (extracted text, metadata).
        """
        if PDFPLUMBER_AVAILABLE:
            return self.extract_text_pdfplumber(filepath)
        elif PYPDF2_AVAILABLE:
            return self.extract_text_pypdf2(filepath)
        else:
            raise ImportError("No PDF library available. Install pdfplumber or PyPDF2.")

    def identify_sections(self, text: str) -> Dict[str, Tuple[int, int]]:
        """
        Identify document sections and their positions.

        Args:
            text: Full document text.

        Returns:
            Dictionary mapping section names to (start, end) positions.
        """
        sections = {}
        text_lower = text.lower()

        for section_name, patterns in self.SECTION_PATTERNS.items():
            for pattern in patterns:
                matches = list(re.finditer(pattern, text_lower, re.MULTILINE | re.IGNORECASE))
                if matches:
                    start = matches[0].start()
                    # Find end (next section or end of document)
                    end = len(text)
                    sections[section_name] = (start, end)
                    break

        # Sort sections by start position and adjust end positions
        sorted_sections = sorted(sections.items(), key=lambda x: x[1][0])
        adjusted_sections = {}

        for i, (name, (start, _)) in enumerate(sorted_sections):
            if i + 1 < len(sorted_sections):
                end = sorted_sections[i + 1][1][0]
            else:
                end = len(text)
            adjusted_sections[name] = (start, end)

        return adjusted_sections

    def extract_section(self, text: str, section_name: str) -> Optional[str]:
        """
        Extract a specific section from document.

        Args:
            text: Full document text.
            section_name: Name of section to extract.

        Returns:
            Section text or None if not found.
        """
        sections = self.identify_sections(text)

        if section_name in sections:
            start, end = sections[section_name]
            section_text = text[start:end]
            return clean_text(section_text)

        return None

    def parse_document(
        self,
        filepath: Path,
        ticker: str,
        doc_type: str = "annual_report"
    ) -> Optional[ScrapedDocument]:
        """
        Parse a PDF document.

        Args:
            filepath: Path to PDF file.
            ticker: Company ticker.
            doc_type: Type of document.

        Returns:
            ScrapedDocument or None.
        """
        try:
            text, metadata = self.extract_text(filepath)

            if not text:
                logger.warning(f"No text extracted from {filepath}")
                return None

            text = clean_text(text)
            text = remove_boilerplate(text)

            # Try to extract date and fiscal year from content
            date = None
            fiscal_year = None

            date_patterns = [
                r'(?:for the )?(?:fiscal )?year ended\s+(\w+\s+\d{1,2},?\s+\d{4})',
                r'(\d{4})\s*annual report',
                r'annual report\s*(\d{4})'
            ]

            for pattern in date_patterns:
                match = re.search(pattern, text, re.IGNORECASE)
                if match:
                    date_str = match.group(1)
                    try:
                        if date_str.isdigit():
                            fiscal_year = int(date_str)
                        else:
                            date = datetime.strptime(date_str.replace(',', ''), '%B %d %Y')
                            fiscal_year = date.year
                        break
                    except ValueError:
                        continue

            content_hash = generate_hash(text)

            return ScrapedDocument(
                company_ticker=ticker,
                doc_type=doc_type,
                title=f"{ticker} {doc_type} {fiscal_year or ''}".strip(),
                date=date,
                fiscal_year=fiscal_year,
                fiscal_quarter=None,
                url=None,
                file_path=str(filepath),
                content=text,
                content_hash=content_hash,
                metadata={
                    'pages': metadata.get('pages'),
                    'tables_found': metadata.get('tables_found'),
                    'sections': list(self.identify_sections(text).keys())
                }
            )

        except Exception as e:
            logger.error(f"Error parsing PDF {filepath}: {e}")
            return None


class InvestorRelationsScraper:
    """
    Scraper for investor relations pages.

    Finds and downloads documents from company IR websites.
    """

    # Common IR page URL patterns
    IR_PATTERNS = [
        '/investor-relations',
        '/investors',
        '/ir',
        '/investor',
        '/shareholderservices'
    ]

    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
        self.rate_limiter = RateLimiter(max_calls=30, period=60)
        self.pdf_parser = PDFDocumentParser()

    def find_ir_page(self, company_website: str) -> Optional[str]:
        """
        Find investor relations page URL.

        Args:
            company_website: Company main website URL.

        Returns:
            IR page URL or None.
        """
        if not company_website:
            return None

        # Normalize URL
        if not company_website.startswith('http'):
            company_website = 'https://' + company_website

        base_url = company_website.rstrip('/')

        for pattern in self.IR_PATTERNS:
            ir_url = base_url + pattern
            self.rate_limiter.wait_if_needed()

            try:
                response = self.session.get(ir_url, timeout=10, allow_redirects=True)
                if response.status_code == 200:
                    return response.url
            except Exception:
                continue

        return None

    def find_documents(
        self,
        ir_url: str,
        doc_types: List[str] = ["annual", "quarterly", "presentation"]
    ) -> List[Dict[str, str]]:
        """
        Find document links on IR page.

        Args:
            ir_url: Investor relations page URL.
            doc_types: Types of documents to find.

        Returns:
            List of document info dictionaries.
        """
        self.rate_limiter.wait_if_needed()

        try:
            response = self.session.get(ir_url, timeout=30)
            response.raise_for_status()
        except Exception as e:
            logger.error(f"Failed to fetch IR page {ir_url}: {e}")
            return []

        soup = BeautifulSoup(response.content, 'html.parser')
        documents = []

        # Find all PDF links
        for link in soup.find_all('a', href=True):
            href = link['href']
            text = link.get_text().lower()

            if '.pdf' in href.lower():
                # Determine document type
                doc_type = None
                for dt in doc_types:
                    if dt in text or dt in href.lower():
                        doc_type = dt
                        break

                if doc_type:
                    full_url = urljoin(ir_url, href)
                    documents.append({
                        'url': full_url,
                        'type': doc_type,
                        'title': link.get_text().strip()
                    })

        return documents

    def scrape_company_documents(
        self,
        ticker: str,
        company_website: str,
        doc_types: List[str] = ["annual"]
    ) -> List[ScrapedDocument]:
        """
        Scrape documents from company IR page.

        Args:
            ticker: Company ticker.
            company_website: Company website URL.
            doc_types: Types of documents to scrape.

        Returns:
            List of ScrapedDocument objects.
        """
        ir_url = self.find_ir_page(company_website)
        if not ir_url:
            logger.warning(f"Could not find IR page for {ticker}")
            return []

        doc_links = self.find_documents(ir_url, doc_types)
        logger.info(f"Found {len(doc_links)} documents on IR page for {ticker}")

        documents = []
        for doc_info in doc_links[:10]:  # Limit downloads
            filename = f"{ticker}_{doc_info['type']}_{hashlib.md5(doc_info['url'].encode()).hexdigest()[:8]}.pdf"
            filepath = self.pdf_parser.download_pdf(doc_info['url'], filename)

            if filepath:
                doc = self.pdf_parser.parse_document(filepath, ticker, doc_info['type'])
                if doc:
                    doc.url = doc_info['url']
                    doc.metadata['ir_title'] = doc_info['title']
                    documents.append(doc)

        return documents


class DocumentScraper:
    """
    Unified document scraper that combines multiple sources.

    Example:
        >>> scraper = DocumentScraper()
        >>> docs = scraper.scrape_all("AAPL", years=3)
    """

    def __init__(self):
        self.sec_scraper = SECEdgarScraper()
        self.pdf_parser = PDFDocumentParser()
        self.ir_scraper = InvestorRelationsScraper()

    def scrape_sec_filings(
        self,
        ticker: str,
        filing_types: List[str] = ["10-K", "10-Q"],
        years: int = 3
    ) -> List[ScrapedDocument]:
        """
        Scrape SEC filings for a company.

        Args:
            ticker: Stock ticker symbol.
            filing_types: Types of SEC filings.
            years: Number of years.

        Returns:
            List of ScrapedDocument objects.
        """
        return self.sec_scraper.scrape_filings(ticker, filing_types, years)

    def scrape_ir_documents(
        self,
        ticker: str,
        company_website: str,
        doc_types: List[str] = ["annual", "presentation"]
    ) -> List[ScrapedDocument]:
        """
        Scrape documents from company IR page.

        Args:
            ticker: Stock ticker symbol.
            company_website: Company website URL.
            doc_types: Types of documents.

        Returns:
            List of ScrapedDocument objects.
        """
        return self.ir_scraper.scrape_company_documents(ticker, company_website, doc_types)

    def parse_local_pdf(
        self,
        filepath: str,
        ticker: str,
        doc_type: str = "annual_report"
    ) -> Optional[ScrapedDocument]:
        """
        Parse a local PDF file.

        Args:
            filepath: Path to PDF file.
            ticker: Company ticker.
            doc_type: Document type.

        Returns:
            ScrapedDocument or None.
        """
        return self.pdf_parser.parse_document(Path(filepath), ticker, doc_type)

    def scrape_all(
        self,
        ticker: str,
        company_website: Optional[str] = None,
        years: int = 3,
        include_quarterly: bool = True
    ) -> List[ScrapedDocument]:
        """
        Scrape all available documents for a company.

        Args:
            ticker: Stock ticker symbol.
            company_website: Optional company website URL.
            years: Number of years of data.
            include_quarterly: Include quarterly reports.

        Returns:
            List of ScrapedDocument objects.
        """
        all_documents = []

        # Scrape SEC filings
        filing_types = ["10-K"]
        if include_quarterly:
            filing_types.append("10-Q")

        try:
            sec_docs = self.scrape_sec_filings(ticker, filing_types, years)
            all_documents.extend(sec_docs)
            logger.info(f"Scraped {len(sec_docs)} SEC filings for {ticker}")
        except Exception as e:
            logger.error(f"Error scraping SEC filings for {ticker}: {e}")

        # Scrape IR page if website provided
        if company_website:
            try:
                ir_docs = self.scrape_ir_documents(ticker, company_website)
                all_documents.extend(ir_docs)
                logger.info(f"Scraped {len(ir_docs)} IR documents for {ticker}")
            except Exception as e:
                logger.error(f"Error scraping IR page for {ticker}: {e}")

        # Deduplicate by content hash
        seen_hashes = set()
        unique_docs = []
        for doc in all_documents:
            if doc.content_hash not in seen_hashes:
                seen_hashes.add(doc.content_hash)
                unique_docs.append(doc)

        logger.info(f"Total unique documents for {ticker}: {len(unique_docs)}")
        return unique_docs
