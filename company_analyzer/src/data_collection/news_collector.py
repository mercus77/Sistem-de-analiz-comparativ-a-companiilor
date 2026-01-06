"""
News Collector Module

This module provides functionality for collecting news articles and
press releases related to companies from various sources including
News API, RSS feeds, and company websites.
"""

import re
import hashlib
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Set
from dataclasses import dataclass, field
from urllib.parse import urljoin, urlparse
import xml.etree.ElementTree as ET

import requests
from bs4 import BeautifulSoup
from loguru import logger

from ..utils.config import config
from ..utils.helpers import (
    retry_with_backoff, clean_text, generate_hash,
    RateLimiter, truncate_text
)


@dataclass
class NewsArticle:
    """Container for news article data."""

    title: str
    content: Optional[str]
    summary: Optional[str]
    url: str
    source: str
    published_date: Optional[datetime]
    author: Optional[str]
    company_ticker: Optional[str]
    categories: List[str] = field(default_factory=list)
    sentiment: Optional[float] = None
    relevance_score: Optional[float] = None
    content_hash: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not self.content_hash and self.content:
            self.content_hash = generate_hash(self.content)
        elif not self.content_hash and self.title:
            self.content_hash = generate_hash(self.title + self.url)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'title': self.title,
            'content': self.content,
            'summary': self.summary,
            'url': self.url,
            'source': self.source,
            'published_date': self.published_date.isoformat() if self.published_date else None,
            'author': self.author,
            'company_ticker': self.company_ticker,
            'categories': self.categories,
            'sentiment': self.sentiment,
            'relevance_score': self.relevance_score,
            'content_hash': self.content_hash,
            'metadata': self.metadata
        }


class NewsAPICollector:
    """
    Collector for news from NewsAPI.org.

    Requires a NewsAPI key for access.
    Free tier: 100 requests/day, articles from past month only.
    """

    BASE_URL = "https://newsapi.org/v2"

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or config.api.news_api_key
        if not self.api_key:
            logger.warning("News API key not configured")
        self.rate_limiter = RateLimiter(max_calls=100, period=86400)  # 100/day

    def _make_request(
        self,
        endpoint: str,
        params: Dict[str, Any]
    ) -> Optional[Dict]:
        """Make API request."""
        if not self.api_key:
            raise ValueError("News API key not configured")

        params['apiKey'] = self.api_key
        self.rate_limiter.wait_if_needed()

        try:
            url = f"{self.BASE_URL}/{endpoint}"
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()

            if data.get('status') == 'error':
                logger.error(f"News API error: {data.get('message')}")
                return None

            return data

        except Exception as e:
            logger.error(f"News API request failed: {e}")
            return None

    @retry_with_backoff(max_retries=2, base_delay=1.0)
    def search_news(
        self,
        query: str,
        from_date: Optional[datetime] = None,
        to_date: Optional[datetime] = None,
        language: str = "en",
        sort_by: str = "relevancy",
        page_size: int = 20
    ) -> List[NewsArticle]:
        """
        Search for news articles.

        Args:
            query: Search query (company name, ticker, etc.).
            from_date: Start date for search.
            to_date: End date for search.
            language: Language code.
            sort_by: Sort order (relevancy, popularity, publishedAt).
            page_size: Number of results.

        Returns:
            List of NewsArticle objects.
        """
        params = {
            'q': query,
            'language': language,
            'sortBy': sort_by,
            'pageSize': min(page_size, 100)
        }

        if from_date:
            params['from'] = from_date.strftime('%Y-%m-%d')
        if to_date:
            params['to'] = to_date.strftime('%Y-%m-%d')

        data = self._make_request('everything', params)
        if not data or 'articles' not in data:
            return []

        articles = []
        for article in data['articles']:
            try:
                published = None
                if article.get('publishedAt'):
                    published = datetime.fromisoformat(
                        article['publishedAt'].replace('Z', '+00:00')
                    )

                articles.append(NewsArticle(
                    title=article.get('title', ''),
                    content=article.get('content'),
                    summary=article.get('description'),
                    url=article.get('url', ''),
                    source=article.get('source', {}).get('name', 'Unknown'),
                    published_date=published,
                    author=article.get('author'),
                    company_ticker=None,
                    metadata={
                        'source_id': article.get('source', {}).get('id'),
                        'image_url': article.get('urlToImage')
                    }
                ))
            except Exception as e:
                logger.warning(f"Error parsing article: {e}")
                continue

        return articles

    def get_top_headlines(
        self,
        category: str = "business",
        country: str = "us",
        page_size: int = 20
    ) -> List[NewsArticle]:
        """
        Get top headlines.

        Args:
            category: News category (business, technology, etc.).
            country: Country code.
            page_size: Number of results.

        Returns:
            List of NewsArticle objects.
        """
        params = {
            'category': category,
            'country': country,
            'pageSize': min(page_size, 100)
        }

        data = self._make_request('top-headlines', params)
        if not data or 'articles' not in data:
            return []

        articles = []
        for article in data['articles']:
            try:
                published = None
                if article.get('publishedAt'):
                    published = datetime.fromisoformat(
                        article['publishedAt'].replace('Z', '+00:00')
                    )

                articles.append(NewsArticle(
                    title=article.get('title', ''),
                    content=article.get('content'),
                    summary=article.get('description'),
                    url=article.get('url', ''),
                    source=article.get('source', {}).get('name', 'Unknown'),
                    published_date=published,
                    author=article.get('author'),
                    company_ticker=None,
                    categories=[category]
                ))
            except Exception as e:
                logger.warning(f"Error parsing headline: {e}")
                continue

        return articles


class RSSFeedCollector:
    """
    Collector for news from RSS feeds.

    Supports major financial news RSS feeds.
    """

    # Common financial news RSS feeds
    DEFAULT_FEEDS = {
        'yahoo_finance': 'https://finance.yahoo.com/rss/',
        'reuters_business': 'https://feeds.reuters.com/reuters/businessNews',
        'cnbc': 'https://www.cnbc.com/id/100003114/device/rss/rss.html',
        'marketwatch': 'https://feeds.marketwatch.com/marketwatch/topstories',
        'seeking_alpha': 'https://seekingalpha.com/feed.xml'
    }

    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'CompanyAnalyzer/1.0'
        })
        self.rate_limiter = RateLimiter(max_calls=60, period=60)

    def _fetch_feed(self, url: str) -> Optional[str]:
        """Fetch RSS feed content."""
        self.rate_limiter.wait_if_needed()
        try:
            response = self.session.get(url, timeout=30)
            response.raise_for_status()
            return response.text
        except Exception as e:
            logger.error(f"Failed to fetch RSS feed {url}: {e}")
            return None

    def parse_rss_feed(
        self,
        feed_url: str,
        feed_name: str = "Unknown"
    ) -> List[NewsArticle]:
        """
        Parse an RSS feed.

        Args:
            feed_url: URL of the RSS feed.
            feed_name: Name of the feed source.

        Returns:
            List of NewsArticle objects.
        """
        content = self._fetch_feed(feed_url)
        if not content:
            return []

        articles = []

        try:
            # Try parsing as RSS 2.0
            root = ET.fromstring(content)

            # Handle different RSS formats
            items = root.findall('.//item')
            if not items:
                items = root.findall('.//{http://www.w3.org/2005/Atom}entry')

            for item in items:
                try:
                    # RSS 2.0 format
                    title = self._get_text(item, 'title')
                    link = self._get_text(item, 'link')
                    description = self._get_text(item, 'description')
                    pub_date_str = self._get_text(item, 'pubDate')
                    author = self._get_text(item, 'author') or self._get_text(item, 'dc:creator')
                    categories = [cat.text for cat in item.findall('category') if cat.text]

                    # Atom format fallback
                    if not title:
                        title = self._get_text(item, '{http://www.w3.org/2005/Atom}title')
                    if not link:
                        link_elem = item.find('{http://www.w3.org/2005/Atom}link')
                        if link_elem is not None:
                            link = link_elem.get('href', '')
                    if not description:
                        description = self._get_text(item, '{http://www.w3.org/2005/Atom}summary')
                    if not pub_date_str:
                        pub_date_str = self._get_text(item, '{http://www.w3.org/2005/Atom}published')

                    # Parse date
                    published = self._parse_date(pub_date_str)

                    if title and link:
                        articles.append(NewsArticle(
                            title=clean_text(title),
                            content=None,
                            summary=clean_text(description) if description else None,
                            url=link,
                            source=feed_name,
                            published_date=published,
                            author=author,
                            company_ticker=None,
                            categories=categories
                        ))

                except Exception as e:
                    logger.debug(f"Error parsing RSS item: {e}")
                    continue

        except ET.ParseError as e:
            logger.error(f"Failed to parse RSS feed {feed_url}: {e}")
            return []

        return articles

    def _get_text(self, element: ET.Element, tag: str) -> Optional[str]:
        """Get text content of child element."""
        child = element.find(tag)
        if child is not None and child.text:
            return child.text.strip()
        return None

    def _parse_date(self, date_str: Optional[str]) -> Optional[datetime]:
        """Parse date string to datetime."""
        if not date_str:
            return None

        formats = [
            '%a, %d %b %Y %H:%M:%S %z',
            '%a, %d %b %Y %H:%M:%S %Z',
            '%Y-%m-%dT%H:%M:%SZ',
            '%Y-%m-%dT%H:%M:%S%z',
            '%Y-%m-%d %H:%M:%S',
            '%Y-%m-%d'
        ]

        for fmt in formats:
            try:
                return datetime.strptime(date_str.strip(), fmt)
            except ValueError:
                continue

        return None

    def collect_from_feeds(
        self,
        feeds: Optional[Dict[str, str]] = None
    ) -> List[NewsArticle]:
        """
        Collect news from multiple RSS feeds.

        Args:
            feeds: Dictionary of feed_name: feed_url.

        Returns:
            List of NewsArticle objects.
        """
        feeds = feeds or self.DEFAULT_FEEDS
        all_articles = []

        for feed_name, feed_url in feeds.items():
            try:
                articles = self.parse_rss_feed(feed_url, feed_name)
                all_articles.extend(articles)
                logger.debug(f"Collected {len(articles)} articles from {feed_name}")
            except Exception as e:
                logger.error(f"Error collecting from {feed_name}: {e}")

        return all_articles


class PressReleaseScraper:
    """
    Scraper for company press releases.

    Collects press releases from company websites and PR distribution services.
    """

    # Common PR newswire URLs
    PR_SOURCES = {
        'businesswire': 'https://www.businesswire.com/portal/site/home/news/',
        'prnewswire': 'https://www.prnewswire.com/news-releases/',
        'globenewswire': 'https://www.globenewswire.com/news-release/'
    }

    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
        self.rate_limiter = RateLimiter(max_calls=30, period=60)

    def _fetch_page(self, url: str) -> Optional[BeautifulSoup]:
        """Fetch and parse a web page."""
        self.rate_limiter.wait_if_needed()
        try:
            response = self.session.get(url, timeout=30)
            response.raise_for_status()
            return BeautifulSoup(response.content, 'html.parser')
        except Exception as e:
            logger.error(f"Failed to fetch page {url}: {e}")
            return None

    def search_company_releases(
        self,
        company_name: str,
        ticker: str,
        limit: int = 20
    ) -> List[NewsArticle]:
        """
        Search for company press releases.

        Args:
            company_name: Company name.
            ticker: Stock ticker.
            limit: Maximum number of releases.

        Returns:
            List of NewsArticle objects.
        """
        releases = []

        # Search BusinessWire
        try:
            bw_releases = self._search_businesswire(company_name, ticker, limit)
            releases.extend(bw_releases)
        except Exception as e:
            logger.warning(f"BusinessWire search failed: {e}")

        # Deduplicate
        seen_urls = set()
        unique_releases = []
        for release in releases:
            if release.url not in seen_urls:
                seen_urls.add(release.url)
                release.company_ticker = ticker
                unique_releases.append(release)

        return unique_releases[:limit]

    def _search_businesswire(
        self,
        company_name: str,
        ticker: str,
        limit: int
    ) -> List[NewsArticle]:
        """Search BusinessWire for press releases."""
        search_url = f"https://www.businesswire.com/portal/site/home/search/"
        params = {
            'searchTerm': f"{company_name} OR {ticker}",
            'searchType': 'news'
        }

        releases = []

        try:
            self.rate_limiter.wait_if_needed()
            response = self.session.get(search_url, params=params, timeout=30)

            if response.status_code == 200:
                soup = BeautifulSoup(response.content, 'html.parser')

                # Find press release links (structure may vary)
                for article in soup.find_all('article', limit=limit):
                    try:
                        title_elem = article.find('h3') or article.find('a')
                        if not title_elem:
                            continue

                        title = title_elem.get_text().strip()
                        link = title_elem.find('a')
                        url = link['href'] if link and link.get('href') else None

                        if url and not url.startswith('http'):
                            url = urljoin('https://www.businesswire.com', url)

                        date_elem = article.find('time') or article.find(class_='date')
                        date = None
                        if date_elem:
                            date_str = date_elem.get('datetime') or date_elem.get_text()
                            date = self._parse_date(date_str)

                        if title and url:
                            releases.append(NewsArticle(
                                title=title,
                                content=None,
                                summary=None,
                                url=url,
                                source='BusinessWire',
                                published_date=date,
                                author=None,
                                company_ticker=ticker,
                                categories=['press_release']
                            ))
                    except Exception:
                        continue

        except Exception as e:
            logger.error(f"BusinessWire search error: {e}")

        return releases

    def _parse_date(self, date_str: Optional[str]) -> Optional[datetime]:
        """Parse date string."""
        if not date_str:
            return None

        formats = [
            '%Y-%m-%dT%H:%M:%S',
            '%B %d, %Y',
            '%b %d, %Y',
            '%Y-%m-%d'
        ]

        for fmt in formats:
            try:
                return datetime.strptime(date_str.strip(), fmt)
            except ValueError:
                continue

        return None

    def scrape_company_newsroom(
        self,
        newsroom_url: str,
        ticker: str,
        limit: int = 20
    ) -> List[NewsArticle]:
        """
        Scrape press releases from company newsroom.

        Args:
            newsroom_url: URL to company newsroom page.
            ticker: Company ticker.
            limit: Maximum number of releases.

        Returns:
            List of NewsArticle objects.
        """
        soup = self._fetch_page(newsroom_url)
        if not soup:
            return []

        releases = []

        # Try to find press release links (generic patterns)
        article_selectors = [
            'article', '.news-item', '.press-release',
            '.newsroom-item', '[class*="release"]', '[class*="news"]'
        ]

        for selector in article_selectors:
            items = soup.select(selector)[:limit]
            if items:
                for item in items:
                    try:
                        link = item.find('a')
                        if not link:
                            continue

                        title = link.get_text().strip()
                        url = link.get('href', '')

                        if url and not url.startswith('http'):
                            url = urljoin(newsroom_url, url)

                        if title and url and len(title) > 10:
                            releases.append(NewsArticle(
                                title=title,
                                content=None,
                                summary=None,
                                url=url,
                                source=urlparse(newsroom_url).netloc,
                                published_date=None,
                                author=None,
                                company_ticker=ticker,
                                categories=['press_release']
                            ))
                    except Exception:
                        continue

                break  # Found items with this selector

        return releases[:limit]


class NewsCollector:
    """
    Unified news collector that combines multiple sources.

    Example:
        >>> collector = NewsCollector()
        >>> news = collector.collect_company_news("AAPL", "Apple Inc.", days=30)
    """

    # Keywords for filtering relevant news
    RELEVANCE_KEYWORDS = {
        'high': [
            'acqui', 'merger', 'acquisition', 'buyout',
            'earnings', 'revenue', 'profit', 'loss',
            'ceo', 'executive', 'leadership',
            'lawsuit', 'settlement', 'regulatory',
            'ipo', 'stock', 'shares', 'dividend'
        ],
        'medium': [
            'partnership', 'deal', 'contract',
            'expansion', 'launch', 'product',
            'market', 'growth', 'strategy',
            'competition', 'industry'
        ],
        'low': [
            'analyst', 'rating', 'outlook',
            'report', 'data', 'trend'
        ]
    }

    def __init__(self):
        self.news_api = NewsAPICollector() if config.api.news_api_key else None
        self.rss_collector = RSSFeedCollector()
        self.pr_scraper = PressReleaseScraper()
        self.seen_hashes: Set[str] = set()

    def collect_company_news(
        self,
        ticker: str,
        company_name: str,
        days: int = 30,
        limit: int = 50
    ) -> List[NewsArticle]:
        """
        Collect news articles for a company.

        Args:
            ticker: Stock ticker symbol.
            company_name: Company name.
            days: Number of days to look back.
            limit: Maximum number of articles.

        Returns:
            List of NewsArticle objects.
        """
        all_articles = []
        from_date = datetime.now() - timedelta(days=days)

        # Collect from News API
        if self.news_api:
            try:
                api_articles = self.news_api.search_news(
                    query=f'"{company_name}" OR {ticker}',
                    from_date=from_date,
                    page_size=min(limit, 50)
                )
                for article in api_articles:
                    article.company_ticker = ticker
                all_articles.extend(api_articles)
                logger.info(f"Collected {len(api_articles)} articles from News API for {ticker}")
            except Exception as e:
                logger.warning(f"News API collection failed: {e}")

        # Collect from RSS feeds
        try:
            rss_articles = self.rss_collector.collect_from_feeds()
            # Filter for company mentions
            relevant = self._filter_by_company(rss_articles, ticker, company_name)
            for article in relevant:
                article.company_ticker = ticker
            all_articles.extend(relevant)
            logger.info(f"Collected {len(relevant)} relevant RSS articles for {ticker}")
        except Exception as e:
            logger.warning(f"RSS collection failed: {e}")

        # Collect press releases
        try:
            pr_articles = self.pr_scraper.search_company_releases(
                company_name, ticker, limit=20
            )
            all_articles.extend(pr_articles)
            logger.info(f"Collected {len(pr_articles)} press releases for {ticker}")
        except Exception as e:
            logger.warning(f"PR collection failed: {e}")

        # Deduplicate
        unique_articles = self._deduplicate(all_articles)

        # Score relevance
        for article in unique_articles:
            article.relevance_score = self._calculate_relevance(article, ticker, company_name)

        # Sort by relevance and date
        unique_articles.sort(
            key=lambda x: (x.relevance_score or 0, x.published_date or datetime.min),
            reverse=True
        )

        return unique_articles[:limit]

    def collect_sector_news(
        self,
        sector: str,
        days: int = 7,
        limit: int = 30
    ) -> List[NewsArticle]:
        """
        Collect news for a sector.

        Args:
            sector: Sector name (e.g., "Technology", "Healthcare").
            days: Number of days to look back.
            limit: Maximum number of articles.

        Returns:
            List of NewsArticle objects.
        """
        all_articles = []
        from_date = datetime.now() - timedelta(days=days)

        # Collect from News API
        if self.news_api:
            try:
                api_articles = self.news_api.search_news(
                    query=f'{sector} industry sector',
                    from_date=from_date,
                    page_size=min(limit, 50)
                )
                all_articles.extend(api_articles)
            except Exception as e:
                logger.warning(f"News API sector search failed: {e}")

        # Collect from RSS feeds
        try:
            rss_articles = self.rss_collector.collect_from_feeds()
            # Filter for sector mentions
            sector_lower = sector.lower()
            relevant = [
                a for a in rss_articles
                if sector_lower in (a.title or '').lower()
                or sector_lower in (a.summary or '').lower()
            ]
            all_articles.extend(relevant)
        except Exception as e:
            logger.warning(f"RSS sector collection failed: {e}")

        # Deduplicate
        unique_articles = self._deduplicate(all_articles)

        return unique_articles[:limit]

    def _filter_by_company(
        self,
        articles: List[NewsArticle],
        ticker: str,
        company_name: str
    ) -> List[NewsArticle]:
        """Filter articles that mention the company."""
        relevant = []
        ticker_lower = ticker.lower()
        # Use first word of company name for matching
        company_words = company_name.lower().split()[:2]

        for article in articles:
            text = f"{article.title or ''} {article.summary or ''}".lower()

            # Check for ticker or company name
            if ticker_lower in text:
                relevant.append(article)
            elif any(word in text for word in company_words if len(word) > 3):
                relevant.append(article)

        return relevant

    def _deduplicate(self, articles: List[NewsArticle]) -> List[NewsArticle]:
        """Remove duplicate articles."""
        unique = []

        for article in articles:
            if article.content_hash not in self.seen_hashes:
                self.seen_hashes.add(article.content_hash)
                unique.append(article)

        return unique

    def _calculate_relevance(
        self,
        article: NewsArticle,
        ticker: str,
        company_name: str
    ) -> float:
        """Calculate relevance score for an article."""
        score = 0.0
        text = f"{article.title or ''} {article.summary or ''}".lower()

        # Check for company mentions
        if ticker.lower() in text:
            score += 1.0
        if company_name.lower() in text:
            score += 0.5

        # Check for relevant keywords
        for weight, keywords in [('high', 1.0), ('medium', 0.5), ('low', 0.25)]:
            for keyword in self.RELEVANCE_KEYWORDS.get(weight, []):
                if keyword in text:
                    score += {'high': 1.0, 'medium': 0.5, 'low': 0.25}[weight]

        # Boost press releases
        if 'press_release' in article.categories:
            score *= 1.5

        # Recency boost
        if article.published_date:
            days_old = (datetime.now() - article.published_date.replace(tzinfo=None)).days
            if days_old < 1:
                score *= 1.5
            elif days_old < 7:
                score *= 1.2

        return min(score, 10.0)  # Cap at 10

    def categorize_news(
        self,
        articles: List[NewsArticle]
    ) -> Dict[str, List[NewsArticle]]:
        """
        Categorize news articles by topic.

        Args:
            articles: List of articles to categorize.

        Returns:
            Dictionary of category -> articles.
        """
        categories = {
            'earnings': [],
            'mergers_acquisitions': [],
            'leadership': [],
            'products': [],
            'regulatory': [],
            'market': [],
            'other': []
        }

        category_keywords = {
            'earnings': ['earnings', 'revenue', 'profit', 'loss', 'quarterly', 'annual report', 'guidance'],
            'mergers_acquisitions': ['acquire', 'merger', 'acquisition', 'buyout', 'deal', 'takeover'],
            'leadership': ['ceo', 'cfo', 'executive', 'appoint', 'resign', 'board'],
            'products': ['launch', 'product', 'release', 'unveil', 'announce', 'introduce'],
            'regulatory': ['sec', 'fda', 'regulatory', 'compliance', 'lawsuit', 'investigation', 'settlement'],
            'market': ['stock', 'shares', 'price', 'market', 'analyst', 'rating', 'upgrade', 'downgrade']
        }

        for article in articles:
            text = f"{article.title or ''} {article.summary or ''}".lower()
            categorized = False

            for category, keywords in category_keywords.items():
                if any(kw in text for kw in keywords):
                    categories[category].append(article)
                    if category not in article.categories:
                        article.categories.append(category)
                    categorized = True
                    break

            if not categorized:
                categories['other'].append(article)

        return categories
