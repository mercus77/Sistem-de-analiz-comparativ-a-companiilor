"""
Financial API Integration Module

This module provides integration with various financial data APIs
to collect company financial data, metrics, and market information.
"""

from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass
import time

import requests
from loguru import logger

try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False
    logger.warning("yfinance not available. Install with: pip install yfinance")

from ..utils.config import config
from ..utils.helpers import retry_with_backoff, RateLimiter, safe_divide


@dataclass
class FinancialData:
    """Container for financial data."""

    ticker: str
    period: str
    period_end_date: Optional[datetime]
    fiscal_year: Optional[int]
    fiscal_quarter: Optional[int]

    # Income Statement
    revenue: Optional[float] = None
    cost_of_revenue: Optional[float] = None
    gross_profit: Optional[float] = None
    operating_income: Optional[float] = None
    ebitda: Optional[float] = None
    net_income: Optional[float] = None
    eps: Optional[float] = None

    # Balance Sheet
    total_assets: Optional[float] = None
    total_liabilities: Optional[float] = None
    total_equity: Optional[float] = None
    cash_and_equivalents: Optional[float] = None
    total_debt: Optional[float] = None

    # Cash Flow
    operating_cash_flow: Optional[float] = None
    capital_expenditure: Optional[float] = None
    free_cash_flow: Optional[float] = None

    # Ratios
    gross_margin: Optional[float] = None
    operating_margin: Optional[float] = None
    ebitda_margin: Optional[float] = None
    net_margin: Optional[float] = None
    roe: Optional[float] = None
    roa: Optional[float] = None
    roic: Optional[float] = None
    current_ratio: Optional[float] = None
    debt_to_equity: Optional[float] = None

    # Valuation
    market_cap: Optional[float] = None
    enterprise_value: Optional[float] = None
    pe_ratio: Optional[float] = None
    ps_ratio: Optional[float] = None
    pb_ratio: Optional[float] = None
    ev_to_ebitda: Optional[float] = None

    source: str = "unknown"

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {k: v for k, v in self.__dict__.items() if v is not None}

    def get_metrics(self) -> Dict[str, float]:
        """Get all numeric metrics as dictionary."""
        exclude = {'ticker', 'period', 'period_end_date', 'fiscal_year',
                   'fiscal_quarter', 'source'}
        return {
            k: v for k, v in self.__dict__.items()
            if k not in exclude and v is not None and isinstance(v, (int, float))
        }


@dataclass
class CompanyInfo:
    """Container for company information."""

    ticker: str
    name: str
    sector: Optional[str] = None
    industry: Optional[str] = None
    market_cap: Optional[float] = None
    exchange: Optional[str] = None
    country: Optional[str] = None
    website: Optional[str] = None
    description: Optional[str] = None
    employees: Optional[int] = None
    ceo: Optional[str] = None
    headquarters: Optional[str] = None
    founded_year: Optional[int] = None
    fiscal_year_end: Optional[int] = None  # Month number

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {k: v for k, v in self.__dict__.items() if v is not None}


class FinancialAPIBase(ABC):
    """Abstract base class for financial APIs."""

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key
        self.rate_limiter = RateLimiter(
            max_calls=config.api.requests_per_minute,
            period=60
        )

    @abstractmethod
    def get_company_info(self, ticker: str) -> Optional[CompanyInfo]:
        """Get company information."""
        pass

    @abstractmethod
    def get_income_statement(
        self,
        ticker: str,
        period: str = "annual",
        limit: int = 5
    ) -> List[Dict[str, Any]]:
        """Get income statement data."""
        pass

    @abstractmethod
    def get_balance_sheet(
        self,
        ticker: str,
        period: str = "annual",
        limit: int = 5
    ) -> List[Dict[str, Any]]:
        """Get balance sheet data."""
        pass

    @abstractmethod
    def get_cash_flow(
        self,
        ticker: str,
        period: str = "annual",
        limit: int = 5
    ) -> List[Dict[str, Any]]:
        """Get cash flow statement data."""
        pass

    @abstractmethod
    def get_key_ratios(self, ticker: str) -> Dict[str, float]:
        """Get key financial ratios."""
        pass


class YFinanceAPI(FinancialAPIBase):
    """
    Yahoo Finance API integration using yfinance library.

    This is a free data source with good coverage for US and international stocks.
    """

    def __init__(self):
        super().__init__()
        if not YFINANCE_AVAILABLE:
            raise ImportError("yfinance is not installed. Install with: pip install yfinance")

    def _get_ticker(self, ticker: str) -> Any:
        """Get yfinance ticker object."""
        self.rate_limiter.wait_if_needed()
        return yf.Ticker(ticker)

    @retry_with_backoff(max_retries=3, base_delay=1.0)
    def get_company_info(self, ticker: str) -> Optional[CompanyInfo]:
        """
        Get company information from Yahoo Finance.

        Args:
            ticker: Stock ticker symbol.

        Returns:
            CompanyInfo object or None if not found.
        """
        try:
            stock = self._get_ticker(ticker)
            info = stock.info

            if not info or 'symbol' not in info:
                logger.warning(f"No info found for {ticker}")
                return None

            return CompanyInfo(
                ticker=ticker.upper(),
                name=info.get('longName') or info.get('shortName', ticker),
                sector=info.get('sector'),
                industry=info.get('industry'),
                market_cap=info.get('marketCap'),
                exchange=info.get('exchange'),
                country=info.get('country'),
                website=info.get('website'),
                description=info.get('longBusinessSummary'),
                employees=info.get('fullTimeEmployees'),
                ceo=None,  # Not directly available
                headquarters=f"{info.get('city', '')}, {info.get('state', '')}, {info.get('country', '')}".strip(', '),
                fiscal_year_end=None
            )
        except Exception as e:
            logger.error(f"Error fetching company info for {ticker}: {e}")
            return None

    @retry_with_backoff(max_retries=3, base_delay=1.0)
    def get_income_statement(
        self,
        ticker: str,
        period: str = "annual",
        limit: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Get income statement data.

        Args:
            ticker: Stock ticker symbol.
            period: 'annual' or 'quarterly'.
            limit: Number of periods to retrieve.

        Returns:
            List of income statement dictionaries.
        """
        try:
            stock = self._get_ticker(ticker)

            if period == "annual":
                df = stock.financials
            else:
                df = stock.quarterly_financials

            if df is None or df.empty:
                return []

            # Transpose and convert to list of dicts
            df = df.T.head(limit)
            results = []

            for date, row in df.iterrows():
                data = {
                    'period_end_date': date.to_pydatetime() if hasattr(date, 'to_pydatetime') else date,
                    'revenue': row.get('Total Revenue'),
                    'cost_of_revenue': row.get('Cost Of Revenue'),
                    'gross_profit': row.get('Gross Profit'),
                    'operating_income': row.get('Operating Income'),
                    'ebitda': row.get('EBITDA'),
                    'net_income': row.get('Net Income'),
                    'research_development': row.get('Research Development'),
                    'selling_general_admin': row.get('Selling General Administrative')
                }
                results.append({k: v for k, v in data.items() if v is not None})

            return results

        except Exception as e:
            logger.error(f"Error fetching income statement for {ticker}: {e}")
            return []

    @retry_with_backoff(max_retries=3, base_delay=1.0)
    def get_balance_sheet(
        self,
        ticker: str,
        period: str = "annual",
        limit: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Get balance sheet data.

        Args:
            ticker: Stock ticker symbol.
            period: 'annual' or 'quarterly'.
            limit: Number of periods to retrieve.

        Returns:
            List of balance sheet dictionaries.
        """
        try:
            stock = self._get_ticker(ticker)

            if period == "annual":
                df = stock.balance_sheet
            else:
                df = stock.quarterly_balance_sheet

            if df is None or df.empty:
                return []

            df = df.T.head(limit)
            results = []

            for date, row in df.iterrows():
                data = {
                    'period_end_date': date.to_pydatetime() if hasattr(date, 'to_pydatetime') else date,
                    'total_assets': row.get('Total Assets'),
                    'total_liabilities': row.get('Total Liabilities Net Minority Interest') or row.get('Total Liab'),
                    'total_equity': row.get('Total Stockholder Equity') or row.get('Stockholders Equity'),
                    'cash_and_equivalents': row.get('Cash And Cash Equivalents') or row.get('Cash'),
                    'total_debt': row.get('Total Debt') or row.get('Long Term Debt'),
                    'current_assets': row.get('Total Current Assets'),
                    'current_liabilities': row.get('Total Current Liabilities'),
                    'inventory': row.get('Inventory'),
                    'accounts_receivable': row.get('Net Receivables')
                }
                results.append({k: v for k, v in data.items() if v is not None})

            return results

        except Exception as e:
            logger.error(f"Error fetching balance sheet for {ticker}: {e}")
            return []

    @retry_with_backoff(max_retries=3, base_delay=1.0)
    def get_cash_flow(
        self,
        ticker: str,
        period: str = "annual",
        limit: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Get cash flow statement data.

        Args:
            ticker: Stock ticker symbol.
            period: 'annual' or 'quarterly'.
            limit: Number of periods to retrieve.

        Returns:
            List of cash flow dictionaries.
        """
        try:
            stock = self._get_ticker(ticker)

            if period == "annual":
                df = stock.cashflow
            else:
                df = stock.quarterly_cashflow

            if df is None or df.empty:
                return []

            df = df.T.head(limit)
            results = []

            for date, row in df.iterrows():
                operating_cf = row.get('Total Cash From Operating Activities') or row.get('Operating Cash Flow')
                capex = row.get('Capital Expenditures') or row.get('Capital Expenditure')

                # Make capex negative if it's positive (it's typically an outflow)
                if capex and capex > 0:
                    capex = -capex

                data = {
                    'period_end_date': date.to_pydatetime() if hasattr(date, 'to_pydatetime') else date,
                    'operating_cash_flow': operating_cf,
                    'capital_expenditure': capex,
                    'free_cash_flow': (operating_cf or 0) + (capex or 0) if operating_cf else None,
                    'dividends_paid': row.get('Dividends Paid'),
                    'stock_repurchase': row.get('Repurchase Of Stock'),
                    'debt_repayment': row.get('Repayment Of Debt')
                }
                results.append({k: v for k, v in data.items() if v is not None})

            return results

        except Exception as e:
            logger.error(f"Error fetching cash flow for {ticker}: {e}")
            return []

    @retry_with_backoff(max_retries=3, base_delay=1.0)
    def get_key_ratios(self, ticker: str) -> Dict[str, float]:
        """
        Get key financial ratios.

        Args:
            ticker: Stock ticker symbol.

        Returns:
            Dictionary of ratio names to values.
        """
        try:
            stock = self._get_ticker(ticker)
            info = stock.info

            ratios = {
                'pe_ratio': info.get('trailingPE'),
                'forward_pe': info.get('forwardPE'),
                'peg_ratio': info.get('pegRatio'),
                'ps_ratio': info.get('priceToSalesTrailing12Months'),
                'pb_ratio': info.get('priceToBook'),
                'ev_to_ebitda': info.get('enterpriseToEbitda'),
                'ev_to_revenue': info.get('enterpriseToRevenue'),
                'profit_margin': info.get('profitMargins'),
                'operating_margin': info.get('operatingMargins'),
                'gross_margin': info.get('grossMargins'),
                'roe': info.get('returnOnEquity'),
                'roa': info.get('returnOnAssets'),
                'debt_to_equity': info.get('debtToEquity'),
                'current_ratio': info.get('currentRatio'),
                'quick_ratio': info.get('quickRatio'),
                'revenue_growth': info.get('revenueGrowth'),
                'earnings_growth': info.get('earningsGrowth'),
                'dividend_yield': info.get('dividendYield'),
                'payout_ratio': info.get('payoutRatio'),
                'beta': info.get('beta'),
                'shares_outstanding': info.get('sharesOutstanding'),
                'market_cap': info.get('marketCap'),
                'enterprise_value': info.get('enterpriseValue')
            }

            return {k: v for k, v in ratios.items() if v is not None}

        except Exception as e:
            logger.error(f"Error fetching ratios for {ticker}: {e}")
            return {}

    def get_historical_prices(
        self,
        ticker: str,
        period: str = "5y",
        interval: str = "1d"
    ) -> Optional[Any]:
        """
        Get historical price data.

        Args:
            ticker: Stock ticker symbol.
            period: Time period (1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, 10y, ytd, max).
            interval: Data interval (1m, 2m, 5m, 15m, 30m, 60m, 90m, 1h, 1d, 5d, 1wk, 1mo, 3mo).

        Returns:
            DataFrame of historical prices.
        """
        try:
            stock = self._get_ticker(ticker)
            return stock.history(period=period, interval=interval)
        except Exception as e:
            logger.error(f"Error fetching historical prices for {ticker}: {e}")
            return None


class AlphaVantageAPI(FinancialAPIBase):
    """
    Alpha Vantage API integration.

    Provides fundamental data, technical indicators, and time series data.
    Free tier has 5 API calls per minute and 500 per day.
    """

    BASE_URL = "https://www.alphavantage.co/query"

    def __init__(self, api_key: Optional[str] = None):
        super().__init__(api_key or config.api.alpha_vantage_key)
        if not self.api_key:
            logger.warning("Alpha Vantage API key not configured")
        self.rate_limiter = RateLimiter(max_calls=5, period=60)

    def _make_request(self, params: Dict[str, str]) -> Optional[Dict]:
        """Make API request with rate limiting."""
        if not self.api_key:
            raise ValueError("Alpha Vantage API key not configured")

        params['apikey'] = self.api_key
        self.rate_limiter.wait_if_needed()

        try:
            response = requests.get(self.BASE_URL, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()

            if 'Error Message' in data:
                logger.error(f"Alpha Vantage error: {data['Error Message']}")
                return None
            if 'Note' in data:
                logger.warning(f"Alpha Vantage rate limit: {data['Note']}")
                return None

            return data
        except Exception as e:
            logger.error(f"Alpha Vantage request failed: {e}")
            return None

    @retry_with_backoff(max_retries=3, base_delay=2.0)
    def get_company_info(self, ticker: str) -> Optional[CompanyInfo]:
        """Get company overview from Alpha Vantage."""
        data = self._make_request({
            'function': 'OVERVIEW',
            'symbol': ticker
        })

        if not data or 'Symbol' not in data:
            return None

        # Parse fiscal year end month
        fiscal_month = None
        if 'FiscalYearEnd' in data:
            month_map = {
                'January': 1, 'February': 2, 'March': 3, 'April': 4,
                'May': 5, 'June': 6, 'July': 7, 'August': 8,
                'September': 9, 'October': 10, 'November': 11, 'December': 12
            }
            fiscal_month = month_map.get(data['FiscalYearEnd'])

        return CompanyInfo(
            ticker=data['Symbol'],
            name=data.get('Name', ticker),
            sector=data.get('Sector'),
            industry=data.get('Industry'),
            market_cap=float(data['MarketCapitalization']) if data.get('MarketCapitalization') else None,
            exchange=data.get('Exchange'),
            country=data.get('Country'),
            website=None,
            description=data.get('Description'),
            employees=int(data['FullTimeEmployees']) if data.get('FullTimeEmployees') else None,
            headquarters=data.get('Address'),
            fiscal_year_end=fiscal_month
        )

    @retry_with_backoff(max_retries=3, base_delay=2.0)
    def get_income_statement(
        self,
        ticker: str,
        period: str = "annual",
        limit: int = 5
    ) -> List[Dict[str, Any]]:
        """Get income statement from Alpha Vantage."""
        data = self._make_request({
            'function': 'INCOME_STATEMENT',
            'symbol': ticker
        })

        if not data:
            return []

        reports = data.get('annualReports' if period == 'annual' else 'quarterlyReports', [])
        results = []

        for report in reports[:limit]:
            results.append({
                'period_end_date': datetime.strptime(report['fiscalDateEnding'], '%Y-%m-%d'),
                'revenue': float(report['totalRevenue']) if report.get('totalRevenue') != 'None' else None,
                'cost_of_revenue': float(report['costOfRevenue']) if report.get('costOfRevenue') != 'None' else None,
                'gross_profit': float(report['grossProfit']) if report.get('grossProfit') != 'None' else None,
                'operating_income': float(report['operatingIncome']) if report.get('operatingIncome') != 'None' else None,
                'ebitda': float(report['ebitda']) if report.get('ebitda') != 'None' else None,
                'net_income': float(report['netIncome']) if report.get('netIncome') != 'None' else None,
            })

        return results

    @retry_with_backoff(max_retries=3, base_delay=2.0)
    def get_balance_sheet(
        self,
        ticker: str,
        period: str = "annual",
        limit: int = 5
    ) -> List[Dict[str, Any]]:
        """Get balance sheet from Alpha Vantage."""
        data = self._make_request({
            'function': 'BALANCE_SHEET',
            'symbol': ticker
        })

        if not data:
            return []

        reports = data.get('annualReports' if period == 'annual' else 'quarterlyReports', [])
        results = []

        for report in reports[:limit]:
            results.append({
                'period_end_date': datetime.strptime(report['fiscalDateEnding'], '%Y-%m-%d'),
                'total_assets': float(report['totalAssets']) if report.get('totalAssets') != 'None' else None,
                'total_liabilities': float(report['totalLiabilities']) if report.get('totalLiabilities') != 'None' else None,
                'total_equity': float(report['totalShareholderEquity']) if report.get('totalShareholderEquity') != 'None' else None,
                'cash_and_equivalents': float(report['cashAndCashEquivalentsAtCarryingValue']) if report.get('cashAndCashEquivalentsAtCarryingValue') != 'None' else None,
                'total_debt': float(report['shortLongTermDebtTotal']) if report.get('shortLongTermDebtTotal') != 'None' else None,
            })

        return results

    @retry_with_backoff(max_retries=3, base_delay=2.0)
    def get_cash_flow(
        self,
        ticker: str,
        period: str = "annual",
        limit: int = 5
    ) -> List[Dict[str, Any]]:
        """Get cash flow statement from Alpha Vantage."""
        data = self._make_request({
            'function': 'CASH_FLOW',
            'symbol': ticker
        })

        if not data:
            return []

        reports = data.get('annualReports' if period == 'annual' else 'quarterlyReports', [])
        results = []

        for report in reports[:limit]:
            operating_cf = float(report['operatingCashflow']) if report.get('operatingCashflow') != 'None' else None
            capex = float(report['capitalExpenditures']) if report.get('capitalExpenditures') != 'None' else None

            results.append({
                'period_end_date': datetime.strptime(report['fiscalDateEnding'], '%Y-%m-%d'),
                'operating_cash_flow': operating_cf,
                'capital_expenditure': -abs(capex) if capex else None,
                'free_cash_flow': operating_cf - abs(capex) if operating_cf and capex else None,
            })

        return results

    def get_key_ratios(self, ticker: str) -> Dict[str, float]:
        """Get key ratios from company overview."""
        info = self.get_company_info(ticker)
        # Alpha Vantage includes some ratios in the overview
        # Additional calculation would need income/balance sheet data
        return {}


class FinancialModelingPrepAPI(FinancialAPIBase):
    """
    Financial Modeling Prep API integration.

    Provides comprehensive financial data with a generous free tier.
    """

    BASE_URL = "https://financialmodelingprep.com/api/v3"

    def __init__(self, api_key: Optional[str] = None):
        super().__init__(api_key or config.api.fmp_api_key)
        if not self.api_key:
            logger.warning("FMP API key not configured")

    def _make_request(self, endpoint: str, params: Optional[Dict] = None) -> Optional[Any]:
        """Make API request."""
        if not self.api_key:
            raise ValueError("FMP API key not configured")

        params = params or {}
        params['apikey'] = self.api_key
        self.rate_limiter.wait_if_needed()

        try:
            url = f"{self.BASE_URL}/{endpoint}"
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            logger.error(f"FMP request failed: {e}")
            return None

    @retry_with_backoff(max_retries=3, base_delay=1.0)
    def get_company_info(self, ticker: str) -> Optional[CompanyInfo]:
        """Get company profile from FMP."""
        data = self._make_request(f"profile/{ticker}")

        if not data or not isinstance(data, list) or len(data) == 0:
            return None

        profile = data[0]

        return CompanyInfo(
            ticker=profile.get('symbol', ticker),
            name=profile.get('companyName', ticker),
            sector=profile.get('sector'),
            industry=profile.get('industry'),
            market_cap=profile.get('mktCap'),
            exchange=profile.get('exchangeShortName'),
            country=profile.get('country'),
            website=profile.get('website'),
            description=profile.get('description'),
            employees=profile.get('fullTimeEmployees'),
            ceo=profile.get('ceo'),
            headquarters=f"{profile.get('city', '')}, {profile.get('state', '')}, {profile.get('country', '')}".strip(', ')
        )

    @retry_with_backoff(max_retries=3, base_delay=1.0)
    def get_income_statement(
        self,
        ticker: str,
        period: str = "annual",
        limit: int = 5
    ) -> List[Dict[str, Any]]:
        """Get income statement from FMP."""
        endpoint = f"income-statement/{ticker}"
        params = {'limit': limit}
        if period == 'quarterly':
            params['period'] = 'quarter'

        data = self._make_request(endpoint, params)

        if not data or not isinstance(data, list):
            return []

        results = []
        for report in data:
            results.append({
                'period_end_date': datetime.strptime(report['date'], '%Y-%m-%d'),
                'revenue': report.get('revenue'),
                'cost_of_revenue': report.get('costOfRevenue'),
                'gross_profit': report.get('grossProfit'),
                'operating_income': report.get('operatingIncome'),
                'ebitda': report.get('ebitda'),
                'net_income': report.get('netIncome'),
                'eps': report.get('eps'),
            })

        return results

    @retry_with_backoff(max_retries=3, base_delay=1.0)
    def get_balance_sheet(
        self,
        ticker: str,
        period: str = "annual",
        limit: int = 5
    ) -> List[Dict[str, Any]]:
        """Get balance sheet from FMP."""
        endpoint = f"balance-sheet-statement/{ticker}"
        params = {'limit': limit}
        if period == 'quarterly':
            params['period'] = 'quarter'

        data = self._make_request(endpoint, params)

        if not data or not isinstance(data, list):
            return []

        results = []
        for report in data:
            results.append({
                'period_end_date': datetime.strptime(report['date'], '%Y-%m-%d'),
                'total_assets': report.get('totalAssets'),
                'total_liabilities': report.get('totalLiabilities'),
                'total_equity': report.get('totalStockholdersEquity'),
                'cash_and_equivalents': report.get('cashAndCashEquivalents'),
                'total_debt': report.get('totalDebt'),
            })

        return results

    @retry_with_backoff(max_retries=3, base_delay=1.0)
    def get_cash_flow(
        self,
        ticker: str,
        period: str = "annual",
        limit: int = 5
    ) -> List[Dict[str, Any]]:
        """Get cash flow statement from FMP."""
        endpoint = f"cash-flow-statement/{ticker}"
        params = {'limit': limit}
        if period == 'quarterly':
            params['period'] = 'quarter'

        data = self._make_request(endpoint, params)

        if not data or not isinstance(data, list):
            return []

        results = []
        for report in data:
            operating_cf = report.get('operatingCashFlow')
            capex = report.get('capitalExpenditure')

            results.append({
                'period_end_date': datetime.strptime(report['date'], '%Y-%m-%d'),
                'operating_cash_flow': operating_cf,
                'capital_expenditure': capex,
                'free_cash_flow': report.get('freeCashFlow'),
            })

        return results

    @retry_with_backoff(max_retries=3, base_delay=1.0)
    def get_key_ratios(self, ticker: str) -> Dict[str, float]:
        """Get key ratios from FMP."""
        data = self._make_request(f"ratios-ttm/{ticker}")

        if not data or not isinstance(data, list) or len(data) == 0:
            return {}

        ratios = data[0]
        return {k: v for k, v in ratios.items() if isinstance(v, (int, float)) and v is not None}


class FinancialDataCollector:
    """
    Unified financial data collector that uses multiple APIs.

    Automatically falls back between APIs based on availability and rate limits.

    Example:
        >>> collector = FinancialDataCollector()
        >>> info = collector.get_company_info("AAPL")
        >>> financials = collector.get_full_financials("AAPL", years=3)
    """

    def __init__(self, preferred_api: str = "yfinance"):
        """
        Initialize the collector.

        Args:
            preferred_api: Preferred API ('yfinance', 'alpha_vantage', 'fmp').
        """
        self.apis: Dict[str, FinancialAPIBase] = {}
        self.preferred_api = preferred_api

        # Initialize available APIs
        if YFINANCE_AVAILABLE:
            try:
                self.apis['yfinance'] = YFinanceAPI()
            except Exception as e:
                logger.warning(f"Failed to initialize yfinance: {e}")

        if config.api.alpha_vantage_key:
            try:
                self.apis['alpha_vantage'] = AlphaVantageAPI()
            except Exception as e:
                logger.warning(f"Failed to initialize Alpha Vantage: {e}")

        if config.api.fmp_api_key:
            try:
                self.apis['fmp'] = FinancialModelingPrepAPI()
            except Exception as e:
                logger.warning(f"Failed to initialize FMP: {e}")

        if not self.apis:
            logger.warning("No financial APIs available")

    def _get_api(self, api_name: Optional[str] = None) -> Optional[FinancialAPIBase]:
        """Get API instance."""
        if api_name and api_name in self.apis:
            return self.apis[api_name]
        if self.preferred_api in self.apis:
            return self.apis[self.preferred_api]
        if self.apis:
            return next(iter(self.apis.values()))
        return None

    def get_company_info(
        self,
        ticker: str,
        api: Optional[str] = None
    ) -> Optional[CompanyInfo]:
        """
        Get company information.

        Args:
            ticker: Stock ticker symbol.
            api: Specific API to use.

        Returns:
            CompanyInfo or None.
        """
        api_instance = self._get_api(api)
        if not api_instance:
            logger.error("No API available")
            return None

        return api_instance.get_company_info(ticker)

    def get_full_financials(
        self,
        ticker: str,
        years: int = 3,
        include_quarterly: bool = False,
        api: Optional[str] = None
    ) -> List[FinancialData]:
        """
        Get comprehensive financial data for a company.

        Args:
            ticker: Stock ticker symbol.
            years: Number of years of data.
            include_quarterly: Include quarterly data.
            api: Specific API to use.

        Returns:
            List of FinancialData objects.
        """
        api_instance = self._get_api(api)
        if not api_instance:
            logger.error("No API available")
            return []

        api_name = type(api_instance).__name__
        results = []

        # Get annual data
        income = api_instance.get_income_statement(ticker, period="annual", limit=years)
        balance = api_instance.get_balance_sheet(ticker, period="annual", limit=years)
        cash_flow = api_instance.get_cash_flow(ticker, period="annual", limit=years)
        ratios = api_instance.get_key_ratios(ticker)

        # Combine data by period
        for i_data in income:
            period_date = i_data.get('period_end_date')
            if not period_date:
                continue

            # Find matching balance sheet and cash flow
            b_data = next(
                (b for b in balance if b.get('period_end_date') == period_date),
                {}
            )
            c_data = next(
                (c for c in cash_flow if c.get('period_end_date') == period_date),
                {}
            )

            fiscal_year = period_date.year if isinstance(period_date, datetime) else None

            # Calculate margins
            revenue = i_data.get('revenue')
            gross_margin = safe_divide(i_data.get('gross_profit'), revenue) if revenue else None
            operating_margin = safe_divide(i_data.get('operating_income'), revenue) if revenue else None
            ebitda_margin = safe_divide(i_data.get('ebitda'), revenue) if revenue else None
            net_margin = safe_divide(i_data.get('net_income'), revenue) if revenue else None

            # Calculate ROE, ROA
            equity = b_data.get('total_equity')
            assets = b_data.get('total_assets')
            net_income = i_data.get('net_income')
            roe = safe_divide(net_income, equity) if equity else None
            roa = safe_divide(net_income, assets) if assets else None

            # Debt to equity
            debt = b_data.get('total_debt')
            d_to_e = safe_divide(debt, equity) if equity and debt else None

            fd = FinancialData(
                ticker=ticker,
                period=f"FY{fiscal_year}",
                period_end_date=period_date if isinstance(period_date, datetime) else None,
                fiscal_year=fiscal_year,
                fiscal_quarter=None,
                revenue=revenue,
                cost_of_revenue=i_data.get('cost_of_revenue'),
                gross_profit=i_data.get('gross_profit'),
                operating_income=i_data.get('operating_income'),
                ebitda=i_data.get('ebitda'),
                net_income=net_income,
                eps=i_data.get('eps'),
                total_assets=assets,
                total_liabilities=b_data.get('total_liabilities'),
                total_equity=equity,
                cash_and_equivalents=b_data.get('cash_and_equivalents'),
                total_debt=debt,
                operating_cash_flow=c_data.get('operating_cash_flow'),
                capital_expenditure=c_data.get('capital_expenditure'),
                free_cash_flow=c_data.get('free_cash_flow'),
                gross_margin=gross_margin,
                operating_margin=operating_margin,
                ebitda_margin=ebitda_margin,
                net_margin=net_margin,
                roe=roe,
                roa=roa,
                debt_to_equity=d_to_e,
                source=api_name
            )

            # Add ratios if available
            if ratios:
                fd.pe_ratio = ratios.get('pe_ratio') or ratios.get('peRatioTTM')
                fd.ps_ratio = ratios.get('ps_ratio') or ratios.get('priceToSalesRatioTTM')
                fd.pb_ratio = ratios.get('pb_ratio') or ratios.get('priceToBookRatioTTM')
                fd.market_cap = ratios.get('market_cap') or ratios.get('marketCap')
                fd.roic = ratios.get('roic') or ratios.get('returnOnCapitalEmployedTTM')

            results.append(fd)

        return results

    @property
    def available_apis(self) -> List[str]:
        """Get list of available API names."""
        return list(self.apis.keys())
