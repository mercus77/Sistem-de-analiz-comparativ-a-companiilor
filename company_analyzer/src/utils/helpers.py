"""
Utility Helper Functions for Company Analyzer

This module provides common utility functions used throughout the application,
including data processing, text cleaning, financial calculations, and more.
"""

import re
import hashlib
import unicodedata
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple, Union
from functools import wraps
import time

import numpy as np
import pandas as pd
from loguru import logger


def retry_with_backoff(
    max_retries: int = 3,
    base_delay: float = 1.0,
    exponential_base: float = 2.0,
    exceptions: Tuple = (Exception,)
):
    """
    Decorator for retrying functions with exponential backoff.

    Args:
        max_retries: Maximum number of retry attempts.
        base_delay: Initial delay between retries in seconds.
        exponential_base: Base for exponential backoff calculation.
        exceptions: Tuple of exceptions to catch and retry.

    Returns:
        Decorated function with retry logic.

    Example:
        >>> @retry_with_backoff(max_retries=3, base_delay=1.0)
        ... def fetch_data():
        ...     # API call that might fail
        ...     pass
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            last_exception = None
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    if attempt < max_retries:
                        delay = base_delay * (exponential_base ** attempt)
                        logger.warning(
                            f"Attempt {attempt + 1}/{max_retries + 1} failed for {func.__name__}: {e}. "
                            f"Retrying in {delay:.2f}s..."
                        )
                        time.sleep(delay)
                    else:
                        logger.error(f"All {max_retries + 1} attempts failed for {func.__name__}")
            raise last_exception
        return wrapper
    return decorator


def clean_text(
    text: str,
    lowercase: bool = False,
    remove_special_chars: bool = True,
    remove_extra_whitespace: bool = True,
    normalize_unicode: bool = True
) -> str:
    """
    Clean and normalize text content.

    Args:
        text: Input text to clean.
        lowercase: Convert to lowercase.
        remove_special_chars: Remove special characters.
        remove_extra_whitespace: Collapse multiple whitespace to single space.
        normalize_unicode: Normalize unicode characters.

    Returns:
        Cleaned text string.

    Example:
        >>> clean_text("  Hello   World!  ", remove_extra_whitespace=True)
        'Hello World!'
    """
    if not text:
        return ""

    result = text

    # Normalize unicode
    if normalize_unicode:
        result = unicodedata.normalize("NFKD", result)

    # Convert to lowercase
    if lowercase:
        result = result.lower()

    # Remove special characters (keep alphanumeric, spaces, and basic punctuation)
    if remove_special_chars:
        result = re.sub(r'[^\w\s\.\,\!\?\-\:\;\'\"\(\)]', ' ', result)

    # Remove extra whitespace
    if remove_extra_whitespace:
        result = re.sub(r'\s+', ' ', result).strip()

    return result


def remove_boilerplate(text: str, patterns: Optional[List[str]] = None) -> str:
    """
    Remove common boilerplate text from documents.

    Args:
        text: Input text with potential boilerplate.
        patterns: Custom regex patterns to remove.

    Returns:
        Text with boilerplate removed.
    """
    default_patterns = [
        r'Page \d+ of \d+',
        r'Table of Contents',
        r'Forward-Looking Statements Disclaimer',
        r'©\s*\d{4}.*?All Rights Reserved',
        r'CONFIDENTIAL',
        r'^\s*\d+\s*$',  # Page numbers
    ]

    all_patterns = default_patterns + (patterns or [])
    result = text

    for pattern in all_patterns:
        result = re.sub(pattern, '', result, flags=re.IGNORECASE | re.MULTILINE)

    return clean_text(result)


def calculate_percentage_change(
    current: float,
    previous: float,
    handle_zero: str = "inf"
) -> Optional[float]:
    """
    Calculate percentage change between two values.

    Args:
        current: Current period value.
        previous: Previous period value.
        handle_zero: How to handle zero previous value ('inf', 'none', 'zero').

    Returns:
        Percentage change as decimal (e.g., 0.15 for 15%).

    Example:
        >>> calculate_percentage_change(115, 100)
        0.15
    """
    if previous == 0:
        if handle_zero == "inf":
            return float('inf') if current > 0 else float('-inf') if current < 0 else 0
        elif handle_zero == "none":
            return None
        else:
            return 0.0

    return (current - previous) / abs(previous)


def calculate_cagr(
    start_value: float,
    end_value: float,
    years: int
) -> Optional[float]:
    """
    Calculate Compound Annual Growth Rate (CAGR).

    Args:
        start_value: Initial value.
        end_value: Final value.
        years: Number of years.

    Returns:
        CAGR as decimal (e.g., 0.10 for 10% CAGR).

    Example:
        >>> calculate_cagr(100, 146.41, 4)
        0.1  # 10% CAGR
    """
    if start_value <= 0 or end_value <= 0 or years <= 0:
        return None

    return (end_value / start_value) ** (1 / years) - 1


def normalize_value(
    value: float,
    min_val: float,
    max_val: float,
    target_min: float = 0.0,
    target_max: float = 100.0
) -> float:
    """
    Normalize a value to a target range.

    Args:
        value: Value to normalize.
        min_val: Minimum value in original range.
        max_val: Maximum value in original range.
        target_min: Minimum of target range.
        target_max: Maximum of target range.

    Returns:
        Normalized value in target range.

    Example:
        >>> normalize_value(75, 0, 100, 0, 1)
        0.75
    """
    if max_val == min_val:
        return (target_min + target_max) / 2

    normalized = (value - min_val) / (max_val - min_val)
    return target_min + normalized * (target_max - target_min)


def percentile_rank(value: float, values: List[float]) -> float:
    """
    Calculate percentile rank of a value within a distribution.

    Args:
        value: Value to rank.
        values: List of all values in the distribution.

    Returns:
        Percentile rank (0-100).

    Example:
        >>> percentile_rank(75, [50, 60, 70, 80, 90])
        50.0
    """
    if not values:
        return 50.0

    values_array = np.array(values)
    return float(np.sum(values_array < value) / len(values_array) * 100)


def z_score(value: float, values: List[float]) -> float:
    """
    Calculate z-score of a value.

    Args:
        value: Value to calculate z-score for.
        values: List of all values.

    Returns:
        Z-score (standard deviations from mean).
    """
    if not values or len(values) < 2:
        return 0.0

    values_array = np.array(values)
    mean = np.mean(values_array)
    std = np.std(values_array)

    if std == 0:
        return 0.0

    return float((value - mean) / std)


def generate_hash(content: str) -> str:
    """
    Generate SHA-256 hash of content.

    Args:
        content: String content to hash.

    Returns:
        Hexadecimal hash string.
    """
    return hashlib.sha256(content.encode()).hexdigest()


def chunk_text(
    text: str,
    chunk_size: int = 1000,
    overlap: int = 200,
    separator: str = " "
) -> List[str]:
    """
    Split text into overlapping chunks.

    Args:
        text: Text to chunk.
        chunk_size: Target size of each chunk in characters.
        overlap: Number of characters to overlap between chunks.
        separator: Preferred split point character.

    Returns:
        List of text chunks.

    Example:
        >>> chunks = chunk_text("Long document text...", chunk_size=500, overlap=100)
    """
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size

        # Try to find a good breaking point
        if end < len(text):
            # Look for separator near the end
            last_sep = text.rfind(separator, start + chunk_size // 2, end)
            if last_sep > start:
                end = last_sep + 1

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        # Move start position with overlap
        start = end - overlap

    return chunks


def extract_fiscal_year(date_str: str) -> Optional[int]:
    """
    Extract fiscal year from various date string formats.

    Args:
        date_str: Date string in various formats.

    Returns:
        Fiscal year as integer or None.

    Example:
        >>> extract_fiscal_year("FY2023")
        2023
        >>> extract_fiscal_year("2023-12-31")
        2023
    """
    if not date_str:
        return None

    # Try FY format
    fy_match = re.search(r'FY\s*(\d{4})', date_str, re.IGNORECASE)
    if fy_match:
        return int(fy_match.group(1))

    # Try date formats
    date_formats = [
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%d-%m-%Y",
        "%d/%m/%Y",
        "%Y"
    ]

    for fmt in date_formats:
        try:
            dt = datetime.strptime(date_str.strip(), fmt)
            return dt.year
        except ValueError:
            continue

    # Try to extract any 4-digit year
    year_match = re.search(r'\b(19|20)\d{2}\b', date_str)
    if year_match:
        return int(year_match.group(0))

    return None


def format_currency(
    value: float,
    currency: str = "USD",
    precision: int = 2,
    scale: str = "auto"
) -> str:
    """
    Format a number as currency with appropriate scaling.

    Args:
        value: Numeric value to format.
        currency: Currency code.
        precision: Decimal places.
        scale: 'auto', 'millions', 'billions', or 'none'.

    Returns:
        Formatted currency string.

    Example:
        >>> format_currency(1500000000)
        '$1.50B'
    """
    symbols = {"USD": "$", "EUR": "€", "GBP": "£"}
    symbol = symbols.get(currency, currency + " ")

    abs_value = abs(value)

    if scale == "auto":
        if abs_value >= 1e12:
            scaled = value / 1e12
            suffix = "T"
        elif abs_value >= 1e9:
            scaled = value / 1e9
            suffix = "B"
        elif abs_value >= 1e6:
            scaled = value / 1e6
            suffix = "M"
        elif abs_value >= 1e3:
            scaled = value / 1e3
            suffix = "K"
        else:
            scaled = value
            suffix = ""
    elif scale == "billions":
        scaled = value / 1e9
        suffix = "B"
    elif scale == "millions":
        scaled = value / 1e6
        suffix = "M"
    else:
        scaled = value
        suffix = ""

    return f"{symbol}{scaled:,.{precision}f}{suffix}"


def format_percentage(value: float, precision: int = 1) -> str:
    """
    Format a decimal as percentage string.

    Args:
        value: Decimal value (e.g., 0.15 for 15%).
        precision: Decimal places.

    Returns:
        Formatted percentage string.

    Example:
        >>> format_percentage(0.1567)
        '15.7%'
    """
    return f"{value * 100:.{precision}f}%"


def parse_financial_value(text: str) -> Optional[float]:
    """
    Parse financial values from text (handles millions, billions, etc.).

    Args:
        text: Text containing financial value.

    Returns:
        Parsed numeric value or None.

    Example:
        >>> parse_financial_value("$1.5B")
        1500000000.0
        >>> parse_financial_value("(15.3) million")
        -15300000.0
    """
    if not text:
        return None

    text = text.strip().upper()

    # Check for negative (parentheses format)
    is_negative = '(' in text and ')' in text
    text = text.replace('(', '').replace(')', '')

    # Remove currency symbols and commas
    text = re.sub(r'[$€£¥,]', '', text)

    # Extract number and multiplier
    match = re.search(r'([-]?\d+\.?\d*)\s*(T|B|M|K|TRILLION|BILLION|MILLION|THOUSAND)?', text)
    if not match:
        return None

    value = float(match.group(1))
    multiplier_str = match.group(2) or ""

    multipliers = {
        'T': 1e12, 'TRILLION': 1e12,
        'B': 1e9, 'BILLION': 1e9,
        'M': 1e6, 'MILLION': 1e6,
        'K': 1e3, 'THOUSAND': 1e3,
        '': 1
    }

    multiplier = multipliers.get(multiplier_str, 1)
    result = value * multiplier

    return -result if is_negative else result


def create_date_range(
    start_date: datetime,
    end_date: datetime,
    freq: str = "Q"
) -> List[datetime]:
    """
    Create a list of dates for a given range and frequency.

    Args:
        start_date: Start date.
        end_date: End date.
        freq: Frequency ('D' daily, 'W' weekly, 'M' monthly, 'Q' quarterly, 'Y' yearly).

    Returns:
        List of datetime objects.
    """
    date_range = pd.date_range(start=start_date, end=end_date, freq=freq)
    return [d.to_pydatetime() for d in date_range]


def safe_divide(
    numerator: float,
    denominator: float,
    default: float = 0.0
) -> float:
    """
    Safely divide two numbers, handling zero denominator.

    Args:
        numerator: Dividend.
        denominator: Divisor.
        default: Default value if division not possible.

    Returns:
        Division result or default value.
    """
    if denominator == 0:
        return default
    return numerator / denominator


def merge_dicts_deep(dict1: Dict, dict2: Dict) -> Dict:
    """
    Deep merge two dictionaries.

    Args:
        dict1: First dictionary.
        dict2: Second dictionary (takes precedence).

    Returns:
        Merged dictionary.
    """
    result = dict1.copy()

    for key, value in dict2.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = merge_dicts_deep(result[key], value)
        else:
            result[key] = value

    return result


def truncate_text(text: str, max_length: int = 500, suffix: str = "...") -> str:
    """
    Truncate text to maximum length with suffix.

    Args:
        text: Text to truncate.
        max_length: Maximum length including suffix.
        suffix: Suffix to append if truncated.

    Returns:
        Truncated text.
    """
    if len(text) <= max_length:
        return text

    return text[:max_length - len(suffix)].rsplit(' ', 1)[0] + suffix


def extract_numbers(text: str) -> List[float]:
    """
    Extract all numbers from text.

    Args:
        text: Text containing numbers.

    Returns:
        List of extracted numbers.
    """
    pattern = r'[-+]?\d*\.?\d+'
    matches = re.findall(pattern, text)
    return [float(m) for m in matches]


def validate_ticker(ticker: str) -> bool:
    """
    Validate stock ticker format.

    Args:
        ticker: Stock ticker symbol.

    Returns:
        True if valid ticker format.
    """
    if not ticker:
        return False

    # Basic validation: 1-5 uppercase letters
    pattern = r'^[A-Z]{1,5}$'
    return bool(re.match(pattern, ticker.upper()))


def get_quarter_dates(year: int, quarter: int) -> Tuple[datetime, datetime]:
    """
    Get start and end dates for a fiscal quarter.

    Args:
        year: Fiscal year.
        quarter: Quarter number (1-4).

    Returns:
        Tuple of (start_date, end_date).
    """
    quarter_months = {
        1: (1, 3),
        2: (4, 6),
        3: (7, 9),
        4: (10, 12)
    }

    start_month, end_month = quarter_months[quarter]
    start_date = datetime(year, start_month, 1)

    # End of quarter
    if end_month == 12:
        end_date = datetime(year, 12, 31)
    else:
        end_date = datetime(year, end_month + 1, 1) - timedelta(days=1)

    return start_date, end_date


class RateLimiter:
    """
    Rate limiter for API calls.

    Attributes:
        max_calls: Maximum number of calls allowed.
        period: Time period in seconds.

    Example:
        >>> limiter = RateLimiter(max_calls=60, period=60)
        >>> if limiter.can_proceed():
        ...     # Make API call
        ...     limiter.record_call()
    """

    def __init__(self, max_calls: int, period: float):
        self.max_calls = max_calls
        self.period = period
        self.calls: List[float] = []

    def can_proceed(self) -> bool:
        """Check if we can make another call."""
        self._cleanup()
        return len(self.calls) < self.max_calls

    def record_call(self) -> None:
        """Record a call was made."""
        self.calls.append(time.time())

    def wait_if_needed(self) -> None:
        """Wait if rate limit is exceeded."""
        while not self.can_proceed():
            time.sleep(0.1)
        self.record_call()

    def _cleanup(self) -> None:
        """Remove old calls outside the period window."""
        cutoff = time.time() - self.period
        self.calls = [t for t in self.calls if t > cutoff]
