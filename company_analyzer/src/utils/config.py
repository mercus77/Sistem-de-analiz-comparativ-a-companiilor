"""
Global Configuration Module for Company Analyzer

This module provides centralized configuration management for the entire
company analysis system, including API keys, database settings, scoring
weights, and various thresholds.
"""

import os
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass, field
from dotenv import load_dotenv
from loguru import logger

# Load environment variables
load_dotenv()

# Base paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data"
TEMPLATES_DIR = BASE_DIR / "src" / "reporting" / "templates"


@dataclass
class DatabaseConfig:
    """Database configuration settings."""

    host: str = os.getenv("DB_HOST", "localhost")
    port: int = int(os.getenv("DB_PORT", "5432"))
    database: str = os.getenv("DB_NAME", "company_analyzer")
    username: str = os.getenv("DB_USER", "postgres")
    password: str = os.getenv("DB_PASSWORD", "")

    @property
    def connection_string(self) -> str:
        """Generate SQLAlchemy connection string."""
        return f"postgresql://{self.username}:{self.password}@{self.host}:{self.port}/{self.database}"

    @property
    def sqlite_fallback(self) -> str:
        """SQLite fallback for development/testing."""
        return f"sqlite:///{DATA_DIR}/company_analyzer.db"


@dataclass
class APIConfig:
    """API configuration for external services."""

    # Financial APIs
    alpha_vantage_key: str = os.getenv("ALPHA_VANTAGE_API_KEY", "")
    fmp_api_key: str = os.getenv("FMP_API_KEY", "")  # Financial Modeling Prep
    polygon_api_key: str = os.getenv("POLYGON_API_KEY", "")

    # News APIs
    news_api_key: str = os.getenv("NEWS_API_KEY", "")

    # LLM APIs for text generation
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    anthropic_api_key: str = os.getenv("ANTHROPIC_API_KEY", "")

    # Rate limiting settings
    requests_per_minute: int = 60
    retry_attempts: int = 3
    retry_delay: float = 1.0  # seconds


@dataclass
class VectorStoreConfig:
    """Vector store configuration for embeddings."""

    # Store type: 'faiss', 'chroma', or 'pinecone'
    store_type: str = os.getenv("VECTOR_STORE_TYPE", "faiss")

    # Embedding model
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dimension: int = 384

    # FAISS settings
    faiss_index_path: str = str(DATA_DIR / "faiss_index")

    # Chroma settings
    chroma_persist_dir: str = str(DATA_DIR / "chroma_db")
    chroma_collection_name: str = "company_documents"

    # Pinecone settings (if using cloud)
    pinecone_api_key: str = os.getenv("PINECONE_API_KEY", "")
    pinecone_environment: str = os.getenv("PINECONE_ENV", "")
    pinecone_index_name: str = "company-analyzer"


@dataclass
class ScoringConfig:
    """Scoring weights and thresholds for comparison engine."""

    # Dimension weights (must sum to 1.0)
    dimension_weights: Dict[str, float] = field(default_factory=lambda: {
        "financial": 0.25,
        "strategic": 0.20,
        "investment": 0.20,
        "expansion": 0.20,
        "risk": 0.15
    })

    # Financial dimension metrics and weights
    financial_metrics: Dict[str, float] = field(default_factory=lambda: {
        "revenue_growth_3y": 0.25,
        "ebitda_margin": 0.20,
        "roic": 0.20,
        "fcf_conversion": 0.20,
        "leverage": 0.15
    })

    # Strategic dimension metrics and weights
    strategic_metrics: Dict[str, float] = field(default_factory=lambda: {
        "pricing_power": 0.30,
        "market_position": 0.25,
        "geographic_diversity": 0.25,
        "product_mix_evolution": 0.20
    })

    # Investment dimension metrics and weights
    investment_metrics: Dict[str, float] = field(default_factory=lambda: {
        "capex_intensity": 0.30,
        "rd_spend": 0.25,
        "ma_activity": 0.25,
        "digital_investment": 0.20
    })

    # Expansion dimension metrics and weights
    expansion_metrics: Dict[str, float] = field(default_factory=lambda: {
        "growth_rate": 0.35,
        "expansion_method": 0.30,
        "market_entry_success": 0.35
    })

    # Risk dimension metrics and weights
    risk_metrics: Dict[str, float] = field(default_factory=lambda: {
        "operational_risks": 0.30,
        "market_risks": 0.25,
        "execution_risks": 0.25,
        "esg_risks": 0.20
    })

    # Difference detection thresholds
    difference_thresholds: Dict[str, float] = field(default_factory=lambda: {
        "critical": 0.50,   # >50% difference
        "high": 0.30,       # >30% difference
        "medium": 0.20,     # >20% difference
        "low": 0.10         # >10% difference
    })

    # Normalization range
    score_min: float = 0.0
    score_max: float = 100.0


@dataclass
class NLPConfig:
    """NLP processing configuration."""

    # spaCy model
    spacy_model: str = "en_core_web_sm"

    # Topic modeling settings
    num_topics: int = 10
    min_topic_size: int = 5

    # Document processing
    chunk_size: int = 1000  # characters per chunk
    chunk_overlap: int = 200

    # Entity types to extract
    entity_types: list = field(default_factory=lambda: [
        "ORG",       # Organizations/Companies
        "GPE",       # Geopolitical entities (countries, cities)
        "PRODUCT",   # Products
        "MONEY",     # Monetary values
        "PERCENT",   # Percentages
        "DATE",      # Dates
    ])

    # Custom entity patterns
    custom_entities: Dict[str, list] = field(default_factory=lambda: {
        "COMPETITOR": [],
        "TECHNOLOGY": [],
        "MARKET_SEGMENT": []
    })


@dataclass
class LoggingConfig:
    """Logging configuration."""

    level: str = os.getenv("LOG_LEVEL", "INFO")
    format: str = "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"
    rotation: str = "10 MB"
    retention: str = "1 week"
    log_file: str = str(DATA_DIR / "logs" / "company_analyzer.log")


class Config:
    """
    Main configuration class that aggregates all configuration settings.

    This class provides a singleton-like interface to access all configuration
    settings throughout the application.

    Example:
        >>> config = Config()
        >>> db_conn = config.database.connection_string
        >>> alpha_key = config.api.alpha_vantage_key
    """

    _instance: Optional['Config'] = None

    def __new__(cls) -> 'Config':
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return

        self.database = DatabaseConfig()
        self.api = APIConfig()
        self.vector_store = VectorStoreConfig()
        self.scoring = ScoringConfig()
        self.nlp = NLPConfig()
        self.logging = LoggingConfig()

        # Ensure required directories exist
        self._ensure_directories()

        # Setup logging
        self._setup_logging()

        self._initialized = True

    def _ensure_directories(self) -> None:
        """Create required directories if they don't exist."""
        directories = [
            DATA_DIR,
            DATA_DIR / "logs",
            DATA_DIR / "documents",
            DATA_DIR / "embeddings",
            TEMPLATES_DIR
        ]
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)

    def _setup_logging(self) -> None:
        """Configure loguru logging."""
        logger.remove()  # Remove default handler

        # Console handler
        logger.add(
            sink=lambda msg: print(msg, end=""),
            format=self.logging.format,
            level=self.logging.level,
            colorize=True
        )

        # File handler
        log_path = Path(self.logging.log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        logger.add(
            sink=str(log_path),
            format=self.logging.format,
            level=self.logging.level,
            rotation=self.logging.rotation,
            retention=self.logging.retention
        )

    def get_all_dimension_metrics(self) -> Dict[str, Dict[str, float]]:
        """Get all dimension metrics and weights."""
        return {
            "financial": self.scoring.financial_metrics,
            "strategic": self.scoring.strategic_metrics,
            "investment": self.scoring.investment_metrics,
            "expansion": self.scoring.expansion_metrics,
            "risk": self.scoring.risk_metrics
        }

    def validate_api_keys(self) -> Dict[str, bool]:
        """Validate which API keys are configured."""
        return {
            "alpha_vantage": bool(self.api.alpha_vantage_key),
            "financial_modeling_prep": bool(self.api.fmp_api_key),
            "polygon": bool(self.api.polygon_api_key),
            "news_api": bool(self.api.news_api_key),
            "openai": bool(self.api.openai_api_key),
            "anthropic": bool(self.api.anthropic_api_key)
        }

    def to_dict(self) -> Dict[str, Any]:
        """Export configuration as dictionary (excluding sensitive data)."""
        return {
            "database": {
                "host": self.database.host,
                "port": self.database.port,
                "database": self.database.database
            },
            "vector_store": {
                "type": self.vector_store.store_type,
                "embedding_model": self.vector_store.embedding_model
            },
            "scoring": {
                "dimension_weights": self.scoring.dimension_weights,
                "difference_thresholds": self.scoring.difference_thresholds
            },
            "nlp": {
                "spacy_model": self.nlp.spacy_model,
                "num_topics": self.nlp.num_topics
            }
        }


# Global config instance
config = Config()
