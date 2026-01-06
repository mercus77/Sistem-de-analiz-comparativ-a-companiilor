"""
Database Connection and Operations Module

This module provides database connection management, session handling,
and common database operations using SQLAlchemy ORM.
"""

from contextlib import contextmanager
from typing import Generator, Optional, List, Dict, Any, Type, TypeVar
from datetime import datetime

from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.engine import Engine
from loguru import logger

from .schemas import (
    Base, Company, FinancialMetric, Document, DocumentSection,
    ExtractedEntity, StrategicEvent, RiskFactor, DimensionScore,
    ComparisonResult, TopicModel, DocumentTopicAssignment
)
from ..utils.config import config

T = TypeVar('T', bound=Base)


class DatabaseManager:
    """
    Database manager for handling connections and operations.

    This class provides a singleton-like interface for database operations,
    including connection management, session handling, and CRUD operations.

    Example:
        >>> db = DatabaseManager()
        >>> with db.session_scope() as session:
        ...     companies = session.query(Company).all()
    """

    _instance: Optional['DatabaseManager'] = None
    _engine: Optional[Engine] = None

    def __new__(cls) -> 'DatabaseManager':
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return

        self._engine = None
        self._session_factory = None
        self._initialized = True

    def initialize(
        self,
        connection_string: Optional[str] = None,
        use_sqlite: bool = True,
        echo: bool = False
    ) -> None:
        """
        Initialize database connection.

        Args:
            connection_string: SQLAlchemy connection string.
            use_sqlite: Use SQLite fallback if True and no connection_string.
            echo: Enable SQL logging.
        """
        if connection_string:
            conn_str = connection_string
        elif use_sqlite:
            conn_str = config.database.sqlite_fallback
            logger.info(f"Using SQLite database: {conn_str}")
        else:
            conn_str = config.database.connection_string
            logger.info(f"Connecting to PostgreSQL: {config.database.host}:{config.database.port}")

        try:
            self._engine = create_engine(
                conn_str,
                echo=echo,
                pool_pre_ping=True,
                pool_recycle=3600
            )

            # Enable foreign keys for SQLite
            if 'sqlite' in conn_str:
                @event.listens_for(self._engine, "connect")
                def set_sqlite_pragma(dbapi_connection, connection_record):
                    cursor = dbapi_connection.cursor()
                    cursor.execute("PRAGMA foreign_keys=ON")
                    cursor.close()

            self._session_factory = sessionmaker(
                bind=self._engine,
                autocommit=False,
                autoflush=False
            )

            logger.info("Database engine initialized successfully")

        except Exception as e:
            logger.error(f"Failed to initialize database: {e}")
            raise

    @property
    def engine(self) -> Engine:
        """Get database engine, initializing if necessary."""
        if self._engine is None:
            self.initialize()
        return self._engine

    @property
    def session_factory(self) -> sessionmaker:
        """Get session factory, initializing if necessary."""
        if self._session_factory is None:
            self.initialize()
        return self._session_factory

    @contextmanager
    def session_scope(self) -> Generator[Session, None, None]:
        """
        Provide a transactional scope around a series of operations.

        Yields:
            SQLAlchemy session.

        Example:
            >>> with db.session_scope() as session:
            ...     company = Company(ticker="AAPL", name="Apple Inc.")
            ...     session.add(company)
        """
        session = self.session_factory()
        try:
            yield session
            session.commit()
        except Exception as e:
            session.rollback()
            logger.error(f"Database session error: {e}")
            raise
        finally:
            session.close()

    def create_tables(self) -> None:
        """Create all tables in the database."""
        try:
            Base.metadata.create_all(self.engine)
            logger.info("Database tables created successfully")
        except Exception as e:
            logger.error(f"Failed to create tables: {e}")
            raise

    def drop_tables(self) -> None:
        """Drop all tables in the database."""
        try:
            Base.metadata.drop_all(self.engine)
            logger.warning("All database tables dropped")
        except Exception as e:
            logger.error(f"Failed to drop tables: {e}")
            raise

    def get_or_create(
        self,
        session: Session,
        model: Type[T],
        defaults: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> tuple[T, bool]:
        """
        Get existing record or create new one.

        Args:
            session: Database session.
            model: SQLAlchemy model class.
            defaults: Default values for new record.
            **kwargs: Lookup parameters.

        Returns:
            Tuple of (instance, created) where created is True if new.
        """
        instance = session.query(model).filter_by(**kwargs).first()
        if instance:
            return instance, False

        params = {**kwargs, **(defaults or {})}
        instance = model(**params)
        session.add(instance)
        session.flush()
        return instance, True


class CompanyRepository:
    """
    Repository for Company-related database operations.

    Provides CRUD operations and queries for Company entities.
    """

    def __init__(self, db: DatabaseManager):
        self.db = db

    def create(
        self,
        ticker: str,
        name: str,
        sector: Optional[str] = None,
        industry: Optional[str] = None,
        **kwargs
    ) -> Company:
        """Create a new company."""
        with self.db.session_scope() as session:
            company = Company(
                ticker=ticker.upper(),
                name=name,
                sector=sector,
                industry=industry,
                **kwargs
            )
            session.add(company)
            session.flush()
            company_id = company.id
            session.expunge(company)
            return company

    def get_by_ticker(self, ticker: str) -> Optional[Company]:
        """Get company by ticker symbol."""
        with self.db.session_scope() as session:
            company = session.query(Company).filter(
                Company.ticker == ticker.upper()
            ).first()
            if company:
                session.expunge(company)
            return company

    def get_by_id(self, company_id: int) -> Optional[Company]:
        """Get company by ID."""
        with self.db.session_scope() as session:
            company = session.query(Company).filter(
                Company.id == company_id
            ).first()
            if company:
                session.expunge(company)
            return company

    def get_all(self, sector: Optional[str] = None) -> List[Company]:
        """Get all companies, optionally filtered by sector."""
        with self.db.session_scope() as session:
            query = session.query(Company)
            if sector:
                query = query.filter(Company.sector == sector)
            companies = query.all()
            for company in companies:
                session.expunge(company)
            return companies

    def get_peers(self, company_id: int) -> List[Company]:
        """Get peer companies."""
        with self.db.session_scope() as session:
            company = session.query(Company).filter(
                Company.id == company_id
            ).first()
            if company:
                peers = list(company.peers)
                for peer in peers:
                    session.expunge(peer)
                return peers
            return []

    def update(self, ticker: str, **kwargs) -> Optional[Company]:
        """Update company attributes."""
        with self.db.session_scope() as session:
            company = session.query(Company).filter(
                Company.ticker == ticker.upper()
            ).first()
            if company:
                for key, value in kwargs.items():
                    if hasattr(company, key):
                        setattr(company, key, value)
                session.flush()
                session.expunge(company)
            return company

    def delete(self, ticker: str) -> bool:
        """Delete company by ticker."""
        with self.db.session_scope() as session:
            company = session.query(Company).filter(
                Company.ticker == ticker.upper()
            ).first()
            if company:
                session.delete(company)
                return True
            return False


class FinancialMetricRepository:
    """
    Repository for FinancialMetric-related database operations.
    """

    def __init__(self, db: DatabaseManager):
        self.db = db

    def add_metric(
        self,
        company_id: int,
        period: str,
        metric_name: str,
        metric_value: float,
        metric_category: Optional[str] = None,
        **kwargs
    ) -> FinancialMetric:
        """Add a new financial metric."""
        with self.db.session_scope() as session:
            metric = FinancialMetric(
                company_id=company_id,
                period=period,
                metric_name=metric_name,
                metric_value=metric_value,
                metric_category=metric_category,
                **kwargs
            )
            session.add(metric)
            session.flush()
            session.expunge(metric)
            return metric

    def add_metrics_batch(
        self,
        company_id: int,
        period: str,
        metrics: Dict[str, float],
        metric_category: Optional[str] = None,
        **kwargs
    ) -> List[FinancialMetric]:
        """Add multiple metrics at once."""
        with self.db.session_scope() as session:
            created_metrics = []
            for metric_name, metric_value in metrics.items():
                metric = FinancialMetric(
                    company_id=company_id,
                    period=period,
                    metric_name=metric_name,
                    metric_value=metric_value,
                    metric_category=metric_category,
                    **kwargs
                )
                session.add(metric)
                created_metrics.append(metric)
            session.flush()
            for m in created_metrics:
                session.expunge(m)
            return created_metrics

    def get_metrics(
        self,
        company_id: int,
        metric_names: Optional[List[str]] = None,
        period: Optional[str] = None,
        fiscal_year: Optional[int] = None
    ) -> List[FinancialMetric]:
        """Get financial metrics with optional filtering."""
        with self.db.session_scope() as session:
            query = session.query(FinancialMetric).filter(
                FinancialMetric.company_id == company_id
            )

            if metric_names:
                query = query.filter(FinancialMetric.metric_name.in_(metric_names))
            if period:
                query = query.filter(FinancialMetric.period == period)
            if fiscal_year:
                query = query.filter(FinancialMetric.fiscal_year == fiscal_year)

            metrics = query.all()
            for m in metrics:
                session.expunge(m)
            return metrics

    def get_metric_history(
        self,
        company_id: int,
        metric_name: str,
        years: int = 5
    ) -> List[FinancialMetric]:
        """Get historical values for a specific metric."""
        with self.db.session_scope() as session:
            current_year = datetime.now().year
            metrics = session.query(FinancialMetric).filter(
                FinancialMetric.company_id == company_id,
                FinancialMetric.metric_name == metric_name,
                FinancialMetric.fiscal_year >= current_year - years
            ).order_by(FinancialMetric.fiscal_year.desc()).all()

            for m in metrics:
                session.expunge(m)
            return metrics

    def get_peer_metrics(
        self,
        metric_name: str,
        company_ids: List[int],
        period: str
    ) -> Dict[int, float]:
        """Get specific metric for multiple companies."""
        with self.db.session_scope() as session:
            metrics = session.query(FinancialMetric).filter(
                FinancialMetric.company_id.in_(company_ids),
                FinancialMetric.metric_name == metric_name,
                FinancialMetric.period == period
            ).all()

            return {m.company_id: m.metric_value for m in metrics}


class DocumentRepository:
    """
    Repository for Document-related database operations.
    """

    def __init__(self, db: DatabaseManager):
        self.db = db

    def add_document(
        self,
        company_id: int,
        doc_type: str,
        title: str,
        content: Optional[str] = None,
        **kwargs
    ) -> Document:
        """Add a new document."""
        with self.db.session_scope() as session:
            doc = Document(
                company_id=company_id,
                doc_type=doc_type,
                title=title,
                content=content,
                **kwargs
            )
            session.add(doc)
            session.flush()
            session.expunge(doc)
            return doc

    def get_documents(
        self,
        company_id: int,
        doc_type: Optional[str] = None,
        fiscal_year: Optional[int] = None,
        is_processed: Optional[bool] = None
    ) -> List[Document]:
        """Get documents with optional filtering."""
        with self.db.session_scope() as session:
            query = session.query(Document).filter(
                Document.company_id == company_id
            )

            if doc_type:
                query = query.filter(Document.doc_type == doc_type)
            if fiscal_year:
                query = query.filter(Document.fiscal_year == fiscal_year)
            if is_processed is not None:
                query = query.filter(Document.is_processed == is_processed)

            docs = query.order_by(Document.date.desc()).all()
            for doc in docs:
                session.expunge(doc)
            return docs

    def update_processing_status(
        self,
        document_id: int,
        is_processed: bool,
        status: str = "completed",
        error: Optional[str] = None
    ) -> None:
        """Update document processing status."""
        with self.db.session_scope() as session:
            doc = session.query(Document).filter(
                Document.id == document_id
            ).first()
            if doc:
                doc.is_processed = is_processed
                doc.processing_status = status
                doc.processing_error = error

    def check_duplicate(self, content_hash: str) -> bool:
        """Check if document with same hash exists."""
        with self.db.session_scope() as session:
            exists = session.query(Document).filter(
                Document.content_hash == content_hash
            ).first() is not None
            return exists


class RiskFactorRepository:
    """
    Repository for RiskFactor-related database operations.
    """

    def __init__(self, db: DatabaseManager):
        self.db = db

    def add_risk(
        self,
        company_id: int,
        risk_category: str,
        title: str,
        description: str,
        fiscal_year: int,
        **kwargs
    ) -> RiskFactor:
        """Add a new risk factor."""
        with self.db.session_scope() as session:
            risk = RiskFactor(
                company_id=company_id,
                risk_category=risk_category,
                title=title,
                description=description,
                fiscal_year=fiscal_year,
                **kwargs
            )
            session.add(risk)
            session.flush()
            session.expunge(risk)
            return risk

    def get_risks(
        self,
        company_id: int,
        risk_category: Optional[str] = None,
        fiscal_year: Optional[int] = None
    ) -> List[RiskFactor]:
        """Get risk factors with optional filtering."""
        with self.db.session_scope() as session:
            query = session.query(RiskFactor).filter(
                RiskFactor.company_id == company_id
            )

            if risk_category:
                query = query.filter(RiskFactor.risk_category == risk_category)
            if fiscal_year:
                query = query.filter(RiskFactor.fiscal_year == fiscal_year)

            risks = query.order_by(RiskFactor.severity.desc()).all()
            for risk in risks:
                session.expunge(risk)
            return risks

    def compare_risks(
        self,
        company_a_id: int,
        company_b_id: int,
        fiscal_year: int
    ) -> Dict[str, Any]:
        """Compare risk factors between two companies."""
        with self.db.session_scope() as session:
            risks_a = session.query(RiskFactor).filter(
                RiskFactor.company_id == company_a_id,
                RiskFactor.fiscal_year == fiscal_year
            ).all()

            risks_b = session.query(RiskFactor).filter(
                RiskFactor.company_id == company_b_id,
                RiskFactor.fiscal_year == fiscal_year
            ).all()

            categories_a = {r.risk_category for r in risks_a}
            categories_b = {r.risk_category for r in risks_b}

            return {
                "company_a_count": len(risks_a),
                "company_b_count": len(risks_b),
                "common_categories": list(categories_a & categories_b),
                "unique_to_a": list(categories_a - categories_b),
                "unique_to_b": list(categories_b - categories_a)
            }


class DimensionScoreRepository:
    """
    Repository for DimensionScore-related database operations.
    """

    def __init__(self, db: DatabaseManager):
        self.db = db

    def save_score(
        self,
        company_id: int,
        dimension: str,
        score: float,
        period: str,
        sub_scores: Optional[Dict[str, float]] = None,
        **kwargs
    ) -> DimensionScore:
        """Save or update a dimension score."""
        with self.db.session_scope() as session:
            existing = session.query(DimensionScore).filter(
                DimensionScore.company_id == company_id,
                DimensionScore.dimension == dimension,
                DimensionScore.period == period
            ).first()

            if existing:
                existing.score = score
                existing.sub_scores_json = sub_scores
                for key, value in kwargs.items():
                    if hasattr(existing, key):
                        setattr(existing, key, value)
                session.flush()
                session.expunge(existing)
                return existing
            else:
                score_obj = DimensionScore(
                    company_id=company_id,
                    dimension=dimension,
                    score=score,
                    period=period,
                    sub_scores_json=sub_scores,
                    **kwargs
                )
                session.add(score_obj)
                session.flush()
                session.expunge(score_obj)
                return score_obj

    def get_scores(
        self,
        company_id: int,
        period: Optional[str] = None,
        dimensions: Optional[List[str]] = None
    ) -> List[DimensionScore]:
        """Get dimension scores for a company."""
        with self.db.session_scope() as session:
            query = session.query(DimensionScore).filter(
                DimensionScore.company_id == company_id
            )

            if period:
                query = query.filter(DimensionScore.period == period)
            if dimensions:
                query = query.filter(DimensionScore.dimension.in_(dimensions))

            scores = query.all()
            for s in scores:
                session.expunge(s)
            return scores

    def get_peer_scores(
        self,
        dimension: str,
        period: str,
        company_ids: Optional[List[int]] = None
    ) -> List[DimensionScore]:
        """Get dimension scores for peer comparison."""
        with self.db.session_scope() as session:
            query = session.query(DimensionScore).filter(
                DimensionScore.dimension == dimension,
                DimensionScore.period == period
            )

            if company_ids:
                query = query.filter(DimensionScore.company_id.in_(company_ids))

            scores = query.all()
            for s in scores:
                session.expunge(s)
            return scores


# Global database manager instance
db_manager = DatabaseManager()


def init_database(
    connection_string: Optional[str] = None,
    use_sqlite: bool = True,
    create_tables: bool = True
) -> DatabaseManager:
    """
    Initialize the database.

    Args:
        connection_string: Optional database connection string.
        use_sqlite: Use SQLite if no connection string provided.
        create_tables: Create tables if True.

    Returns:
        DatabaseManager instance.

    Example:
        >>> db = init_database(use_sqlite=True, create_tables=True)
    """
    db_manager.initialize(
        connection_string=connection_string,
        use_sqlite=use_sqlite
    )

    if create_tables:
        db_manager.create_tables()

    return db_manager
