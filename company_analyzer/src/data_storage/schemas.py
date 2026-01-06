"""
Database Schema Definitions using SQLAlchemy ORM

This module defines all database models for the company analyzer system,
including companies, financial metrics, documents, entities, and risk factors.
"""

from datetime import datetime
from typing import Optional, List
from enum import Enum as PyEnum

from sqlalchemy import (
    Column, Integer, String, Float, Text, DateTime, ForeignKey,
    Boolean, JSON, Enum, UniqueConstraint, Index, Table
)
from sqlalchemy.orm import relationship, DeclarativeBase, Mapped, mapped_column
from sqlalchemy.sql import func


class Base(DeclarativeBase):
    """Base class for all database models."""
    pass


class DocumentType(PyEnum):
    """Types of corporate documents."""
    ANNUAL_REPORT = "10K"
    QUARTERLY_REPORT = "10Q"
    EARNINGS_CALL = "earnings_call"
    INVESTOR_PRESENTATION = "investor_presentation"
    PRESS_RELEASE = "press_release"
    NEWS_ARTICLE = "news_article"
    OTHER = "other"


class MetricCategory(PyEnum):
    """Categories for financial metrics."""
    INCOME_STATEMENT = "income_statement"
    BALANCE_SHEET = "balance_sheet"
    CASH_FLOW = "cash_flow"
    RATIO = "ratio"
    VALUATION = "valuation"
    GROWTH = "growth"
    EFFICIENCY = "efficiency"


class RiskCategory(PyEnum):
    """Categories for risk factors."""
    OPERATIONAL = "operational"
    MARKET = "market"
    EXECUTION = "execution"
    REGULATORY = "regulatory"
    FINANCIAL = "financial"
    STRATEGIC = "strategic"
    ESG = "esg"
    TECHNOLOGY = "technology"
    COMPETITIVE = "competitive"


class EntityType(PyEnum):
    """Types of extracted entities."""
    COMPETITOR = "competitor"
    GEOGRAPHY = "geography"
    PRODUCT = "product"
    TECHNOLOGY = "technology"
    EXECUTIVE = "executive"
    ACQUISITION_TARGET = "acquisition_target"
    PARTNER = "partner"
    MARKET_SEGMENT = "market_segment"


class EventType(PyEnum):
    """Types of strategic events."""
    ACQUISITION = "acquisition"
    DIVESTITURE = "divestiture"
    PARTNERSHIP = "partnership"
    PRODUCT_LAUNCH = "product_launch"
    MARKET_ENTRY = "market_entry"
    RESTRUCTURING = "restructuring"
    LEADERSHIP_CHANGE = "leadership_change"
    FUNDING = "funding"
    IPO = "ipo"
    EARNINGS_RELEASE = "earnings_release"


# Association table for document-entity many-to-many relationship
document_entities = Table(
    'document_entities',
    Base.metadata,
    Column('document_id', Integer, ForeignKey('documents.id'), primary_key=True),
    Column('entity_id', Integer, ForeignKey('extracted_entities.id'), primary_key=True)
)


# Association table for company peers
company_peers = Table(
    'company_peers',
    Base.metadata,
    Column('company_id', Integer, ForeignKey('companies.id'), primary_key=True),
    Column('peer_id', Integer, ForeignKey('companies.id'), primary_key=True)
)


class Company(Base):
    """
    Company model representing a publicly traded company.

    Attributes:
        id: Unique identifier.
        ticker: Stock ticker symbol.
        name: Full company name.
        sector: Industry sector.
        industry: Specific industry within sector.
        market_cap: Market capitalization in USD.
        exchange: Stock exchange (NYSE, NASDAQ, etc.).
        country: Country of headquarters.
        description: Company description.
        fiscal_year_end: Month when fiscal year ends.
        created_at: Record creation timestamp.
        updated_at: Record last update timestamp.
    """
    __tablename__ = 'companies'

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ticker: Mapped[str] = mapped_column(String(10), unique=True, nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    sector: Mapped[Optional[str]] = mapped_column(String(100))
    industry: Mapped[Optional[str]] = mapped_column(String(100))
    market_cap: Mapped[Optional[float]] = mapped_column(Float)
    exchange: Mapped[Optional[str]] = mapped_column(String(50))
    country: Mapped[Optional[str]] = mapped_column(String(100))
    description: Mapped[Optional[str]] = mapped_column(Text)
    fiscal_year_end: Mapped[Optional[int]] = mapped_column(Integer)  # Month number
    website: Mapped[Optional[str]] = mapped_column(String(255))
    employees: Mapped[Optional[int]] = mapped_column(Integer)
    founded_year: Mapped[Optional[int]] = mapped_column(Integer)
    ceo: Mapped[Optional[str]] = mapped_column(String(255))
    headquarters: Mapped[Optional[str]] = mapped_column(String(255))

    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now(), onupdate=func.now())

    # Relationships
    financial_metrics: Mapped[List["FinancialMetric"]] = relationship(
        "FinancialMetric", back_populates="company", cascade="all, delete-orphan"
    )
    documents: Mapped[List["Document"]] = relationship(
        "Document", back_populates="company", cascade="all, delete-orphan"
    )
    strategic_events: Mapped[List["StrategicEvent"]] = relationship(
        "StrategicEvent", back_populates="company", cascade="all, delete-orphan"
    )
    risk_factors: Mapped[List["RiskFactor"]] = relationship(
        "RiskFactor", back_populates="company", cascade="all, delete-orphan"
    )
    dimension_scores: Mapped[List["DimensionScore"]] = relationship(
        "DimensionScore", back_populates="company", cascade="all, delete-orphan"
    )

    # Self-referential relationship for peers
    peers: Mapped[List["Company"]] = relationship(
        "Company",
        secondary=company_peers,
        primaryjoin=id == company_peers.c.company_id,
        secondaryjoin=id == company_peers.c.peer_id,
        backref="peer_of"
    )

    def __repr__(self) -> str:
        return f"<Company(ticker='{self.ticker}', name='{self.name}')>"


class FinancialMetric(Base):
    """
    Financial metric model for storing company financial data.

    Attributes:
        id: Unique identifier.
        company_id: Reference to company.
        period: Fiscal period (e.g., "FY2023", "Q1 2023").
        period_end_date: End date of the period.
        metric_name: Name of the metric.
        metric_value: Numeric value.
        metric_category: Category of the metric.
        unit: Unit of measurement.
        is_ttm: Whether this is trailing twelve months.
        source: Data source.
    """
    __tablename__ = 'financial_metrics'

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    company_id: Mapped[int] = mapped_column(Integer, ForeignKey('companies.id'), nullable=False)
    period: Mapped[str] = mapped_column(String(50), nullable=False)
    period_end_date: Mapped[Optional[datetime]] = mapped_column(DateTime)
    fiscal_year: Mapped[Optional[int]] = mapped_column(Integer)
    fiscal_quarter: Mapped[Optional[int]] = mapped_column(Integer)

    metric_name: Mapped[str] = mapped_column(String(100), nullable=False)
    metric_value: Mapped[Optional[float]] = mapped_column(Float)
    metric_category: Mapped[Optional[str]] = mapped_column(String(50))
    unit: Mapped[Optional[str]] = mapped_column(String(20))  # USD, %, ratio, etc.
    is_ttm: Mapped[bool] = mapped_column(Boolean, default=False)

    source: Mapped[Optional[str]] = mapped_column(String(100))
    confidence: Mapped[Optional[float]] = mapped_column(Float)  # 0-1 confidence score
    notes: Mapped[Optional[str]] = mapped_column(Text)

    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now(), onupdate=func.now())

    # Relationships
    company: Mapped["Company"] = relationship("Company", back_populates="financial_metrics")

    __table_args__ = (
        UniqueConstraint('company_id', 'period', 'metric_name', name='unique_company_period_metric'),
        Index('idx_financial_metrics_lookup', 'company_id', 'metric_name', 'fiscal_year'),
    )

    def __repr__(self) -> str:
        return f"<FinancialMetric(company_id={self.company_id}, metric='{self.metric_name}', value={self.metric_value})>"


class Document(Base):
    """
    Document model for storing corporate documents.

    Attributes:
        id: Unique identifier.
        company_id: Reference to company.
        doc_type: Type of document.
        title: Document title.
        content: Full text content.
        date: Document date.
        url: Source URL.
        file_path: Local file path.
        metadata_json: Additional metadata as JSON.
    """
    __tablename__ = 'documents'

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    company_id: Mapped[int] = mapped_column(Integer, ForeignKey('companies.id'), nullable=False)
    doc_type: Mapped[str] = mapped_column(String(50), nullable=False)
    title: Mapped[str] = mapped_column(String(500), nullable=False)
    content: Mapped[Optional[str]] = mapped_column(Text)
    summary: Mapped[Optional[str]] = mapped_column(Text)

    date: Mapped[Optional[datetime]] = mapped_column(DateTime)
    fiscal_year: Mapped[Optional[int]] = mapped_column(Integer)
    fiscal_quarter: Mapped[Optional[int]] = mapped_column(Integer)

    url: Mapped[Optional[str]] = mapped_column(String(1000))
    file_path: Mapped[Optional[str]] = mapped_column(String(500))
    content_hash: Mapped[Optional[str]] = mapped_column(String(64))  # SHA-256 hash for deduplication

    # Processing status
    is_processed: Mapped[bool] = mapped_column(Boolean, default=False)
    processing_status: Mapped[Optional[str]] = mapped_column(String(50))
    processing_error: Mapped[Optional[str]] = mapped_column(Text)

    # Embedding reference
    embedding_id: Mapped[Optional[str]] = mapped_column(String(100))

    metadata_json: Mapped[Optional[dict]] = mapped_column(JSON)

    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now(), onupdate=func.now())

    # Relationships
    company: Mapped["Company"] = relationship("Company", back_populates="documents")
    entities: Mapped[List["ExtractedEntity"]] = relationship(
        "ExtractedEntity", secondary=document_entities, back_populates="documents"
    )
    sections: Mapped[List["DocumentSection"]] = relationship(
        "DocumentSection", back_populates="document", cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index('idx_documents_company_type', 'company_id', 'doc_type'),
        Index('idx_documents_hash', 'content_hash'),
    )

    def __repr__(self) -> str:
        return f"<Document(company_id={self.company_id}, type='{self.doc_type}', title='{self.title[:50]}...')>"


class DocumentSection(Base):
    """
    Document section for storing chunked/segmented document content.

    Attributes:
        id: Unique identifier.
        document_id: Reference to parent document.
        section_type: Type of section (strategy, risks, md&a, etc.).
        title: Section title.
        content: Section content.
        order: Order within document.
        embedding_id: Reference to vector store embedding.
    """
    __tablename__ = 'document_sections'

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    document_id: Mapped[int] = mapped_column(Integer, ForeignKey('documents.id'), nullable=False)
    section_type: Mapped[str] = mapped_column(String(100), nullable=False)
    title: Mapped[Optional[str]] = mapped_column(String(500))
    content: Mapped[str] = mapped_column(Text, nullable=False)
    order: Mapped[int] = mapped_column(Integer, default=0)

    start_page: Mapped[Optional[int]] = mapped_column(Integer)
    end_page: Mapped[Optional[int]] = mapped_column(Integer)

    embedding_id: Mapped[Optional[str]] = mapped_column(String(100))
    confidence: Mapped[Optional[float]] = mapped_column(Float)

    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    # Relationships
    document: Mapped["Document"] = relationship("Document", back_populates="sections")

    __table_args__ = (
        Index('idx_document_sections_type', 'document_id', 'section_type'),
    )

    def __repr__(self) -> str:
        return f"<DocumentSection(document_id={self.document_id}, type='{self.section_type}')>"


class ExtractedEntity(Base):
    """
    Extracted entity from document processing.

    Attributes:
        id: Unique identifier.
        entity_type: Type of entity.
        entity_value: Entity value/name.
        normalized_value: Normalized/canonical form.
        confidence: Extraction confidence score.
        context: Surrounding context text.
        metadata_json: Additional metadata.
    """
    __tablename__ = 'extracted_entities'

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    entity_type: Mapped[str] = mapped_column(String(50), nullable=False)
    entity_value: Mapped[str] = mapped_column(String(500), nullable=False)
    normalized_value: Mapped[Optional[str]] = mapped_column(String(500))

    confidence: Mapped[Optional[float]] = mapped_column(Float)
    context: Mapped[Optional[str]] = mapped_column(Text)
    metadata_json: Mapped[Optional[dict]] = mapped_column(JSON)

    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    # Relationships
    documents: Mapped[List["Document"]] = relationship(
        "Document", secondary=document_entities, back_populates="entities"
    )

    __table_args__ = (
        Index('idx_entities_type_value', 'entity_type', 'entity_value'),
    )

    def __repr__(self) -> str:
        return f"<ExtractedEntity(type='{self.entity_type}', value='{self.entity_value}')>"


class StrategicEvent(Base):
    """
    Strategic event for tracking corporate actions and announcements.

    Attributes:
        id: Unique identifier.
        company_id: Reference to company.
        event_type: Type of strategic event.
        date: Event date.
        title: Event title.
        description: Event description.
        impact_score: Estimated impact (-1 to 1).
        value: Monetary value if applicable.
        related_entities: Related companies/entities.
    """
    __tablename__ = 'strategic_events'

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    company_id: Mapped[int] = mapped_column(Integer, ForeignKey('companies.id'), nullable=False)
    event_type: Mapped[str] = mapped_column(String(50), nullable=False)
    date: Mapped[datetime] = mapped_column(DateTime, nullable=False)

    title: Mapped[str] = mapped_column(String(500), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text)
    summary: Mapped[Optional[str]] = mapped_column(Text)

    impact_score: Mapped[Optional[float]] = mapped_column(Float)  # -1 to 1
    sentiment: Mapped[Optional[float]] = mapped_column(Float)  # -1 to 1
    value: Mapped[Optional[float]] = mapped_column(Float)  # USD value if applicable
    value_currency: Mapped[Optional[str]] = mapped_column(String(10))

    source_url: Mapped[Optional[str]] = mapped_column(String(1000))
    source_document_id: Mapped[Optional[int]] = mapped_column(Integer, ForeignKey('documents.id'))

    related_entities_json: Mapped[Optional[dict]] = mapped_column(JSON)
    metadata_json: Mapped[Optional[dict]] = mapped_column(JSON)

    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now(), onupdate=func.now())

    # Relationships
    company: Mapped["Company"] = relationship("Company", back_populates="strategic_events")

    __table_args__ = (
        Index('idx_events_company_type', 'company_id', 'event_type'),
        Index('idx_events_date', 'date'),
    )

    def __repr__(self) -> str:
        return f"<StrategicEvent(company_id={self.company_id}, type='{self.event_type}', title='{self.title[:50]}...')>"


class RiskFactor(Base):
    """
    Risk factor extracted from corporate filings.

    Attributes:
        id: Unique identifier.
        company_id: Reference to company.
        risk_category: Category of risk.
        title: Risk title.
        description: Risk description.
        severity: Severity score (1-5).
        likelihood: Likelihood score (1-5).
        fiscal_year: Year this risk was identified.
        is_new: Whether this is a new risk vs. prior year.
    """
    __tablename__ = 'risk_factors'

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    company_id: Mapped[int] = mapped_column(Integer, ForeignKey('companies.id'), nullable=False)
    risk_category: Mapped[str] = mapped_column(String(50), nullable=False)

    title: Mapped[str] = mapped_column(String(500), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    keywords: Mapped[Optional[str]] = mapped_column(Text)  # Comma-separated keywords

    severity: Mapped[Optional[int]] = mapped_column(Integer)  # 1-5
    likelihood: Mapped[Optional[int]] = mapped_column(Integer)  # 1-5
    impact_score: Mapped[Optional[float]] = mapped_column(Float)  # Combined score

    fiscal_year: Mapped[int] = mapped_column(Integer, nullable=False)
    is_new: Mapped[bool] = mapped_column(Boolean, default=True)
    change_vs_prior: Mapped[Optional[str]] = mapped_column(String(50))  # increased, decreased, unchanged

    source_document_id: Mapped[Optional[int]] = mapped_column(Integer, ForeignKey('documents.id'))
    embedding_id: Mapped[Optional[str]] = mapped_column(String(100))
    metadata_json: Mapped[Optional[dict]] = mapped_column(JSON)

    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now(), onupdate=func.now())

    # Relationships
    company: Mapped["Company"] = relationship("Company", back_populates="risk_factors")

    __table_args__ = (
        Index('idx_risks_company_category', 'company_id', 'risk_category'),
        Index('idx_risks_year', 'company_id', 'fiscal_year'),
    )

    def __repr__(self) -> str:
        return f"<RiskFactor(company_id={self.company_id}, category='{self.risk_category}', title='{self.title[:50]}...')>"


class DimensionScore(Base):
    """
    Dimension scores for multi-dimensional company analysis.

    Attributes:
        id: Unique identifier.
        company_id: Reference to company.
        dimension: Dimension name (financial, strategic, etc.).
        score: Calculated score (0-100).
        sub_scores_json: Sub-scores for individual metrics.
        period: Analysis period.
        methodology: Scoring methodology version.
    """
    __tablename__ = 'dimension_scores'

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    company_id: Mapped[int] = mapped_column(Integer, ForeignKey('companies.id'), nullable=False)
    dimension: Mapped[str] = mapped_column(String(50), nullable=False)
    score: Mapped[float] = mapped_column(Float, nullable=False)

    sub_scores_json: Mapped[Optional[dict]] = mapped_column(JSON)
    peer_percentile: Mapped[Optional[float]] = mapped_column(Float)
    z_score: Mapped[Optional[float]] = mapped_column(Float)

    period: Mapped[str] = mapped_column(String(50), nullable=False)  # e.g., "FY2023", "TTM"
    period_end_date: Mapped[Optional[datetime]] = mapped_column(DateTime)

    methodology_version: Mapped[str] = mapped_column(String(20), default="v1.0")
    confidence: Mapped[Optional[float]] = mapped_column(Float)
    notes: Mapped[Optional[str]] = mapped_column(Text)

    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now(), onupdate=func.now())

    # Relationships
    company: Mapped["Company"] = relationship("Company", back_populates="dimension_scores")

    __table_args__ = (
        UniqueConstraint('company_id', 'dimension', 'period', name='unique_company_dimension_period'),
        Index('idx_scores_company_dimension', 'company_id', 'dimension'),
    )

    def __repr__(self) -> str:
        return f"<DimensionScore(company_id={self.company_id}, dimension='{self.dimension}', score={self.score})>"


class ComparisonResult(Base):
    """
    Comparison results between two companies.

    Attributes:
        id: Unique identifier.
        company_a_id: First company.
        company_b_id: Second company.
        comparison_date: Date of comparison.
        overall_similarity: Overall similarity score.
        dimension_comparisons_json: Per-dimension comparison data.
        key_differences_json: Key identified differences.
    """
    __tablename__ = 'comparison_results'

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    company_a_id: Mapped[int] = mapped_column(Integer, ForeignKey('companies.id'), nullable=False)
    company_b_id: Mapped[int] = mapped_column(Integer, ForeignKey('companies.id'), nullable=False)
    comparison_date: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    period: Mapped[str] = mapped_column(String(50), nullable=False)

    overall_similarity: Mapped[Optional[float]] = mapped_column(Float)
    dimension_comparisons_json: Mapped[Optional[dict]] = mapped_column(JSON)
    key_differences_json: Mapped[Optional[dict]] = mapped_column(JSON)
    insights_json: Mapped[Optional[dict]] = mapped_column(JSON)

    methodology_version: Mapped[str] = mapped_column(String(20), default="v1.0")
    metadata_json: Mapped[Optional[dict]] = mapped_column(JSON)

    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    __table_args__ = (
        Index('idx_comparison_companies', 'company_a_id', 'company_b_id'),
    )

    def __repr__(self) -> str:
        return f"<ComparisonResult(company_a={self.company_a_id}, company_b={self.company_b_id})>"


class TopicModel(Base):
    """
    Topic model results for document analysis.

    Attributes:
        id: Unique identifier.
        topic_id: Topic identifier within model.
        name: Topic name.
        keywords: Top keywords for topic.
        description: Topic description.
        model_version: Model version used.
    """
    __tablename__ = 'topic_models'

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    topic_id: Mapped[int] = mapped_column(Integer, nullable=False)
    name: Mapped[Optional[str]] = mapped_column(String(255))
    keywords: Mapped[str] = mapped_column(Text, nullable=False)  # Comma-separated keywords
    description: Mapped[Optional[str]] = mapped_column(Text)
    model_version: Mapped[str] = mapped_column(String(50), nullable=False)

    coherence_score: Mapped[Optional[float]] = mapped_column(Float)
    document_count: Mapped[Optional[int]] = mapped_column(Integer)

    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    __table_args__ = (
        UniqueConstraint('topic_id', 'model_version', name='unique_topic_model'),
    )

    def __repr__(self) -> str:
        return f"<TopicModel(topic_id={self.topic_id}, name='{self.name}')>"


class DocumentTopicAssignment(Base):
    """
    Assignment of topics to documents.

    Attributes:
        id: Unique identifier.
        document_id: Reference to document.
        topic_id: Reference to topic.
        probability: Topic probability for document.
    """
    __tablename__ = 'document_topic_assignments'

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    document_id: Mapped[int] = mapped_column(Integer, ForeignKey('documents.id'), nullable=False)
    topic_model_id: Mapped[int] = mapped_column(Integer, ForeignKey('topic_models.id'), nullable=False)
    probability: Mapped[float] = mapped_column(Float, nullable=False)

    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    __table_args__ = (
        UniqueConstraint('document_id', 'topic_model_id', name='unique_doc_topic'),
        Index('idx_doc_topic_prob', 'topic_model_id', 'probability'),
    )

    def __repr__(self) -> str:
        return f"<DocumentTopicAssignment(document_id={self.document_id}, topic_id={self.topic_model_id})>"
