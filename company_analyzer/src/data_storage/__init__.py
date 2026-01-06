"""Data storage modules for Company Analyzer."""

from .schemas import (
    Base, Company, FinancialMetric, Document, DocumentSection,
    ExtractedEntity, StrategicEvent, RiskFactor, DimensionScore,
    ComparisonResult, TopicModel, DocumentTopicAssignment,
    DocumentType, MetricCategory, RiskCategory, EntityType, EventType
)
from .database import (
    DatabaseManager, db_manager, init_database,
    CompanyRepository, FinancialMetricRepository, DocumentRepository,
    RiskFactorRepository, DimensionScoreRepository
)
from .vector_store import (
    VectorStore, FAISSVectorStore, ChromaVectorStore,
    EmbeddingModel, EmbeddingResult, find_similar_documents
)

__all__ = [
    # Schemas
    "Base", "Company", "FinancialMetric", "Document", "DocumentSection",
    "ExtractedEntity", "StrategicEvent", "RiskFactor", "DimensionScore",
    "ComparisonResult", "TopicModel", "DocumentTopicAssignment",
    "DocumentType", "MetricCategory", "RiskCategory", "EntityType", "EventType",
    # Database
    "DatabaseManager", "db_manager", "init_database",
    "CompanyRepository", "FinancialMetricRepository", "DocumentRepository",
    "RiskFactorRepository", "DimensionScoreRepository",
    # Vector Store
    "VectorStore", "FAISSVectorStore", "ChromaVectorStore",
    "EmbeddingModel", "EmbeddingResult", "find_similar_documents"
]
