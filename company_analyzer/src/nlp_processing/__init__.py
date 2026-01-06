"""NLP processing modules for Company Analyzer."""

from .document_parser import (
    DocumentParser, ParsedDocument, DocumentSection, SectionType,
    parse_document, extract_strategy_section
)
from .entity_extraction import (
    EntityExtractor, EntityExtractionResult, ExtractedEntity, EntityRelation,
    EntityCategory, CompetitorAnalyzer, extract_entities
)
from .topic_modeling import (
    TopicModeler, TopicModelResult, Topic, DocumentTopicAssignment,
    StrategicThemeIdentifier, identify_topics
)
from .sentiment_analyzer import (
    SentimentAnalyzer, SentimentResult, DocumentSentimentAnalysis,
    SentimentLabel, ToneCategory, ManagementToneAnalyzer,
    analyze_sentiment, compare_document_sentiment
)

__all__ = [
    # Document Parser
    "DocumentParser", "ParsedDocument", "DocumentSection", "SectionType",
    "parse_document", "extract_strategy_section",
    # Entity Extraction
    "EntityExtractor", "EntityExtractionResult", "ExtractedEntity", "EntityRelation",
    "EntityCategory", "CompetitorAnalyzer", "extract_entities",
    # Topic Modeling
    "TopicModeler", "TopicModelResult", "Topic", "DocumentTopicAssignment",
    "StrategicThemeIdentifier", "identify_topics",
    # Sentiment Analysis
    "SentimentAnalyzer", "SentimentResult", "DocumentSentimentAnalysis",
    "SentimentLabel", "ToneCategory", "ManagementToneAnalyzer",
    "analyze_sentiment", "compare_document_sentiment"
]
