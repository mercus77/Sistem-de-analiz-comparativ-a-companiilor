"""
Entity Extraction Module

This module provides Named Entity Recognition (NER) capabilities for extracting
entities like competitors, geographic markets, products, and technologies
from corporate documents.
"""

import re
from typing import Dict, List, Optional, Set, Tuple, Any
from dataclasses import dataclass, field
from collections import defaultdict
from enum import Enum

from loguru import logger

try:
    import spacy
    from spacy.tokens import Doc, Span
    SPACY_AVAILABLE = True
except ImportError:
    SPACY_AVAILABLE = False
    logger.warning("spaCy not available. Install with: pip install spacy")

from ..utils.config import config
from ..utils.helpers import clean_text


class EntityCategory(Enum):
    """Categories of entities to extract."""
    ORGANIZATION = "organization"
    COMPETITOR = "competitor"
    GEOGRAPHY = "geography"
    PRODUCT = "product"
    TECHNOLOGY = "technology"
    PERSON = "person"
    MONEY = "money"
    PERCENTAGE = "percentage"
    DATE = "date"
    MARKET_SEGMENT = "market_segment"
    ACQUISITION_TARGET = "acquisition_target"


@dataclass
class ExtractedEntity:
    """Represents an extracted entity."""

    text: str
    category: EntityCategory
    label: str  # Original NER label
    start_char: int
    end_char: int
    confidence: float
    context: str
    normalized_text: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __hash__(self):
        return hash((self.text.lower(), self.category))

    def __eq__(self, other):
        if not isinstance(other, ExtractedEntity):
            return False
        return self.text.lower() == other.text.lower() and self.category == other.category


@dataclass
class EntityRelation:
    """Represents a relation between entities."""

    source_entity: ExtractedEntity
    target_entity: ExtractedEntity
    relation_type: str
    confidence: float
    context: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EntityExtractionResult:
    """Result of entity extraction."""

    entities: List[ExtractedEntity]
    relations: List[EntityRelation]
    entity_counts: Dict[EntityCategory, int]
    unique_entities: Dict[EntityCategory, Set[str]]


class EntityExtractor:
    """
    Entity extractor using spaCy and custom patterns.

    Provides functionality to:
    - Extract named entities using spaCy NER
    - Identify competitors and business relationships
    - Extract geographic markets
    - Identify products and technologies
    - Extract entity relations

    Example:
        >>> extractor = EntityExtractor()
        >>> result = extractor.extract("Apple acquired Beats for $3 billion.")
        >>> print(result.entities)
    """

    # Custom patterns for business entities
    COMPETITOR_PATTERNS = [
        r'(?:competitor|rival|competition)\s+(?:include[sd]?|such as|like)\s+([^.]+)',
        r'(?:compete[sd]?\s+with|competing\s+against)\s+([^.]+)',
        r'(?:market leader[s]?\s+(?:like|such as|including))\s+([^.]+)'
    ]

    ACQUISITION_PATTERNS = [
        r'(?:acquired|purchased|bought)\s+([A-Z][a-zA-Z\s]+)(?:\s+for\s+)?',
        r'(?:acquisition|purchase)\s+of\s+([A-Z][a-zA-Z\s]+)',
        r'(?:merged with|merger with)\s+([A-Z][a-zA-Z\s]+)'
    ]

    PRODUCT_PATTERNS = [
        r'(?:product[s]?\s+(?:like|such as|including))\s+([^.]+)',
        r'(?:launched|introduced|released)\s+([A-Z][a-zA-Z0-9\s]+)',
        r'(?:our|the)\s+([A-Z][a-zA-Z0-9]+)\s+(?:platform|solution|product|service)'
    ]

    TECHNOLOGY_PATTERNS = [
        r'(?:technologies?\s+(?:like|such as|including))\s+([^.]+)',
        r'(?:powered by|built on|using)\s+([A-Z][a-zA-Z\s]+)\s+technology',
        r'(?:AI|ML|machine learning|artificial intelligence|cloud|blockchain|IoT)'
    ]

    MARKET_PATTERNS = [
        r'(?:market[s]?\s+(?:like|such as|including))\s+([^.]+)',
        r'(?:segment[s]?\s+(?:like|such as|including))\s+([^.]+)',
        r'(?:expand(?:ed|ing)?\s+into)\s+(?:the\s+)?([^.]+)\s+(?:market|segment)'
    ]

    def __init__(self, model_name: Optional[str] = None):
        """
        Initialize the entity extractor.

        Args:
            model_name: spaCy model name to use.
        """
        self.model_name = model_name or config.nlp.spacy_model
        self._nlp = None

    @property
    def nlp(self):
        """Lazy load spaCy model."""
        if self._nlp is None:
            if not SPACY_AVAILABLE:
                raise ImportError("spaCy is not installed")
            try:
                self._nlp = spacy.load(self.model_name)
                logger.info(f"Loaded spaCy model: {self.model_name}")
            except OSError:
                logger.warning(f"Model {self.model_name} not found, downloading...")
                spacy.cli.download(self.model_name)
                self._nlp = spacy.load(self.model_name)
        return self._nlp

    def extract(
        self,
        text: str,
        extract_relations: bool = True,
        context_window: int = 100
    ) -> EntityExtractionResult:
        """
        Extract entities from text.

        Args:
            text: Input text.
            extract_relations: Whether to extract entity relations.
            context_window: Characters of context around entities.

        Returns:
            EntityExtractionResult object.
        """
        entities = []
        relations = []

        # Extract using spaCy NER
        if SPACY_AVAILABLE:
            spacy_entities = self._extract_spacy_entities(text, context_window)
            entities.extend(spacy_entities)

        # Extract using custom patterns
        pattern_entities = self._extract_pattern_entities(text, context_window)
        entities.extend(pattern_entities)

        # Deduplicate entities
        unique_entities_list = self._deduplicate_entities(entities)

        # Extract relations
        if extract_relations and SPACY_AVAILABLE:
            relations = self._extract_relations(text, unique_entities_list)

        # Count entities by category
        entity_counts = defaultdict(int)
        unique_by_category = defaultdict(set)
        for entity in unique_entities_list:
            entity_counts[entity.category] += 1
            unique_by_category[entity.category].add(entity.text.lower())

        return EntityExtractionResult(
            entities=unique_entities_list,
            relations=relations,
            entity_counts=dict(entity_counts),
            unique_entities=dict(unique_by_category)
        )

    def _extract_spacy_entities(
        self,
        text: str,
        context_window: int
    ) -> List[ExtractedEntity]:
        """Extract entities using spaCy NER."""
        entities = []
        doc = self.nlp(text)

        # Map spaCy labels to our categories
        label_mapping = {
            'ORG': EntityCategory.ORGANIZATION,
            'GPE': EntityCategory.GEOGRAPHY,
            'LOC': EntityCategory.GEOGRAPHY,
            'PERSON': EntityCategory.PERSON,
            'MONEY': EntityCategory.MONEY,
            'PERCENT': EntityCategory.PERCENTAGE,
            'DATE': EntityCategory.DATE,
            'PRODUCT': EntityCategory.PRODUCT,
            'NORP': EntityCategory.GEOGRAPHY  # Nationalities, religious groups
        }

        for ent in doc.ents:
            if ent.label_ not in label_mapping:
                continue

            category = label_mapping[ent.label_]

            # Get context
            start = max(0, ent.start_char - context_window)
            end = min(len(text), ent.end_char + context_window)
            context = text[start:end]

            entities.append(ExtractedEntity(
                text=ent.text,
                category=category,
                label=ent.label_,
                start_char=ent.start_char,
                end_char=ent.end_char,
                confidence=0.85,  # spaCy NER confidence
                context=context,
                normalized_text=ent.text.strip()
            ))

        return entities

    def _extract_pattern_entities(
        self,
        text: str,
        context_window: int
    ) -> List[ExtractedEntity]:
        """Extract entities using regex patterns."""
        entities = []

        pattern_configs = [
            (self.COMPETITOR_PATTERNS, EntityCategory.COMPETITOR),
            (self.ACQUISITION_PATTERNS, EntityCategory.ACQUISITION_TARGET),
            (self.PRODUCT_PATTERNS, EntityCategory.PRODUCT),
            (self.TECHNOLOGY_PATTERNS, EntityCategory.TECHNOLOGY),
            (self.MARKET_PATTERNS, EntityCategory.MARKET_SEGMENT)
        ]

        for patterns, category in pattern_configs:
            for pattern in patterns:
                for match in re.finditer(pattern, text, re.IGNORECASE):
                    matched_text = match.group(1) if match.groups() else match.group(0)
                    matched_text = clean_text(matched_text)

                    if len(matched_text) < 2 or len(matched_text) > 100:
                        continue

                    # Get context
                    start = max(0, match.start() - context_window)
                    end = min(len(text), match.end() + context_window)
                    context = text[start:end]

                    entities.append(ExtractedEntity(
                        text=matched_text,
                        category=category,
                        label=f"PATTERN_{category.value.upper()}",
                        start_char=match.start(),
                        end_char=match.end(),
                        confidence=0.7,
                        context=context,
                        metadata={'pattern': pattern}
                    ))

        return entities

    def _deduplicate_entities(
        self,
        entities: List[ExtractedEntity]
    ) -> List[ExtractedEntity]:
        """Remove duplicate entities, keeping highest confidence."""
        unique = {}

        for entity in entities:
            key = (entity.text.lower(), entity.category)
            if key not in unique or entity.confidence > unique[key].confidence:
                unique[key] = entity

        return list(unique.values())

    def _extract_relations(
        self,
        text: str,
        entities: List[ExtractedEntity]
    ) -> List[EntityRelation]:
        """Extract relations between entities."""
        relations = []
        doc = self.nlp(text)

        # Relation patterns
        relation_patterns = [
            (r'(\w+)\s+acquired\s+(\w+)', 'ACQUIRED'),
            (r'(\w+)\s+partnered with\s+(\w+)', 'PARTNERED_WITH'),
            (r'(\w+)\s+competes with\s+(\w+)', 'COMPETES_WITH'),
            (r'(\w+)\s+entered\s+(\w+)\s+market', 'ENTERED_MARKET'),
            (r'(\w+)\s+launched\s+(\w+)', 'LAUNCHED'),
        ]

        # Create entity lookup
        entity_texts = {e.text.lower(): e for e in entities}

        for pattern, relation_type in relation_patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                source_text = match.group(1).lower()
                target_text = match.group(2).lower()

                source_entity = entity_texts.get(source_text)
                target_entity = entity_texts.get(target_text)

                if source_entity and target_entity:
                    relations.append(EntityRelation(
                        source_entity=source_entity,
                        target_entity=target_entity,
                        relation_type=relation_type,
                        confidence=0.7,
                        context=match.group(0)
                    ))

        return relations

    def extract_competitors(
        self,
        text: str,
        company_name: Optional[str] = None
    ) -> List[ExtractedEntity]:
        """
        Extract competitor mentions from text.

        Args:
            text: Input text.
            company_name: Name of the company to exclude.

        Returns:
            List of competitor entities.
        """
        result = self.extract(text)
        competitors = [
            e for e in result.entities
            if e.category in [EntityCategory.COMPETITOR, EntityCategory.ORGANIZATION]
        ]

        # Filter out the company itself
        if company_name:
            company_lower = company_name.lower()
            competitors = [
                c for c in competitors
                if company_lower not in c.text.lower()
            ]

        return competitors

    def extract_geographic_markets(self, text: str) -> List[ExtractedEntity]:
        """
        Extract geographic market mentions.

        Args:
            text: Input text.

        Returns:
            List of geography entities.
        """
        result = self.extract(text)
        return [
            e for e in result.entities
            if e.category == EntityCategory.GEOGRAPHY
        ]

    def extract_products_and_technologies(
        self,
        text: str
    ) -> Tuple[List[ExtractedEntity], List[ExtractedEntity]]:
        """
        Extract product and technology mentions.

        Args:
            text: Input text.

        Returns:
            Tuple of (products, technologies).
        """
        result = self.extract(text)
        products = [e for e in result.entities if e.category == EntityCategory.PRODUCT]
        technologies = [e for e in result.entities if e.category == EntityCategory.TECHNOLOGY]
        return products, technologies

    def extract_financial_entities(self, text: str) -> Dict[str, List[ExtractedEntity]]:
        """
        Extract financial entities (money, percentages).

        Args:
            text: Input text.

        Returns:
            Dictionary with 'money' and 'percentage' keys.
        """
        result = self.extract(text)
        return {
            'money': [e for e in result.entities if e.category == EntityCategory.MONEY],
            'percentage': [e for e in result.entities if e.category == EntityCategory.PERCENTAGE]
        }

    def build_entity_graph(
        self,
        entities: List[ExtractedEntity],
        relations: List[EntityRelation]
    ) -> Dict[str, Any]:
        """
        Build a knowledge graph from entities and relations.

        Args:
            entities: List of entities.
            relations: List of relations.

        Returns:
            Graph data structure.
        """
        nodes = []
        edges = []

        # Add entity nodes
        entity_to_id = {}
        for i, entity in enumerate(entities):
            node_id = f"entity_{i}"
            entity_to_id[(entity.text.lower(), entity.category)] = node_id
            nodes.append({
                'id': node_id,
                'label': entity.text,
                'category': entity.category.value,
                'confidence': entity.confidence
            })

        # Add relation edges
        for relation in relations:
            source_key = (relation.source_entity.text.lower(), relation.source_entity.category)
            target_key = (relation.target_entity.text.lower(), relation.target_entity.category)

            source_id = entity_to_id.get(source_key)
            target_id = entity_to_id.get(target_key)

            if source_id and target_id:
                edges.append({
                    'source': source_id,
                    'target': target_id,
                    'relation': relation.relation_type,
                    'confidence': relation.confidence
                })

        return {
            'nodes': nodes,
            'edges': edges,
            'node_count': len(nodes),
            'edge_count': len(edges)
        }


class CompetitorAnalyzer:
    """
    Specialized analyzer for competitor identification and analysis.
    """

    def __init__(self):
        self.extractor = EntityExtractor()
        self._known_companies: Set[str] = set()

    def load_known_companies(self, companies: List[str]) -> None:
        """Load list of known companies for better matching."""
        self._known_companies = {c.lower() for c in companies}

    def analyze_competitive_landscape(
        self,
        document_text: str,
        company_name: str
    ) -> Dict[str, Any]:
        """
        Analyze competitive landscape from document.

        Args:
            document_text: Document text.
            company_name: Name of the company being analyzed.

        Returns:
            Analysis results.
        """
        # Extract competitors
        competitors = self.extractor.extract_competitors(document_text, company_name)

        # Look for competitive positioning statements
        positioning_patterns = [
            r'(?:market )?leader',
            r'competitive advantage',
            r'differentiat(?:e|ion|ing)',
            r'unique(?:ly)? position(?:ed)?',
            r'best-in-class',
            r'industry-leading'
        ]

        positioning_statements = []
        for pattern in positioning_patterns:
            matches = re.finditer(pattern, document_text, re.IGNORECASE)
            for match in matches:
                start = max(0, match.start() - 100)
                end = min(len(document_text), match.end() + 100)
                positioning_statements.append({
                    'match': match.group(0),
                    'context': document_text[start:end]
                })

        # Count competitor mentions
        competitor_counts = defaultdict(int)
        for comp in competitors:
            competitor_counts[comp.text.lower()] += 1

        return {
            'competitors': [c.text for c in competitors],
            'competitor_counts': dict(competitor_counts),
            'unique_competitors': len(set(c.text.lower() for c in competitors)),
            'positioning_statements': positioning_statements[:10],
            'competitive_intensity': len(competitors)
        }


def extract_entities(text: str) -> EntityExtractionResult:
    """
    Convenience function to extract entities from text.

    Args:
        text: Input text.

    Returns:
        EntityExtractionResult.
    """
    extractor = EntityExtractor()
    return extractor.extract(text)
