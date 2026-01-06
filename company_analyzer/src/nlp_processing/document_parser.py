"""
Document Parser Module

This module provides functionality for parsing and chunking corporate documents,
extracting relevant sections, and preprocessing text for further NLP analysis.
"""

import re
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum

from loguru import logger

from ..utils.config import config
from ..utils.helpers import clean_text, remove_boilerplate, chunk_text, generate_hash


class SectionType(Enum):
    """Types of document sections commonly found in corporate filings."""
    BUSINESS = "business"
    RISK_FACTORS = "risk_factors"
    MDA = "mda"  # Management Discussion and Analysis
    STRATEGY = "strategy"
    FINANCIAL_STATEMENTS = "financial_statements"
    NOTES = "notes"
    LEGAL_PROCEEDINGS = "legal_proceedings"
    EXECUTIVE_COMPENSATION = "executive_compensation"
    CORPORATE_GOVERNANCE = "governance"
    FORWARD_LOOKING = "forward_looking"
    UNKNOWN = "unknown"


@dataclass
class DocumentSection:
    """Represents a section of a document."""

    section_type: SectionType
    title: str
    content: str
    start_position: int
    end_position: int
    confidence: float
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def word_count(self) -> int:
        """Get word count of section content."""
        return len(self.content.split())

    @property
    def character_count(self) -> int:
        """Get character count of section content."""
        return len(self.content)


@dataclass
class ParsedDocument:
    """Represents a fully parsed document."""

    original_content: str
    cleaned_content: str
    sections: List[DocumentSection]
    chunks: List[str]
    metadata: Dict[str, Any]
    content_hash: str

    @property
    def section_types(self) -> List[SectionType]:
        """Get list of section types found."""
        return [s.section_type for s in self.sections]

    def get_section(self, section_type: SectionType) -> Optional[DocumentSection]:
        """Get a specific section by type."""
        for section in self.sections:
            if section.section_type == section_type:
                return section
        return None

    def get_sections_by_type(self, section_type: SectionType) -> List[DocumentSection]:
        """Get all sections of a specific type."""
        return [s for s in self.sections if s.section_type == section_type]


class DocumentParser:
    """
    Parser for corporate documents like 10-K, 10-Q, and annual reports.

    Provides functionality to:
    - Clean and preprocess document text
    - Identify and extract document sections
    - Chunk documents for embedding
    - Extract forward-looking statements

    Example:
        >>> parser = DocumentParser()
        >>> parsed = parser.parse("Full document text here...")
        >>> risk_section = parsed.get_section(SectionType.RISK_FACTORS)
    """

    # Section identification patterns
    SECTION_PATTERNS = {
        SectionType.BUSINESS: [
            r'(?:^|\n)\s*(?:item\s*1\.?\s*)?business\s*(?:\n|$)',
            r'(?:^|\n)\s*description of (?:the )?business',
            r'(?:^|\n)\s*our business\s*(?:\n|$)',
            r'(?:^|\n)\s*business overview\s*(?:\n|$)'
        ],
        SectionType.RISK_FACTORS: [
            r'(?:^|\n)\s*(?:item\s*1a\.?\s*)?risk factors\s*(?:\n|$)',
            r'(?:^|\n)\s*risks and uncertainties',
            r'(?:^|\n)\s*principal risks',
            r'(?:^|\n)\s*risk management\s*(?:\n|$)'
        ],
        SectionType.MDA: [
            r"(?:^|\n)\s*(?:item\s*7\.?\s*)?management'?s discussion and analysis",
            r'(?:^|\n)\s*md&a\s*(?:\n|$)',
            r'(?:^|\n)\s*management discussion',
            r'(?:^|\n)\s*operating and financial review'
        ],
        SectionType.STRATEGY: [
            r'(?:^|\n)\s*(?:our )?strateg(?:y|ic)\s+(?:overview|priorities|direction)',
            r'(?:^|\n)\s*business strategy\s*(?:\n|$)',
            r'(?:^|\n)\s*strategic initiatives',
            r'(?:^|\n)\s*growth strategy\s*(?:\n|$)'
        ],
        SectionType.FINANCIAL_STATEMENTS: [
            r'(?:^|\n)\s*consolidated financial statements',
            r'(?:^|\n)\s*financial statements and supplementary data',
            r'(?:^|\n)\s*audited financial statements'
        ],
        SectionType.NOTES: [
            r'(?:^|\n)\s*notes to (?:consolidated )?financial statements',
            r'(?:^|\n)\s*notes to the financial statements'
        ],
        SectionType.LEGAL_PROCEEDINGS: [
            r'(?:^|\n)\s*(?:item\s*3\.?\s*)?legal proceedings',
            r'(?:^|\n)\s*litigation\s*(?:\n|$)',
            r'(?:^|\n)\s*contingencies and commitments'
        ],
        SectionType.EXECUTIVE_COMPENSATION: [
            r'(?:^|\n)\s*executive compensation',
            r'(?:^|\n)\s*compensation discussion',
            r'(?:^|\n)\s*named executive officers'
        ],
        SectionType.CORPORATE_GOVERNANCE: [
            r'(?:^|\n)\s*corporate governance',
            r'(?:^|\n)\s*governance and board',
            r'(?:^|\n)\s*board of directors'
        ],
        SectionType.FORWARD_LOOKING: [
            r'(?:^|\n)\s*forward-looking statements',
            r'(?:^|\n)\s*cautionary (?:note|statement)',
            r'(?:^|\n)\s*safe harbor'
        ]
    }

    # Forward-looking statement indicators
    FORWARD_LOOKING_INDICATORS = [
        r'\bwill\b', r'\bexpect(?:s|ed)?\b', r'\banticipate(?:s|d)?\b',
        r'\bbelieve(?:s|d)?\b', r'\bestimate(?:s|d)?\b', r'\bintend(?:s|ed)?\b',
        r'\bplan(?:s|ned)?\b', r'\bproject(?:s|ed)?\b', r'\bforecast(?:s|ed)?\b',
        r'\bshould\b', r'\bcould\b', r'\bmay\b', r'\bmight\b',
        r'\bseek(?:s|ing)?\b', r'\btarget(?:s|ed)?\b', r'\bgoal\b',
        r'\bopportunity\b', r'\bpotential\b', r'\blikely\b'
    ]

    def __init__(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None
    ):
        """
        Initialize the document parser.

        Args:
            chunk_size: Size of text chunks in characters.
            chunk_overlap: Overlap between chunks in characters.
        """
        self.chunk_size = chunk_size or config.nlp.chunk_size
        self.chunk_overlap = chunk_overlap or config.nlp.chunk_overlap

    def parse(
        self,
        content: str,
        extract_sections: bool = True,
        create_chunks: bool = True,
        clean: bool = True
    ) -> ParsedDocument:
        """
        Parse a document into structured components.

        Args:
            content: Raw document text.
            extract_sections: Whether to identify and extract sections.
            create_chunks: Whether to create text chunks for embedding.
            clean: Whether to clean the text.

        Returns:
            ParsedDocument object.
        """
        original_content = content

        # Clean content
        if clean:
            cleaned_content = self._clean_document(content)
        else:
            cleaned_content = content

        # Extract sections
        sections = []
        if extract_sections:
            sections = self._extract_sections(cleaned_content)

        # Create chunks
        chunks = []
        if create_chunks:
            chunks = self._create_chunks(cleaned_content)

        content_hash = generate_hash(cleaned_content)

        return ParsedDocument(
            original_content=original_content,
            cleaned_content=cleaned_content,
            sections=sections,
            chunks=chunks,
            metadata={
                'original_length': len(original_content),
                'cleaned_length': len(cleaned_content),
                'num_sections': len(sections),
                'num_chunks': len(chunks)
            },
            content_hash=content_hash
        )

    def _clean_document(self, content: str) -> str:
        """Clean and preprocess document text."""
        # Remove common boilerplate
        content = remove_boilerplate(content)

        # Clean text
        content = clean_text(
            content,
            lowercase=False,
            remove_special_chars=False,
            remove_extra_whitespace=True,
            normalize_unicode=True
        )

        # Remove excessive newlines
        content = re.sub(r'\n{3,}', '\n\n', content)

        # Remove page headers/footers (common patterns)
        content = re.sub(r'^.*?Page \d+ of \d+.*?$', '', content, flags=re.MULTILINE)

        return content.strip()

    def _extract_sections(self, content: str) -> List[DocumentSection]:
        """Extract and identify document sections."""
        sections = []
        content_lower = content.lower()

        # Find all section matches
        section_matches = []
        for section_type, patterns in self.SECTION_PATTERNS.items():
            for pattern in patterns:
                for match in re.finditer(pattern, content_lower, re.IGNORECASE | re.MULTILINE):
                    section_matches.append({
                        'type': section_type,
                        'start': match.start(),
                        'title': match.group().strip(),
                        'pattern': pattern
                    })

        # Sort by position
        section_matches.sort(key=lambda x: x['start'])

        # Remove duplicates (same type at similar positions)
        filtered_matches = []
        for match in section_matches:
            if not filtered_matches:
                filtered_matches.append(match)
            else:
                last = filtered_matches[-1]
                # Skip if same type and within 100 chars
                if match['type'] != last['type'] or match['start'] - last['start'] > 100:
                    filtered_matches.append(match)

        # Create sections with boundaries
        for i, match in enumerate(filtered_matches):
            # Find end of section (start of next section or end of document)
            if i + 1 < len(filtered_matches):
                end = filtered_matches[i + 1]['start']
            else:
                end = len(content)

            section_content = content[match['start']:end].strip()

            # Skip very short sections
            if len(section_content) < 100:
                continue

            sections.append(DocumentSection(
                section_type=match['type'],
                title=match['title'],
                content=section_content,
                start_position=match['start'],
                end_position=end,
                confidence=0.8,  # Could be refined based on pattern specificity
                metadata={'pattern': match['pattern']}
            ))

        return sections

    def _create_chunks(self, content: str) -> List[str]:
        """Create overlapping chunks for embedding."""
        return chunk_text(
            content,
            chunk_size=self.chunk_size,
            overlap=self.chunk_overlap
        )

    def extract_forward_looking_statements(
        self,
        content: str,
        context_window: int = 200
    ) -> List[Dict[str, Any]]:
        """
        Extract forward-looking statements from text.

        Args:
            content: Document text.
            context_window: Characters of context around each statement.

        Returns:
            List of statement dictionaries with text and metadata.
        """
        statements = []
        sentences = self._split_sentences(content)

        for i, sentence in enumerate(sentences):
            sentence_lower = sentence.lower()

            # Check for forward-looking indicators
            indicators_found = []
            for indicator in self.FORWARD_LOOKING_INDICATORS:
                if re.search(indicator, sentence_lower):
                    indicators_found.append(indicator.replace('\\b', ''))

            if len(indicators_found) >= 2:  # At least 2 indicators
                # Get context
                start_idx = max(0, i - 1)
                end_idx = min(len(sentences), i + 2)
                context = ' '.join(sentences[start_idx:end_idx])

                statements.append({
                    'statement': sentence,
                    'context': context,
                    'indicators': indicators_found,
                    'indicator_count': len(indicators_found),
                    'position': i
                })

        return statements

    def extract_key_paragraphs(
        self,
        content: str,
        keywords: List[str],
        context_sentences: int = 2
    ) -> List[Dict[str, str]]:
        """
        Extract paragraphs containing specific keywords.

        Args:
            content: Document text.
            keywords: Keywords to search for.
            context_sentences: Sentences of context to include.

        Returns:
            List of paragraph dictionaries.
        """
        paragraphs = []
        sentences = self._split_sentences(content)
        keywords_lower = [k.lower() for k in keywords]

        for i, sentence in enumerate(sentences):
            sentence_lower = sentence.lower()

            matched_keywords = [k for k in keywords_lower if k in sentence_lower]
            if matched_keywords:
                # Get context
                start_idx = max(0, i - context_sentences)
                end_idx = min(len(sentences), i + context_sentences + 1)
                context = ' '.join(sentences[start_idx:end_idx])

                paragraphs.append({
                    'sentence': sentence,
                    'context': context,
                    'keywords': matched_keywords,
                    'position': i
                })

        return paragraphs

    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        # Simple sentence splitting
        sentence_endings = r'(?<=[.!?])\s+'
        sentences = re.split(sentence_endings, text)
        return [s.strip() for s in sentences if s.strip()]

    def extract_numerical_facts(self, content: str) -> List[Dict[str, Any]]:
        """
        Extract numerical facts and figures from text.

        Args:
            content: Document text.

        Returns:
            List of fact dictionaries.
        """
        facts = []

        # Patterns for common numerical expressions
        patterns = [
            # Currency amounts
            (r'\$[\d,]+(?:\.\d+)?\s*(?:billion|million|thousand|B|M|K)?',
             'currency'),
            # Percentages
            (r'[\d.]+\s*%', 'percentage'),
            # Growth rates
            (r'(?:grew|increased|decreased|declined)\s+(?:by\s+)?[\d.]+\s*%',
             'growth_rate'),
            # Years
            (r'(?:FY|fiscal year|year)\s*\d{4}', 'fiscal_year'),
            # Employee counts
            (r'(?:approximately\s+)?[\d,]+\s+employees', 'employees')
        ]

        sentences = self._split_sentences(content)

        for sentence in sentences:
            for pattern, fact_type in patterns:
                matches = re.findall(pattern, sentence, re.IGNORECASE)
                for match in matches:
                    facts.append({
                        'value': match,
                        'type': fact_type,
                        'context': sentence,
                        'raw_match': match
                    })

        return facts

    def get_section_summary(
        self,
        section: DocumentSection,
        max_sentences: int = 5
    ) -> str:
        """
        Get a summary of a document section (first N sentences).

        Args:
            section: DocumentSection object.
            max_sentences: Maximum sentences to include.

        Returns:
            Summary text.
        """
        sentences = self._split_sentences(section.content)
        summary_sentences = sentences[:max_sentences]
        return ' '.join(summary_sentences)

    def compare_section_length(
        self,
        doc_a: ParsedDocument,
        doc_b: ParsedDocument
    ) -> Dict[str, Dict[str, int]]:
        """
        Compare section lengths between two documents.

        Args:
            doc_a: First parsed document.
            doc_b: Second parsed document.

        Returns:
            Dictionary of section comparisons.
        """
        comparison = {}

        all_types = set(doc_a.section_types) | set(doc_b.section_types)

        for section_type in all_types:
            section_a = doc_a.get_section(section_type)
            section_b = doc_b.get_section(section_type)

            comparison[section_type.value] = {
                'doc_a_words': section_a.word_count if section_a else 0,
                'doc_b_words': section_b.word_count if section_b else 0,
                'doc_a_chars': section_a.character_count if section_a else 0,
                'doc_b_chars': section_b.character_count if section_b else 0,
                'present_in_a': section_a is not None,
                'present_in_b': section_b is not None
            }

        return comparison


def parse_document(
    content: str,
    extract_sections: bool = True,
    create_chunks: bool = True
) -> ParsedDocument:
    """
    Convenience function to parse a document.

    Args:
        content: Document text.
        extract_sections: Whether to extract sections.
        create_chunks: Whether to create chunks.

    Returns:
        ParsedDocument object.
    """
    parser = DocumentParser()
    return parser.parse(content, extract_sections, create_chunks)


def extract_strategy_section(pdf_content: str) -> Tuple[Optional[str], float]:
    """
    Extract the Strategy section from a document.

    Args:
        pdf_content: Full document text.

    Returns:
        Tuple of (section text, confidence score).
    """
    parser = DocumentParser()
    parsed = parser.parse(pdf_content)

    strategy_section = parsed.get_section(SectionType.STRATEGY)
    if strategy_section:
        return strategy_section.content, strategy_section.confidence

    # Try MDA as fallback (often contains strategy discussion)
    mda_section = parsed.get_section(SectionType.MDA)
    if mda_section:
        # Look for strategy-related paragraphs within MDA
        strategy_keywords = ['strategy', 'strategic', 'initiative', 'priority', 'goal']
        paragraphs = parser.extract_key_paragraphs(
            mda_section.content,
            strategy_keywords,
            context_sentences=3
        )
        if paragraphs:
            strategy_text = '\n\n'.join(p['context'] for p in paragraphs)
            return strategy_text, 0.6

    return None, 0.0
