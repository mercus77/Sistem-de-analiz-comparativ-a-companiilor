"""
Sentiment Analyzer Module

This module provides sentiment analysis capabilities for corporate documents,
with special focus on forward-looking statements and management tone.
"""

import re
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum
from collections import defaultdict

import numpy as np
from loguru import logger

try:
    from transformers import pipeline, AutoModelForSequenceClassification, AutoTokenizer
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    logger.warning("Transformers not available. Install with: pip install transformers")

from ..utils.config import config
from ..utils.helpers import clean_text


class SentimentLabel(Enum):
    """Sentiment labels."""
    VERY_POSITIVE = "very_positive"
    POSITIVE = "positive"
    NEUTRAL = "neutral"
    NEGATIVE = "negative"
    VERY_NEGATIVE = "very_negative"


class ToneCategory(Enum):
    """Management tone categories."""
    OPTIMISTIC = "optimistic"
    CONFIDENT = "confident"
    CAUTIOUS = "cautious"
    DEFENSIVE = "defensive"
    UNCERTAIN = "uncertain"
    NEUTRAL = "neutral"


@dataclass
class SentimentResult:
    """Result of sentiment analysis on a text segment."""

    text: str
    sentiment_score: float  # -1 to 1
    sentiment_label: SentimentLabel
    confidence: float
    tone: Optional[ToneCategory] = None
    is_forward_looking: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DocumentSentimentAnalysis:
    """Complete sentiment analysis of a document."""

    overall_sentiment: float
    overall_label: SentimentLabel
    overall_tone: ToneCategory
    section_sentiments: Dict[str, float]
    forward_looking_sentiment: Optional[float]
    segment_results: List[SentimentResult]
    sentiment_distribution: Dict[SentimentLabel, int]
    tone_indicators: Dict[ToneCategory, int]
    key_phrases: Dict[str, List[str]]
    metadata: Dict[str, Any] = field(default_factory=dict)


class SentimentAnalyzer:
    """
    Sentiment analyzer for corporate documents.

    Provides functionality to:
    - Analyze overall document sentiment
    - Identify management tone (optimistic, cautious, defensive)
    - Analyze forward-looking statement sentiment
    - Compare sentiment between documents

    Example:
        >>> analyzer = SentimentAnalyzer()
        >>> result = analyzer.analyze("We expect strong growth in 2024...")
        >>> print(result.sentiment_label)
    """

    # Word lists for lexicon-based analysis
    POSITIVE_WORDS = {
        'strong', 'growth', 'increase', 'improve', 'positive', 'success',
        'opportunity', 'advantage', 'benefit', 'gain', 'profit', 'exceed',
        'outperform', 'achieve', 'accomplish', 'expand', 'innovation',
        'leading', 'excellent', 'robust', 'momentum', 'progress', 'confidence',
        'optimistic', 'favorable', 'strength', 'resilient', 'record'
    }

    NEGATIVE_WORDS = {
        'weak', 'decline', 'decrease', 'loss', 'negative', 'fail', 'risk',
        'challenge', 'threat', 'concern', 'uncertainty', 'adverse', 'difficult',
        'problem', 'downturn', 'headwind', 'pressure', 'volatile', 'cautious',
        'disappointing', 'underperform', 'miss', 'shortfall', 'restructuring',
        'impairment', 'litigation', 'regulatory', 'competitive'
    }

    # Tone indicators
    TONE_INDICATORS = {
        ToneCategory.OPTIMISTIC: [
            'confident', 'optimistic', 'excited', 'enthusiastic', 'promising',
            'expect growth', 'strong outlook', 'well-positioned', 'positive momentum'
        ],
        ToneCategory.CONFIDENT: [
            'confident', 'certain', 'committed', 'determined', 'proven',
            'track record', 'demonstrated', 'established', 'leadership'
        ],
        ToneCategory.CAUTIOUS: [
            'cautious', 'prudent', 'careful', 'measured', 'conservative',
            'uncertainty', 'volatile', 'monitoring', 'remains to be seen'
        ],
        ToneCategory.DEFENSIVE: [
            'despite', 'although', 'however', 'nevertheless', 'notwithstanding',
            'challenging environment', 'headwinds', 'pressure', 'defensive'
        ],
        ToneCategory.UNCERTAIN: [
            'uncertain', 'unclear', 'unpredictable', 'volatile', 'risk',
            'may', 'might', 'could', 'possible', 'potential'
        ]
    }

    # Forward-looking indicators
    FORWARD_LOOKING_PATTERNS = [
        r'\bwill\b', r'\bexpect\w*\b', r'\banticipate\w*\b',
        r'\bbelieve\w*\b', r'\bestimate\w*\b', r'\bforecast\w*\b',
        r'\bproject\w*\b', r'\boutlook\b', r'\bguidance\b',
        r'\btarget\w*\b', r'\bgoal\w*\b', r'\bplan\w*\b'
    ]

    def __init__(self, use_transformers: bool = True):
        """
        Initialize the sentiment analyzer.

        Args:
            use_transformers: Whether to use transformer models.
        """
        self.use_transformers = use_transformers and TRANSFORMERS_AVAILABLE
        self._sentiment_pipeline = None

    @property
    def sentiment_pipeline(self):
        """Lazy load sentiment pipeline."""
        if self._sentiment_pipeline is None and self.use_transformers:
            try:
                self._sentiment_pipeline = pipeline(
                    "sentiment-analysis",
                    model="distilbert-base-uncased-finetuned-sst-2-english",
                    device=-1  # CPU
                )
                logger.info("Loaded transformer sentiment model")
            except Exception as e:
                logger.warning(f"Failed to load transformer model: {e}")
                self._sentiment_pipeline = None
        return self._sentiment_pipeline

    def analyze(
        self,
        text: str,
        analyze_tone: bool = True,
        check_forward_looking: bool = True
    ) -> SentimentResult:
        """
        Analyze sentiment of a text segment.

        Args:
            text: Input text.
            analyze_tone: Whether to analyze management tone.
            check_forward_looking: Whether to check for forward-looking statements.

        Returns:
            SentimentResult object.
        """
        # Determine if forward-looking
        is_forward_looking = False
        if check_forward_looking:
            is_forward_looking = self._is_forward_looking(text)

        # Get sentiment score
        if self.sentiment_pipeline:
            sentiment_score, confidence = self._analyze_transformer(text)
        else:
            sentiment_score, confidence = self._analyze_lexicon(text)

        # Determine label
        sentiment_label = self._score_to_label(sentiment_score)

        # Analyze tone
        tone = None
        if analyze_tone:
            tone = self._analyze_tone(text)

        return SentimentResult(
            text=text,
            sentiment_score=sentiment_score,
            sentiment_label=sentiment_label,
            confidence=confidence,
            tone=tone,
            is_forward_looking=is_forward_looking
        )

    def analyze_document(
        self,
        text: str,
        sections: Optional[Dict[str, str]] = None
    ) -> DocumentSentimentAnalysis:
        """
        Analyze sentiment of an entire document.

        Args:
            text: Full document text.
            sections: Optional dictionary of section_name -> section_text.

        Returns:
            DocumentSentimentAnalysis object.
        """
        # Split into sentences for granular analysis
        sentences = self._split_sentences(text)

        # Analyze each sentence
        segment_results = []
        forward_looking_scores = []
        sentiment_distribution = defaultdict(int)
        tone_indicators = defaultdict(int)

        for sentence in sentences:
            if len(sentence.strip()) < 10:
                continue

            result = self.analyze(sentence)
            segment_results.append(result)
            sentiment_distribution[result.sentiment_label] += 1

            if result.tone:
                tone_indicators[result.tone] += 1

            if result.is_forward_looking:
                forward_looking_scores.append(result.sentiment_score)

        # Calculate overall metrics
        if segment_results:
            overall_sentiment = np.mean([r.sentiment_score for r in segment_results])
        else:
            overall_sentiment = 0.0

        overall_label = self._score_to_label(overall_sentiment)
        overall_tone = max(tone_indicators.items(), key=lambda x: x[1])[0] if tone_indicators else ToneCategory.NEUTRAL

        # Analyze sections if provided
        section_sentiments = {}
        if sections:
            for section_name, section_text in sections.items():
                section_result = self.analyze(section_text)
                section_sentiments[section_name] = section_result.sentiment_score

        # Forward-looking sentiment
        forward_looking_sentiment = np.mean(forward_looking_scores) if forward_looking_scores else None

        # Extract key phrases
        key_phrases = self._extract_key_phrases(text)

        return DocumentSentimentAnalysis(
            overall_sentiment=float(overall_sentiment),
            overall_label=overall_label,
            overall_tone=overall_tone,
            section_sentiments=section_sentiments,
            forward_looking_sentiment=forward_looking_sentiment,
            segment_results=segment_results,
            sentiment_distribution=dict(sentiment_distribution),
            tone_indicators=dict(tone_indicators),
            key_phrases=key_phrases,
            metadata={
                'num_sentences': len(sentences),
                'num_forward_looking': len(forward_looking_scores)
            }
        )

    def _analyze_transformer(self, text: str) -> Tuple[float, float]:
        """Analyze sentiment using transformer model."""
        # Truncate long texts
        max_length = 512
        if len(text) > max_length * 4:
            text = text[:max_length * 4]

        try:
            result = self.sentiment_pipeline(text[:512])[0]
            label = result['label']
            score = result['score']

            # Convert to -1 to 1 scale
            if label == 'POSITIVE':
                sentiment_score = score
            else:
                sentiment_score = -score

            return sentiment_score, score

        except Exception as e:
            logger.debug(f"Transformer analysis failed: {e}")
            return self._analyze_lexicon(text)

    def _analyze_lexicon(self, text: str) -> Tuple[float, float]:
        """Analyze sentiment using lexicon-based approach."""
        text_lower = text.lower()
        words = set(re.findall(r'\b\w+\b', text_lower))

        positive_count = len(words & self.POSITIVE_WORDS)
        negative_count = len(words & self.NEGATIVE_WORDS)
        total = positive_count + negative_count

        if total == 0:
            return 0.0, 0.5

        sentiment_score = (positive_count - negative_count) / total
        confidence = min(total / 10, 1.0)  # More words = higher confidence

        return sentiment_score, confidence

    def _score_to_label(self, score: float) -> SentimentLabel:
        """Convert sentiment score to label."""
        if score >= 0.5:
            return SentimentLabel.VERY_POSITIVE
        elif score >= 0.1:
            return SentimentLabel.POSITIVE
        elif score <= -0.5:
            return SentimentLabel.VERY_NEGATIVE
        elif score <= -0.1:
            return SentimentLabel.NEGATIVE
        else:
            return SentimentLabel.NEUTRAL

    def _analyze_tone(self, text: str) -> ToneCategory:
        """Analyze management tone in text."""
        text_lower = text.lower()
        tone_scores = defaultdict(int)

        for tone, indicators in self.TONE_INDICATORS.items():
            for indicator in indicators:
                if indicator in text_lower:
                    tone_scores[tone] += 1

        if tone_scores:
            return max(tone_scores.items(), key=lambda x: x[1])[0]
        return ToneCategory.NEUTRAL

    def _is_forward_looking(self, text: str) -> bool:
        """Check if text contains forward-looking statements."""
        for pattern in self.FORWARD_LOOKING_PATTERNS:
            if re.search(pattern, text, re.IGNORECASE):
                return True
        return False

    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]

    def _extract_key_phrases(self, text: str) -> Dict[str, List[str]]:
        """Extract key positive and negative phrases."""
        sentences = self._split_sentences(text)

        positive_phrases = []
        negative_phrases = []

        for sentence in sentences:
            sentence_lower = sentence.lower()

            # Check for positive indicators
            positive_count = sum(1 for w in self.POSITIVE_WORDS if w in sentence_lower)
            negative_count = sum(1 for w in self.NEGATIVE_WORDS if w in sentence_lower)

            if positive_count > negative_count and positive_count >= 2:
                positive_phrases.append(sentence[:150])
            elif negative_count > positive_count and negative_count >= 2:
                negative_phrases.append(sentence[:150])

        return {
            'positive': positive_phrases[:5],
            'negative': negative_phrases[:5]
        }

    def compare_sentiment(
        self,
        text_a: str,
        text_b: str
    ) -> Dict[str, Any]:
        """
        Compare sentiment between two texts.

        Args:
            text_a: First text.
            text_b: Second text.

        Returns:
            Comparison results.
        """
        analysis_a = self.analyze_document(text_a)
        analysis_b = self.analyze_document(text_b)

        sentiment_diff = analysis_a.overall_sentiment - analysis_b.overall_sentiment

        # Determine which is more positive/negative
        more_positive = 'A' if sentiment_diff > 0 else 'B' if sentiment_diff < 0 else 'Equal'

        return {
            'sentiment_a': analysis_a.overall_sentiment,
            'sentiment_b': analysis_b.overall_sentiment,
            'sentiment_difference': sentiment_diff,
            'more_positive': more_positive,
            'label_a': analysis_a.overall_label.value,
            'label_b': analysis_b.overall_label.value,
            'tone_a': analysis_a.overall_tone.value,
            'tone_b': analysis_b.overall_tone.value,
            'forward_looking_a': analysis_a.forward_looking_sentiment,
            'forward_looking_b': analysis_b.forward_looking_sentiment,
            'key_phrases_a': analysis_a.key_phrases,
            'key_phrases_b': analysis_b.key_phrases
        }

    def analyze_forward_looking_statements(
        self,
        text: str
    ) -> Dict[str, Any]:
        """
        Specifically analyze forward-looking statements.

        Args:
            text: Document text.

        Returns:
            Analysis of forward-looking statements.
        """
        sentences = self._split_sentences(text)

        forward_looking_statements = []
        for sentence in sentences:
            if self._is_forward_looking(sentence):
                result = self.analyze(sentence, check_forward_looking=False)
                forward_looking_statements.append({
                    'text': sentence,
                    'sentiment': result.sentiment_score,
                    'label': result.sentiment_label.value,
                    'tone': result.tone.value if result.tone else None
                })

        if not forward_looking_statements:
            return {
                'count': 0,
                'average_sentiment': None,
                'statements': []
            }

        avg_sentiment = np.mean([s['sentiment'] for s in forward_looking_statements])

        # Categorize by sentiment
        positive = [s for s in forward_looking_statements if s['sentiment'] > 0.1]
        negative = [s for s in forward_looking_statements if s['sentiment'] < -0.1]
        neutral = [s for s in forward_looking_statements if -0.1 <= s['sentiment'] <= 0.1]

        return {
            'count': len(forward_looking_statements),
            'average_sentiment': float(avg_sentiment),
            'positive_count': len(positive),
            'negative_count': len(negative),
            'neutral_count': len(neutral),
            'statements': forward_looking_statements[:20]  # Top 20
        }


class ManagementToneAnalyzer:
    """
    Specialized analyzer for management tone in earnings calls and reports.
    """

    # Hedging language patterns
    HEDGING_PATTERNS = [
        r'\b(may|might|could|would)\b',
        r'\b(possibly|potentially|perhaps)\b',
        r'\b(uncertain|unclear|unpredictable)\b',
        r'\b(depends? on|subject to|contingent)\b'
    ]

    # Confident language patterns
    CONFIDENT_PATTERNS = [
        r'\b(will|shall|must)\b',
        r'\b(confident|certain|committed)\b',
        r'\b(clear|definite|established)\b',
        r'\b(proven|demonstrated|track record)\b'
    ]

    def analyze_hedging(self, text: str) -> Dict[str, Any]:
        """
        Analyze use of hedging language.

        Args:
            text: Input text.

        Returns:
            Hedging analysis results.
        """
        text_lower = text.lower()
        word_count = len(text_lower.split())

        hedging_count = 0
        confident_count = 0
        hedging_matches = []
        confident_matches = []

        for pattern in self.HEDGING_PATTERNS:
            matches = re.findall(pattern, text_lower)
            hedging_count += len(matches)
            hedging_matches.extend(matches)

        for pattern in self.CONFIDENT_PATTERNS:
            matches = re.findall(pattern, text_lower)
            confident_count += len(matches)
            confident_matches.extend(matches)

        # Calculate ratios
        hedging_ratio = hedging_count / word_count * 100 if word_count > 0 else 0
        confident_ratio = confident_count / word_count * 100 if word_count > 0 else 0

        # Determine overall tone
        if hedging_ratio > confident_ratio * 1.5:
            overall_tone = 'hedging'
        elif confident_ratio > hedging_ratio * 1.5:
            overall_tone = 'confident'
        else:
            overall_tone = 'balanced'

        return {
            'hedging_count': hedging_count,
            'confident_count': confident_count,
            'hedging_ratio': hedging_ratio,
            'confident_ratio': confident_ratio,
            'overall_tone': overall_tone,
            'hedging_words': list(set(hedging_matches))[:10],
            'confident_words': list(set(confident_matches))[:10]
        }


def analyze_sentiment(text: str) -> SentimentResult:
    """
    Convenience function to analyze sentiment.

    Args:
        text: Input text.

    Returns:
        SentimentResult.
    """
    analyzer = SentimentAnalyzer()
    return analyzer.analyze(text)


def compare_document_sentiment(text_a: str, text_b: str) -> Dict[str, Any]:
    """
    Compare sentiment between two documents.

    Args:
        text_a: First document.
        text_b: Second document.

    Returns:
        Comparison results.
    """
    analyzer = SentimentAnalyzer()
    return analyzer.compare_sentiment(text_a, text_b)
