"""
Topic Modeling Module

This module provides topic modeling capabilities for identifying
strategic themes and patterns in corporate documents.
"""

import re
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from collections import defaultdict

import numpy as np
from loguru import logger

try:
    from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
    from sklearn.decomposition import LatentDirichletAllocation, NMF
    from sklearn.cluster import KMeans
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    logger.warning("scikit-learn not available. Install with: pip install scikit-learn")

try:
    from bertopic import BERTopic
    BERTOPIC_AVAILABLE = True
except ImportError:
    BERTOPIC_AVAILABLE = False
    logger.warning("BERTopic not available. Install with: pip install bertopic")

from ..utils.config import config
from ..utils.helpers import clean_text


@dataclass
class Topic:
    """Represents a discovered topic."""

    topic_id: int
    name: Optional[str]
    keywords: List[str]
    keyword_weights: List[float]
    coherence_score: Optional[float]
    document_count: int
    representative_docs: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def top_keywords(self) -> List[str]:
        """Get top 5 keywords."""
        return self.keywords[:5]

    def __str__(self) -> str:
        return f"Topic {self.topic_id}: {', '.join(self.top_keywords)}"


@dataclass
class DocumentTopicAssignment:
    """Assignment of topics to a document."""

    document_id: str
    topics: List[int]
    topic_probabilities: List[float]
    dominant_topic: int
    dominant_probability: float


@dataclass
class TopicModelResult:
    """Result of topic modeling."""

    topics: List[Topic]
    document_assignments: List[DocumentTopicAssignment]
    model_type: str
    num_topics: int
    coherence_score: Optional[float]
    metadata: Dict[str, Any] = field(default_factory=dict)


class TopicModeler:
    """
    Topic modeler for corporate documents.

    Supports multiple algorithms:
    - LDA (Latent Dirichlet Allocation)
    - NMF (Non-negative Matrix Factorization)
    - BERTopic (transformer-based)

    Example:
        >>> modeler = TopicModeler(num_topics=10)
        >>> result = modeler.fit_transform(documents)
        >>> for topic in result.topics:
        ...     print(topic)
    """

    # Strategic themes to look for
    STRATEGIC_THEMES = {
        'growth': ['growth', 'expand', 'increase', 'scale', 'accelerate'],
        'innovation': ['innovation', 'technology', 'digital', 'transform', 'disrupt'],
        'efficiency': ['efficiency', 'cost', 'optimize', 'streamline', 'productivity'],
        'sustainability': ['sustainable', 'esg', 'environmental', 'climate', 'carbon'],
        'customer': ['customer', 'client', 'user', 'experience', 'satisfaction'],
        'talent': ['talent', 'employee', 'workforce', 'culture', 'diversity'],
        'market': ['market', 'competitive', 'position', 'share', 'leadership'],
        'risk': ['risk', 'compliance', 'regulatory', 'security', 'threat']
    }

    def __init__(
        self,
        num_topics: Optional[int] = None,
        method: str = 'lda',
        min_topic_size: Optional[int] = None
    ):
        """
        Initialize the topic modeler.

        Args:
            num_topics: Number of topics to discover.
            method: Method to use ('lda', 'nmf', 'bertopic').
            min_topic_size: Minimum documents per topic (for BERTopic).
        """
        self.num_topics = num_topics or config.nlp.num_topics
        self.method = method
        self.min_topic_size = min_topic_size or config.nlp.min_topic_size
        self._model = None
        self._vectorizer = None

    def fit_transform(
        self,
        documents: List[str],
        document_ids: Optional[List[str]] = None
    ) -> TopicModelResult:
        """
        Fit topic model and transform documents.

        Args:
            documents: List of document texts.
            document_ids: Optional list of document IDs.

        Returns:
            TopicModelResult object.
        """
        if not documents:
            raise ValueError("No documents provided")

        document_ids = document_ids or [f"doc_{i}" for i in range(len(documents))]

        # Preprocess documents
        processed_docs = [self._preprocess(doc) for doc in documents]

        if self.method == 'bertopic' and BERTOPIC_AVAILABLE:
            return self._fit_bertopic(processed_docs, documents, document_ids)
        elif self.method == 'nmf' and SKLEARN_AVAILABLE:
            return self._fit_nmf(processed_docs, documents, document_ids)
        else:
            return self._fit_lda(processed_docs, documents, document_ids)

    def _preprocess(self, text: str) -> str:
        """Preprocess text for topic modeling."""
        # Clean text
        text = clean_text(text, lowercase=True)

        # Remove numbers
        text = re.sub(r'\d+', '', text)

        # Remove short words
        words = text.split()
        words = [w for w in words if len(w) > 2]

        return ' '.join(words)

    def _fit_lda(
        self,
        processed_docs: List[str],
        original_docs: List[str],
        document_ids: List[str]
    ) -> TopicModelResult:
        """Fit LDA model."""
        if not SKLEARN_AVAILABLE:
            raise ImportError("scikit-learn is not installed")

        # Create document-term matrix
        self._vectorizer = CountVectorizer(
            max_df=0.95,
            min_df=2,
            max_features=1000,
            stop_words='english'
        )
        doc_term_matrix = self._vectorizer.fit_transform(processed_docs)
        feature_names = self._vectorizer.get_feature_names_out()

        # Fit LDA
        self._model = LatentDirichletAllocation(
            n_components=self.num_topics,
            max_iter=10,
            learning_method='online',
            random_state=42
        )
        doc_topic_matrix = self._model.fit_transform(doc_term_matrix)

        # Extract topics
        topics = self._extract_topics_sklearn(feature_names, original_docs, doc_topic_matrix)

        # Create document assignments
        assignments = self._create_assignments(document_ids, doc_topic_matrix)

        return TopicModelResult(
            topics=topics,
            document_assignments=assignments,
            model_type='lda',
            num_topics=self.num_topics,
            coherence_score=None,  # Would need gensim for coherence
            metadata={'n_documents': len(processed_docs)}
        )

    def _fit_nmf(
        self,
        processed_docs: List[str],
        original_docs: List[str],
        document_ids: List[str]
    ) -> TopicModelResult:
        """Fit NMF model."""
        if not SKLEARN_AVAILABLE:
            raise ImportError("scikit-learn is not installed")

        # Create TF-IDF matrix
        self._vectorizer = TfidfVectorizer(
            max_df=0.95,
            min_df=2,
            max_features=1000,
            stop_words='english'
        )
        tfidf_matrix = self._vectorizer.fit_transform(processed_docs)
        feature_names = self._vectorizer.get_feature_names_out()

        # Fit NMF
        self._model = NMF(
            n_components=self.num_topics,
            random_state=42,
            max_iter=200
        )
        doc_topic_matrix = self._model.fit_transform(tfidf_matrix)

        # Extract topics
        topics = self._extract_topics_sklearn(feature_names, original_docs, doc_topic_matrix)

        # Create document assignments
        assignments = self._create_assignments(document_ids, doc_topic_matrix)

        return TopicModelResult(
            topics=topics,
            document_assignments=assignments,
            model_type='nmf',
            num_topics=self.num_topics,
            coherence_score=None,
            metadata={'n_documents': len(processed_docs)}
        )

    def _fit_bertopic(
        self,
        processed_docs: List[str],
        original_docs: List[str],
        document_ids: List[str]
    ) -> TopicModelResult:
        """Fit BERTopic model."""
        if not BERTOPIC_AVAILABLE:
            raise ImportError("BERTopic is not installed")

        self._model = BERTopic(
            nr_topics=self.num_topics,
            min_topic_size=self.min_topic_size,
            verbose=False
        )

        topics_assigned, probs = self._model.fit_transform(processed_docs)

        # Extract topics
        topic_info = self._model.get_topic_info()
        topics = []

        for idx, row in topic_info.iterrows():
            if row['Topic'] == -1:  # Skip outlier topic
                continue

            topic_words = self._model.get_topic(row['Topic'])
            keywords = [w for w, _ in topic_words[:10]]
            weights = [s for _, s in topic_words[:10]]

            # Find representative docs
            rep_docs = [
                original_docs[i][:200] + "..."
                for i, t in enumerate(topics_assigned)
                if t == row['Topic']
            ][:3]

            topics.append(Topic(
                topic_id=row['Topic'],
                name=row.get('Name'),
                keywords=keywords,
                keyword_weights=weights,
                coherence_score=None,
                document_count=row['Count'],
                representative_docs=rep_docs
            ))

        # Create assignments
        assignments = []
        for doc_id, topic_id, prob in zip(document_ids, topics_assigned, probs):
            if isinstance(prob, np.ndarray):
                topic_probs = prob.tolist()
            else:
                topic_probs = [prob]

            assignments.append(DocumentTopicAssignment(
                document_id=doc_id,
                topics=[topic_id],
                topic_probabilities=topic_probs,
                dominant_topic=topic_id,
                dominant_probability=max(topic_probs) if topic_probs else 0
            ))

        return TopicModelResult(
            topics=topics,
            document_assignments=assignments,
            model_type='bertopic',
            num_topics=len(topics),
            coherence_score=None,
            metadata={'n_documents': len(processed_docs)}
        )

    def _extract_topics_sklearn(
        self,
        feature_names: np.ndarray,
        original_docs: List[str],
        doc_topic_matrix: np.ndarray
    ) -> List[Topic]:
        """Extract topics from sklearn model."""
        topics = []

        for topic_idx, topic_weights in enumerate(self._model.components_):
            # Get top keywords
            top_indices = topic_weights.argsort()[:-11:-1]
            keywords = [feature_names[i] for i in top_indices]
            weights = [topic_weights[i] for i in top_indices]

            # Count documents
            doc_count = sum(1 for doc_topics in doc_topic_matrix if doc_topics.argmax() == topic_idx)

            # Get representative docs
            rep_indices = doc_topic_matrix[:, topic_idx].argsort()[-3:][::-1]
            rep_docs = [original_docs[i][:200] + "..." for i in rep_indices]

            # Generate topic name from keywords
            name = self._generate_topic_name(keywords)

            topics.append(Topic(
                topic_id=topic_idx,
                name=name,
                keywords=keywords,
                keyword_weights=weights,
                coherence_score=None,
                document_count=doc_count,
                representative_docs=rep_docs
            ))

        return topics

    def _generate_topic_name(self, keywords: List[str]) -> str:
        """Generate a descriptive topic name from keywords."""
        # Check if keywords match any strategic theme
        for theme, theme_keywords in self.STRATEGIC_THEMES.items():
            if any(kw in keywords for kw in theme_keywords):
                return theme.title()

        # Use top 3 keywords
        return ' / '.join(keywords[:3]).title()

    def _create_assignments(
        self,
        document_ids: List[str],
        doc_topic_matrix: np.ndarray
    ) -> List[DocumentTopicAssignment]:
        """Create document-topic assignments."""
        assignments = []

        for doc_id, topic_probs in zip(document_ids, doc_topic_matrix):
            # Normalize probabilities
            probs = topic_probs / topic_probs.sum() if topic_probs.sum() > 0 else topic_probs

            # Get topics above threshold
            threshold = 0.1
            topic_indices = np.where(probs > threshold)[0].tolist()
            topic_probabilities = [probs[i] for i in topic_indices]

            # Get dominant topic
            dominant_idx = probs.argmax()

            assignments.append(DocumentTopicAssignment(
                document_id=doc_id,
                topics=topic_indices,
                topic_probabilities=topic_probabilities,
                dominant_topic=int(dominant_idx),
                dominant_probability=float(probs[dominant_idx])
            ))

        return assignments

    def get_topic_evolution(
        self,
        documents: List[str],
        years: List[int]
    ) -> Dict[int, Dict[int, float]]:
        """
        Track topic evolution over time.

        Args:
            documents: List of documents.
            years: List of years corresponding to documents.

        Returns:
            Dictionary mapping topic_id -> {year: prevalence}.
        """
        result = self.fit_transform(documents)

        # Group by year
        year_topics = defaultdict(lambda: defaultdict(list))

        for assignment, year in zip(result.document_assignments, years):
            for topic_id, prob in zip(assignment.topics, assignment.topic_probabilities):
                year_topics[topic_id][year].append(prob)

        # Calculate average prevalence per year
        evolution = {}
        for topic_id, year_data in year_topics.items():
            evolution[topic_id] = {
                year: np.mean(probs)
                for year, probs in year_data.items()
            }

        return evolution

    def compare_topic_distributions(
        self,
        docs_a: List[str],
        docs_b: List[str]
    ) -> Dict[str, Any]:
        """
        Compare topic distributions between two document sets.

        Args:
            docs_a: First set of documents.
            docs_b: Second set of documents.

        Returns:
            Comparison results.
        """
        # Fit on combined documents
        all_docs = docs_a + docs_b
        labels = ['A'] * len(docs_a) + ['B'] * len(docs_b)

        result = self.fit_transform(all_docs)

        # Calculate distributions
        dist_a = defaultdict(float)
        dist_b = defaultdict(float)
        count_a = count_b = 0

        for assignment, label in zip(result.document_assignments, labels):
            if label == 'A':
                for topic_id, prob in zip(assignment.topics, assignment.topic_probabilities):
                    dist_a[topic_id] += prob
                count_a += 1
            else:
                for topic_id, prob in zip(assignment.topics, assignment.topic_probabilities):
                    dist_b[topic_id] += prob
                count_b += 1

        # Normalize
        for topic_id in dist_a:
            dist_a[topic_id] /= count_a if count_a > 0 else 1
        for topic_id in dist_b:
            dist_b[topic_id] /= count_b if count_b > 0 else 1

        # Find differences
        all_topics = set(dist_a.keys()) | set(dist_b.keys())
        differences = {}
        for topic_id in all_topics:
            diff = dist_a.get(topic_id, 0) - dist_b.get(topic_id, 0)
            if abs(diff) > 0.05:  # Significant difference
                topic = next((t for t in result.topics if t.topic_id == topic_id), None)
                differences[topic_id] = {
                    'difference': diff,
                    'a_prevalence': dist_a.get(topic_id, 0),
                    'b_prevalence': dist_b.get(topic_id, 0),
                    'topic_name': topic.name if topic else f"Topic {topic_id}",
                    'keywords': topic.keywords[:5] if topic else []
                }

        return {
            'topics': result.topics,
            'distribution_a': dict(dist_a),
            'distribution_b': dict(dist_b),
            'significant_differences': differences
        }


class StrategicThemeIdentifier:
    """
    Identifies strategic themes in corporate documents.
    """

    # Pre-defined strategic themes with associated keywords
    THEMES = {
        'digital_transformation': {
            'keywords': ['digital', 'transformation', 'technology', 'cloud', 'ai',
                        'automation', 'data', 'analytics', 'modernize', 'platform'],
            'weight': 1.0
        },
        'sustainability_esg': {
            'keywords': ['sustainable', 'esg', 'environmental', 'climate', 'carbon',
                        'renewable', 'green', 'social', 'governance', 'responsible'],
            'weight': 1.0
        },
        'customer_experience': {
            'keywords': ['customer', 'experience', 'satisfaction', 'engagement',
                        'loyalty', 'personalization', 'service', 'user', 'feedback'],
            'weight': 1.0
        },
        'operational_efficiency': {
            'keywords': ['efficiency', 'cost', 'optimize', 'streamline', 'productivity',
                        'automation', 'lean', 'reduce', 'improve', 'margin'],
            'weight': 1.0
        },
        'innovation_rd': {
            'keywords': ['innovation', 'research', 'development', 'patent', 'new',
                        'breakthrough', 'pioneer', 'cutting-edge', 'next-generation'],
            'weight': 1.0
        },
        'market_expansion': {
            'keywords': ['expansion', 'growth', 'market', 'geographic', 'international',
                        'penetration', 'new markets', 'emerging', 'acquisition'],
            'weight': 1.0
        },
        'talent_culture': {
            'keywords': ['talent', 'employee', 'culture', 'diversity', 'inclusion',
                        'workforce', 'skills', 'training', 'engagement', 'retention'],
            'weight': 1.0
        },
        'risk_compliance': {
            'keywords': ['risk', 'compliance', 'regulatory', 'security', 'privacy',
                        'governance', 'audit', 'control', 'mitigation'],
            'weight': 1.0
        }
    }

    def identify_themes(
        self,
        text: str,
        top_n: int = 5
    ) -> List[Tuple[str, float]]:
        """
        Identify strategic themes in text.

        Args:
            text: Document text.
            top_n: Number of top themes to return.

        Returns:
            List of (theme_name, score) tuples.
        """
        text_lower = text.lower()
        words = set(text_lower.split())

        theme_scores = {}
        for theme_name, theme_info in self.THEMES.items():
            score = 0
            for keyword in theme_info['keywords']:
                if keyword in text_lower:
                    # Count occurrences
                    count = text_lower.count(keyword)
                    score += count * theme_info['weight']

            if score > 0:
                theme_scores[theme_name] = score

        # Normalize scores
        total = sum(theme_scores.values()) if theme_scores else 1
        theme_scores = {k: v / total for k, v in theme_scores.items()}

        # Sort by score
        sorted_themes = sorted(theme_scores.items(), key=lambda x: x[1], reverse=True)

        return sorted_themes[:top_n]

    def compare_theme_emphasis(
        self,
        text_a: str,
        text_b: str
    ) -> Dict[str, Dict[str, float]]:
        """
        Compare theme emphasis between two documents.

        Args:
            text_a: First document.
            text_b: Second document.

        Returns:
            Comparison dictionary.
        """
        themes_a = dict(self.identify_themes(text_a, top_n=len(self.THEMES)))
        themes_b = dict(self.identify_themes(text_b, top_n=len(self.THEMES)))

        comparison = {}
        for theme in self.THEMES:
            score_a = themes_a.get(theme, 0)
            score_b = themes_b.get(theme, 0)
            comparison[theme] = {
                'doc_a': score_a,
                'doc_b': score_b,
                'difference': score_a - score_b,
                'more_emphasis': 'A' if score_a > score_b else 'B' if score_b > score_a else 'Equal'
            }

        return comparison


def identify_topics(documents: List[str], num_topics: int = 10) -> TopicModelResult:
    """
    Convenience function to identify topics in documents.

    Args:
        documents: List of document texts.
        num_topics: Number of topics.

    Returns:
        TopicModelResult.
    """
    modeler = TopicModeler(num_topics=num_topics)
    return modeler.fit_transform(documents)
