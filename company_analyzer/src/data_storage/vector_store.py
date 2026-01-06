"""
Vector Store Module for Document Embeddings

This module provides vector storage capabilities using FAISS or Chroma
for storing and retrieving document embeddings for similarity search.
"""

import os
import pickle
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Union
from dataclasses import dataclass
import json

import numpy as np
from loguru import logger

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    logger.warning("FAISS not available. Install with: pip install faiss-cpu")

try:
    import chromadb
    from chromadb.config import Settings
    CHROMA_AVAILABLE = True
except ImportError:
    CHROMA_AVAILABLE = False
    logger.warning("Chroma not available. Install with: pip install chromadb")

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    logger.warning("Sentence Transformers not available. Install with: pip install sentence-transformers")

from ..utils.config import config


@dataclass
class EmbeddingResult:
    """Result of embedding retrieval."""

    document_id: str
    content: str
    metadata: Dict[str, Any]
    score: float
    embedding: Optional[np.ndarray] = None


class EmbeddingModel:
    """
    Wrapper for sentence transformer embedding model.

    Attributes:
        model_name: Name of the sentence transformer model.
        model: Loaded model instance.
        dimension: Embedding dimension.
    """

    _instance: Optional['EmbeddingModel'] = None

    def __new__(cls, model_name: Optional[str] = None) -> 'EmbeddingModel':
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self, model_name: Optional[str] = None):
        if self._initialized:
            return

        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            logger.error("Sentence Transformers not installed")
            self._model = None
            self._initialized = True
            return

        self.model_name = model_name or config.vector_store.embedding_model

        try:
            logger.info(f"Loading embedding model: {self.model_name}")
            self._model = SentenceTransformer(self.model_name)
            self.dimension = self._model.get_sentence_embedding_dimension()
            logger.info(f"Embedding model loaded. Dimension: {self.dimension}")
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            self._model = None
            self.dimension = config.vector_store.embedding_dimension

        self._initialized = True

    def encode(
        self,
        texts: Union[str, List[str]],
        batch_size: int = 32,
        show_progress: bool = False,
        normalize: bool = True
    ) -> np.ndarray:
        """
        Encode texts into embeddings.

        Args:
            texts: Single text or list of texts.
            batch_size: Batch size for encoding.
            show_progress: Show progress bar.
            normalize: Normalize embeddings to unit length.

        Returns:
            Numpy array of embeddings.
        """
        if self._model is None:
            raise RuntimeError("Embedding model not loaded")

        if isinstance(texts, str):
            texts = [texts]

        embeddings = self._model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=normalize
        )

        return np.array(embeddings).astype('float32')

    @property
    def is_available(self) -> bool:
        """Check if model is available."""
        return self._model is not None


class FAISSVectorStore:
    """
    FAISS-based vector store for document embeddings.

    Provides efficient similarity search using Facebook's FAISS library.

    Attributes:
        index_path: Path to save/load index.
        dimension: Embedding dimension.
        index: FAISS index.
        id_mapping: Mapping from internal IDs to document IDs.
        metadata_store: Metadata storage for documents.
    """

    def __init__(
        self,
        index_path: Optional[str] = None,
        dimension: Optional[int] = None
    ):
        """
        Initialize FAISS vector store.

        Args:
            index_path: Path for index persistence.
            dimension: Embedding dimension.
        """
        if not FAISS_AVAILABLE:
            raise ImportError("FAISS is not installed. Install with: pip install faiss-cpu")

        self.index_path = Path(index_path or config.vector_store.faiss_index_path)
        self.dimension = dimension or config.vector_store.embedding_dimension
        self.embedding_model = EmbeddingModel()

        self.index: Optional[faiss.Index] = None
        self.id_mapping: Dict[int, str] = {}  # FAISS ID -> Document ID
        self.metadata_store: Dict[str, Dict[str, Any]] = {}  # Document ID -> Metadata
        self.content_store: Dict[str, str] = {}  # Document ID -> Content

        self._load_or_create_index()

    def _load_or_create_index(self) -> None:
        """Load existing index or create new one."""
        index_file = self.index_path / "index.faiss"
        mapping_file = self.index_path / "mapping.pkl"

        if index_file.exists() and mapping_file.exists():
            try:
                logger.info(f"Loading FAISS index from {self.index_path}")
                self.index = faiss.read_index(str(index_file))

                with open(mapping_file, 'rb') as f:
                    data = pickle.load(f)
                    self.id_mapping = data.get('id_mapping', {})
                    self.metadata_store = data.get('metadata_store', {})
                    self.content_store = data.get('content_store', {})

                logger.info(f"Loaded index with {self.index.ntotal} vectors")
            except Exception as e:
                logger.error(f"Failed to load index: {e}")
                self._create_new_index()
        else:
            self._create_new_index()

    def _create_new_index(self) -> None:
        """Create a new FAISS index."""
        logger.info(f"Creating new FAISS index with dimension {self.dimension}")
        self.index = faiss.IndexFlatIP(self.dimension)  # Inner product for cosine similarity
        self.id_mapping = {}
        self.metadata_store = {}
        self.content_store = {}

    def add(
        self,
        document_id: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
        embedding: Optional[np.ndarray] = None
    ) -> None:
        """
        Add a document to the vector store.

        Args:
            document_id: Unique document identifier.
            content: Document content text.
            metadata: Optional metadata dictionary.
            embedding: Pre-computed embedding (optional).
        """
        if embedding is None:
            if not self.embedding_model.is_available:
                raise RuntimeError("Cannot generate embeddings: model not available")
            embedding = self.embedding_model.encode(content)

        embedding = embedding.reshape(1, -1).astype('float32')

        # Get next internal ID
        internal_id = self.index.ntotal
        self.index.add(embedding)

        # Store mappings
        self.id_mapping[internal_id] = document_id
        self.metadata_store[document_id] = metadata or {}
        self.content_store[document_id] = content

        logger.debug(f"Added document {document_id} at index {internal_id}")

    def add_batch(
        self,
        documents: List[Dict[str, Any]],
        show_progress: bool = True
    ) -> None:
        """
        Add multiple documents to the vector store.

        Args:
            documents: List of dicts with 'id', 'content', and optional 'metadata'.
            show_progress: Show progress during embedding.
        """
        if not documents:
            return

        contents = [doc['content'] for doc in documents]
        embeddings = self.embedding_model.encode(
            contents,
            show_progress=show_progress
        )

        start_id = self.index.ntotal
        self.index.add(embeddings)

        for i, doc in enumerate(documents):
            internal_id = start_id + i
            doc_id = doc['id']
            self.id_mapping[internal_id] = doc_id
            self.metadata_store[doc_id] = doc.get('metadata', {})
            self.content_store[doc_id] = doc['content']

        logger.info(f"Added {len(documents)} documents to index")

    def search(
        self,
        query: str,
        k: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None,
        min_score: float = 0.0
    ) -> List[EmbeddingResult]:
        """
        Search for similar documents.

        Args:
            query: Query text.
            k: Number of results to return.
            filter_metadata: Optional metadata filter.
            min_score: Minimum similarity score threshold.

        Returns:
            List of EmbeddingResult objects.
        """
        if self.index.ntotal == 0:
            return []

        query_embedding = self.embedding_model.encode(query)
        query_embedding = query_embedding.reshape(1, -1).astype('float32')

        # Search more if we need to filter
        search_k = k * 3 if filter_metadata else k
        scores, indices = self.index.search(query_embedding, min(search_k, self.index.ntotal))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:  # No more results
                continue
            if score < min_score:
                continue

            doc_id = self.id_mapping.get(idx)
            if doc_id is None:
                continue

            metadata = self.metadata_store.get(doc_id, {})

            # Apply metadata filter
            if filter_metadata:
                match = all(
                    metadata.get(k) == v
                    for k, v in filter_metadata.items()
                )
                if not match:
                    continue

            results.append(EmbeddingResult(
                document_id=doc_id,
                content=self.content_store.get(doc_id, ""),
                metadata=metadata,
                score=float(score)
            ))

            if len(results) >= k:
                break

        return results

    def search_by_embedding(
        self,
        embedding: np.ndarray,
        k: int = 5
    ) -> List[EmbeddingResult]:
        """
        Search using a pre-computed embedding.

        Args:
            embedding: Query embedding vector.
            k: Number of results.

        Returns:
            List of EmbeddingResult objects.
        """
        if self.index.ntotal == 0:
            return []

        embedding = embedding.reshape(1, -1).astype('float32')
        scores, indices = self.index.search(embedding, min(k, self.index.ntotal))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue

            doc_id = self.id_mapping.get(idx)
            if doc_id is None:
                continue

            results.append(EmbeddingResult(
                document_id=doc_id,
                content=self.content_store.get(doc_id, ""),
                metadata=self.metadata_store.get(doc_id, {}),
                score=float(score)
            ))

        return results

    def get(self, document_id: str) -> Optional[EmbeddingResult]:
        """
        Get a document by ID.

        Args:
            document_id: Document identifier.

        Returns:
            EmbeddingResult or None if not found.
        """
        if document_id not in self.content_store:
            return None

        return EmbeddingResult(
            document_id=document_id,
            content=self.content_store[document_id],
            metadata=self.metadata_store.get(document_id, {}),
            score=1.0
        )

    def delete(self, document_id: str) -> bool:
        """
        Delete a document (marks for rebuild).

        Note: FAISS doesn't support direct deletion. This removes from
        mappings and content, but actual index rebuild is needed.

        Args:
            document_id: Document identifier.

        Returns:
            True if document was found and removed.
        """
        if document_id not in self.content_store:
            return False

        # Find and remove from id_mapping
        internal_id = None
        for iid, did in self.id_mapping.items():
            if did == document_id:
                internal_id = iid
                break

        if internal_id is not None:
            del self.id_mapping[internal_id]

        if document_id in self.metadata_store:
            del self.metadata_store[document_id]
        if document_id in self.content_store:
            del self.content_store[document_id]

        logger.warning(f"Document {document_id} marked for deletion. Run rebuild_index() to apply.")
        return True

    def rebuild_index(self) -> None:
        """Rebuild the index excluding deleted documents."""
        if not self.content_store:
            self._create_new_index()
            return

        documents = [
            {'id': doc_id, 'content': content, 'metadata': self.metadata_store.get(doc_id, {})}
            for doc_id, content in self.content_store.items()
        ]

        self._create_new_index()
        self.add_batch(documents, show_progress=True)
        logger.info("Index rebuilt successfully")

    def save(self) -> None:
        """Save index and mappings to disk."""
        self.index_path.mkdir(parents=True, exist_ok=True)

        index_file = self.index_path / "index.faiss"
        mapping_file = self.index_path / "mapping.pkl"

        faiss.write_index(self.index, str(index_file))

        with open(mapping_file, 'wb') as f:
            pickle.dump({
                'id_mapping': self.id_mapping,
                'metadata_store': self.metadata_store,
                'content_store': self.content_store
            }, f)

        logger.info(f"Index saved to {self.index_path}")

    @property
    def count(self) -> int:
        """Get number of documents in index."""
        return self.index.ntotal


class ChromaVectorStore:
    """
    Chroma-based vector store for document embeddings.

    Provides similarity search using Chroma vector database.
    """

    def __init__(
        self,
        persist_directory: Optional[str] = None,
        collection_name: Optional[str] = None
    ):
        """
        Initialize Chroma vector store.

        Args:
            persist_directory: Directory for persistence.
            collection_name: Name of the collection.
        """
        if not CHROMA_AVAILABLE:
            raise ImportError("Chroma is not installed. Install with: pip install chromadb")

        self.persist_directory = persist_directory or config.vector_store.chroma_persist_dir
        self.collection_name = collection_name or config.vector_store.chroma_collection_name
        self.embedding_model = EmbeddingModel()

        # Initialize Chroma client
        self.client = chromadb.Client(Settings(
            chroma_db_impl="duckdb+parquet",
            persist_directory=self.persist_directory,
            anonymized_telemetry=False
        ))

        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )

        logger.info(f"Chroma collection '{self.collection_name}' initialized with {self.collection.count()} documents")

    def add(
        self,
        document_id: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
        embedding: Optional[np.ndarray] = None
    ) -> None:
        """
        Add a document to the vector store.

        Args:
            document_id: Unique document identifier.
            content: Document content text.
            metadata: Optional metadata dictionary.
            embedding: Pre-computed embedding (optional).
        """
        if embedding is None:
            if not self.embedding_model.is_available:
                # Let Chroma handle embedding
                self.collection.add(
                    ids=[document_id],
                    documents=[content],
                    metadatas=[metadata or {}]
                )
                return
            embedding = self.embedding_model.encode(content)

        self.collection.add(
            ids=[document_id],
            embeddings=[embedding.tolist()],
            documents=[content],
            metadatas=[metadata or {}]
        )

        logger.debug(f"Added document {document_id}")

    def add_batch(
        self,
        documents: List[Dict[str, Any]],
        show_progress: bool = True
    ) -> None:
        """
        Add multiple documents to the vector store.

        Args:
            documents: List of dicts with 'id', 'content', and optional 'metadata'.
            show_progress: Show progress during embedding.
        """
        if not documents:
            return

        ids = [doc['id'] for doc in documents]
        contents = [doc['content'] for doc in documents]
        metadatas = [doc.get('metadata', {}) for doc in documents]

        if self.embedding_model.is_available:
            embeddings = self.embedding_model.encode(contents, show_progress=show_progress)
            self.collection.add(
                ids=ids,
                embeddings=embeddings.tolist(),
                documents=contents,
                metadatas=metadatas
            )
        else:
            self.collection.add(
                ids=ids,
                documents=contents,
                metadatas=metadatas
            )

        logger.info(f"Added {len(documents)} documents to collection")

    def search(
        self,
        query: str,
        k: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None,
        min_score: float = 0.0
    ) -> List[EmbeddingResult]:
        """
        Search for similar documents.

        Args:
            query: Query text.
            k: Number of results to return.
            filter_metadata: Optional metadata filter.
            min_score: Minimum similarity score threshold.

        Returns:
            List of EmbeddingResult objects.
        """
        where_filter = filter_metadata if filter_metadata else None

        if self.embedding_model.is_available:
            query_embedding = self.embedding_model.encode(query)
            results = self.collection.query(
                query_embeddings=[query_embedding.tolist()],
                n_results=k,
                where=where_filter,
                include=["documents", "metadatas", "distances"]
            )
        else:
            results = self.collection.query(
                query_texts=[query],
                n_results=k,
                where=where_filter,
                include=["documents", "metadatas", "distances"]
            )

        embedding_results = []
        if results['ids'] and results['ids'][0]:
            for i, doc_id in enumerate(results['ids'][0]):
                # Convert distance to similarity score (Chroma returns distances)
                distance = results['distances'][0][i] if results.get('distances') else 0
                score = 1 - distance  # Convert L2 distance to similarity

                if score < min_score:
                    continue

                embedding_results.append(EmbeddingResult(
                    document_id=doc_id,
                    content=results['documents'][0][i] if results.get('documents') else "",
                    metadata=results['metadatas'][0][i] if results.get('metadatas') else {},
                    score=score
                ))

        return embedding_results

    def get(self, document_id: str) -> Optional[EmbeddingResult]:
        """Get a document by ID."""
        results = self.collection.get(
            ids=[document_id],
            include=["documents", "metadatas"]
        )

        if results['ids']:
            return EmbeddingResult(
                document_id=document_id,
                content=results['documents'][0] if results.get('documents') else "",
                metadata=results['metadatas'][0] if results.get('metadatas') else {},
                score=1.0
            )
        return None

    def delete(self, document_id: str) -> bool:
        """Delete a document by ID."""
        try:
            self.collection.delete(ids=[document_id])
            return True
        except Exception as e:
            logger.error(f"Failed to delete document {document_id}: {e}")
            return False

    def save(self) -> None:
        """Persist the collection to disk."""
        self.client.persist()
        logger.info("Chroma collection persisted")

    @property
    def count(self) -> int:
        """Get number of documents in collection."""
        return self.collection.count()


class VectorStore:
    """
    Unified vector store interface.

    Factory class that creates the appropriate vector store based on configuration.

    Example:
        >>> store = VectorStore()
        >>> store.add("doc1", "Document content", {"company": "AAPL"})
        >>> results = store.search("query text", k=5)
    """

    def __init__(self, store_type: Optional[str] = None):
        """
        Initialize vector store.

        Args:
            store_type: Type of store ('faiss' or 'chroma').
        """
        self.store_type = store_type or config.vector_store.store_type

        if self.store_type == 'faiss':
            if not FAISS_AVAILABLE:
                raise ImportError("FAISS is not available")
            self._store = FAISSVectorStore()
        elif self.store_type == 'chroma':
            if not CHROMA_AVAILABLE:
                raise ImportError("Chroma is not available")
            self._store = ChromaVectorStore()
        else:
            # Default to FAISS if available, otherwise Chroma
            if FAISS_AVAILABLE:
                self._store = FAISSVectorStore()
                self.store_type = 'faiss'
            elif CHROMA_AVAILABLE:
                self._store = ChromaVectorStore()
                self.store_type = 'chroma'
            else:
                raise ImportError("No vector store backend available. Install faiss-cpu or chromadb.")

        logger.info(f"Using {self.store_type} vector store")

    def add(
        self,
        document_id: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
        embedding: Optional[np.ndarray] = None
    ) -> None:
        """Add a document to the store."""
        self._store.add(document_id, content, metadata, embedding)

    def add_batch(
        self,
        documents: List[Dict[str, Any]],
        show_progress: bool = True
    ) -> None:
        """Add multiple documents to the store."""
        self._store.add_batch(documents, show_progress)

    def search(
        self,
        query: str,
        k: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None,
        min_score: float = 0.0
    ) -> List[EmbeddingResult]:
        """Search for similar documents."""
        return self._store.search(query, k, filter_metadata, min_score)

    def get(self, document_id: str) -> Optional[EmbeddingResult]:
        """Get a document by ID."""
        return self._store.get(document_id)

    def delete(self, document_id: str) -> bool:
        """Delete a document by ID."""
        return self._store.delete(document_id)

    def save(self) -> None:
        """Persist the store to disk."""
        self._store.save()

    @property
    def count(self) -> int:
        """Get number of documents in store."""
        return self._store.count


def find_similar_documents(
    query: str,
    company_ids: Optional[List[int]] = None,
    doc_types: Optional[List[str]] = None,
    k: int = 5
) -> List[EmbeddingResult]:
    """
    Find similar documents across companies.

    Args:
        query: Query text.
        company_ids: Optional list of company IDs to filter.
        doc_types: Optional list of document types to filter.
        k: Number of results.

    Returns:
        List of similar document results.
    """
    store = VectorStore()

    filter_metadata = {}
    if company_ids:
        # Note: Complex filters may need adjustment based on store type
        filter_metadata['company_id'] = company_ids[0] if len(company_ids) == 1 else {"$in": company_ids}
    if doc_types:
        filter_metadata['doc_type'] = doc_types[0] if len(doc_types) == 1 else {"$in": doc_types}

    return store.search(
        query=query,
        k=k,
        filter_metadata=filter_metadata if filter_metadata else None
    )
