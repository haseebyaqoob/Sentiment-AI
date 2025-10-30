# enhanced_data_pipeline.py
"""
Enhanced data processing and topic modeling pipeline
Fixes CSV integrity, preprocessing, and topic detection issues
"""

import re
import json
import logging
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, asdict
from collections import Counter, defaultdict
import pandas as pd
import numpy as np
from datetime import datetime

# NLP libraries
try:
    from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
    from sklearn.decomposition import NMF, LatentDirichletAllocation
    from sklearn.metrics.pairwise import cosine_similarity
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    logging.warning("scikit-learn not available")

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    logging.warning("sentence-transformers not available")

try:
    import umap
    import hdbscan
    CLUSTERING_AVAILABLE = True
except ImportError:
    CLUSTERING_AVAILABLE = False
    logging.warning("UMAP/HDBSCAN not available")

try:
    from langdetect import detect, LangDetectException
    LANGDETECT_AVAILABLE = True
except ImportError:
    LANGDETECT_AVAILABLE = False
    logging.warning("langdetect not available")

logger = logging.getLogger(__name__)


# ==================== DATA MODELS ====================

@dataclass
class Document:
    """Enhanced document model with full metadata"""
    id: str
    title: str
    content: str
    url: str
    source: str
    author: Optional[str] = None
    date: Optional[str] = None
    word_count: int = 0
    char_count: int = 0
    sentiment_score: float = 0.0
    sentiment_label: str = "neutral"
    language: str = "en"
    is_valid: bool = True
    chunk_id: Optional[int] = None
    parent_id: Optional[str] = None
    
    def __post_init__(self):
        if self.word_count == 0:
            self.word_count = len(self.content.split())
        if self.char_count == 0:
            self.char_count = len(self.content)


@dataclass
class Topic:
    """Topic model representation"""
    topic_id: int
    label: str
    top_terms: List[str]
    doc_ids: List[str]
    coherence_score: float = 0.0
    doc_count: int = 0
    
    def to_dict(self):
        return asdict(self)


# ==================== TEXT PREPROCESSING ====================

class EnhancedTextCleaner:
    """Advanced text cleaning with language detection"""
    
    def __init__(
        self,
        min_chars: int = 300,
        min_words: int = 50,
        max_words: int = 10000,
        target_language: str = 'en'
    ):
        self.min_chars = min_chars
        self.min_words = min_words
        self.max_words = max_words
        self.target_language = target_language
    
    def clean_text(self, text: str) -> str:
        """Comprehensive text cleaning"""
        if not text:
            return ""
        
        # Remove HTML entities
        from html import unescape
        text = unescape(text)
        
        # Remove HTML tags
        text = re.sub(r'<[^>]+>', '', text)
        
        # Remove URLs
        text = re.sub(r'https?://\S+', '', text)
        text = re.sub(r'www\.\S+', '', text)
        
        # Remove emails
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove special characters but keep punctuation
        text = re.sub(r'[^\w\s.,!?;:\'-]', ' ', text)
        
        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()
        
        return text
    
    def detect_language(self, text: str) -> str:
        """Detect text language"""
        if not LANGDETECT_AVAILABLE:
            return "unknown"
        
        try:
            if len(text) < 50:
                return "unknown"
            return detect(text)
        except LangDetectException:
            return "unknown"
    
    def is_valid_document(self, text: str, check_language: bool = True) -> Tuple[bool, str]:
        """
        Validate document for processing
        
        Returns:
            (is_valid, reason)
        """
        if not text or not text.strip():
            return False, "empty_content"
        
        # Check length
        word_count = len(text.split())
        char_count = len(text)
        
        if char_count < self.min_chars:
            return False, f"too_short_chars_{char_count}"
        
        if word_count < self.min_words:
            return False, f"too_short_words_{word_count}"
        
        # Check language
        if check_language and LANGDETECT_AVAILABLE:
            lang = self.detect_language(text)
            if lang != "unknown" and lang != self.target_language:
                return False, f"wrong_language_{lang}"
        
        return True, "valid"


# ==================== DOCUMENT CHUNKING ====================

class DocumentChunker:
    """Chunk long documents into coherent pieces"""
    
    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 100,
        min_chunk_words: int = 200
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_words = min_chunk_words
    
    def should_chunk(self, doc: Document, max_words: int = 2000) -> bool:
        """Determine if document should be chunked"""
        return doc.word_count > max_words
    
    def chunk_document(self, doc: Document) -> List[Document]:
        """
        Split document into overlapping chunks
        
        Returns:
            List of document chunks
        """
        if not self.should_chunk(doc):
            return [doc]
        
        words = doc.content.split()
        chunks = []
        chunk_id = 0
        
        for i in range(0, len(words), self.chunk_size - self.chunk_overlap):
            chunk_words = words[i:i + self.chunk_size]
            
            if len(chunk_words) < self.min_chunk_words:
                # Last chunk too small, merge with previous
                if chunks:
                    chunks[-1].content += " " + " ".join(chunk_words)
                    chunks[-1].word_count = len(chunks[-1].content.split())
                continue
            
            chunk_content = " ".join(chunk_words)
            
            chunk_doc = Document(
                id=f"{doc.id}_chunk_{chunk_id}",
                title=f"{doc.title} (Part {chunk_id + 1})",
                content=chunk_content,
                url=doc.url,
                source=doc.source,
                author=doc.author,
                date=doc.date,
                word_count=len(chunk_words),
                char_count=len(chunk_content),
                sentiment_score=doc.sentiment_score,
                sentiment_label=doc.sentiment_label,
                language=doc.language,
                chunk_id=chunk_id,
                parent_id=doc.id
            )
            
            chunks.append(chunk_doc)
            chunk_id += 1
        
        logger.info(f"Chunked '{doc.title}' into {len(chunks)} parts")
        return chunks
    
    def chunk_corpus(self, docs: List[Document]) -> List[Document]:
        """Chunk entire corpus"""
        all_chunks = []
        
        for doc in docs:
            chunks = self.chunk_document(doc)
            all_chunks.extend(chunks)
        
        logger.info(f"Chunking: {len(docs)} docs → {len(all_chunks)} chunks")
        return all_chunks


# ==================== DEDUPLICATION ====================

class Deduplicator:
    """Remove duplicate documents"""
    
    def __init__(self, similarity_threshold: float = 0.95):
        self.similarity_threshold = similarity_threshold
    
    def deduplicate_by_title(self, docs: List[Document]) -> List[Document]:
        """Remove exact title duplicates"""
        seen_titles = set()
        unique_docs = []
        
        for doc in docs:
            normalized_title = doc.title.lower().strip()
            if normalized_title not in seen_titles:
                seen_titles.add(normalized_title)
                unique_docs.append(doc)
        
        removed = len(docs) - len(unique_docs)
        if removed > 0:
            logger.info(f"Removed {removed} duplicate titles")
        
        return unique_docs
    
    def deduplicate_by_content(self, docs: List[Document]) -> List[Document]:
        """Remove similar content using TF-IDF"""
        if not SKLEARN_AVAILABLE or len(docs) < 2:
            return docs
        
        # Compute TF-IDF
        vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        try:
            tfidf_matrix = vectorizer.fit_transform([doc.content for doc in docs])
        except ValueError:
            return docs
        
        # Compute similarities
        similarities = cosine_similarity(tfidf_matrix)
        
        # Find duplicates
        to_remove = set()
        for i in range(len(docs)):
            if i in to_remove:
                continue
            for j in range(i + 1, len(docs)):
                if j in to_remove:
                    continue
                if similarities[i, j] > self.similarity_threshold:
                    to_remove.add(j)
        
        unique_docs = [doc for i, doc in enumerate(docs) if i not in to_remove]
        
        if to_remove:
            logger.info(f"Removed {len(to_remove)} duplicate contents")
        
        return unique_docs
    
    def deduplicate(self, docs: List[Document]) -> List[Document]:
        """Full deduplication pipeline"""
        docs = self.deduplicate_by_title(docs)
        docs = self.deduplicate_by_content(docs)
        return docs


# ==================== TOPIC MODELING ====================

class TopicModeler:
    """Dual-method topic modeling with fallback"""
    
    def __init__(
        self,
        n_topics: Optional[int] = None,
        min_docs_per_topic: int = 2,
        method: str = "auto"
    ):
        self.n_topics = n_topics
        self.min_docs_per_topic = min_docs_per_topic
        self.method = method
        self.topics = []
    
    def _determine_n_topics(self, n_docs: int) -> int:
        """Automatically determine number of topics"""
        if self.n_topics:
            return self.n_topics
        
        # Heuristic: sqrt(n_docs/2) with bounds
        n = max(3, min(10, int(np.sqrt(n_docs / 2))))
        logger.info(f"Auto-determined {n} topics for {n_docs} documents")
        return n
    
    def extract_topics_tfidf_nmf(
        self,
        docs: List[Document],
        n_topics: int
    ) -> List[Topic]:
        """Method 1: TF-IDF + NMF"""
        if not SKLEARN_AVAILABLE:
            return []
        
        logger.info(f"Running TF-IDF + NMF with {n_topics} topics")
        
        # Create corpus
        corpus = [doc.content for doc in docs]
        
        # TF-IDF
        vectorizer = TfidfVectorizer(
            max_features=1000,
            stop_words='english',
            max_df=0.8,
            min_df=2
        )
        
        try:
            tfidf_matrix = vectorizer.fit_transform(corpus)
        except ValueError as e:
            logger.error(f"TF-IDF failed: {e}")
            return []
        
        # NMF
        nmf_model = NMF(
            n_components=n_topics,
            random_state=42,
            max_iter=300
        )
        
        doc_topic_matrix = nmf_model.fit_transform(tfidf_matrix)
        
        # Extract topics
        feature_names = vectorizer.get_feature_names_out()
        topics = []
        
        for topic_idx in range(n_topics):
            # Get top terms
            top_term_indices = nmf_model.components_[topic_idx].argsort()[-10:][::-1]
            top_terms = [feature_names[i] for i in top_term_indices]
            
            # Get documents for this topic
            doc_indices = np.where(doc_topic_matrix[:, topic_idx] > 0.1)[0]
            doc_ids = [docs[i].id for i in doc_indices]
            
            if len(doc_ids) >= self.min_docs_per_topic:
                # Generate label from top terms
                label = "_".join(top_terms[:3])
                
                topic = Topic(
                    topic_id=topic_idx,
                    label=label,
                    top_terms=top_terms,
                    doc_ids=doc_ids,
                    doc_count=len(doc_ids)
                )
                topics.append(topic)
        
        logger.info(f"TF-IDF+NMF found {len(topics)} topics")
        return topics
    
    def extract_topics_embeddings(
        self,
        docs: List[Document],
        n_topics: int
    ) -> List[Topic]:
        """Method 2: Embeddings + HDBSCAN"""
        if not (SENTENCE_TRANSFORMERS_AVAILABLE and CLUSTERING_AVAILABLE):
            logger.warning("Embedding method unavailable")
            return []
        
        logger.info(f"Running Embeddings + HDBSCAN")
        
        # Generate embeddings
        model = SentenceTransformer('all-MiniLM-L6-v2')
        embeddings = model.encode([doc.content for doc in docs], show_progress_bar=False)
        
        # Reduce dimensions with UMAP
        reducer = umap.UMAP(
            n_neighbors=min(15, len(docs) - 1),
            n_components=5,
            metric='cosine',
            random_state=42
        )
        reduced_embeddings = reducer.fit_transform(embeddings)
        
        # Cluster with HDBSCAN
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=max(2, len(docs) // 10),
            metric='euclidean',
            cluster_selection_method='eom'
        )
        cluster_labels = clusterer.fit_predict(reduced_embeddings)
        
        # Extract topics from clusters
        topics = []
        unique_labels = set(cluster_labels)
        
        # Remove noise cluster (-1)
        unique_labels.discard(-1)
        
        for topic_idx, label in enumerate(sorted(unique_labels)):
            doc_indices = np.where(cluster_labels == label)[0]
            
            if len(doc_indices) < self.min_docs_per_topic:
                continue
            
            # Extract key terms using TF-IDF on cluster
            cluster_docs = [docs[i].content for i in doc_indices]
            
            try:
                vectorizer = TfidfVectorizer(max_features=10, stop_words='english')
                vectorizer.fit(cluster_docs)
                top_terms = list(vectorizer.get_feature_names_out())
            except ValueError:
                top_terms = ["topic", str(topic_idx)]
            
            doc_ids = [docs[i].id for i in doc_indices]
            topic_label = "_".join(top_terms[:3])
            
            topic = Topic(
                topic_id=topic_idx,
                label=topic_label,
                top_terms=top_terms,
                doc_ids=doc_ids,
                doc_count=len(doc_ids)
            )
            topics.append(topic)
        
        logger.info(f"Embeddings+HDBSCAN found {len(topics)} topics")
        return topics
    
    def extract_topics(self, docs: List[Document]) -> List[Topic]:
        """
        Extract topics using best available method
        
        Returns:
            List of topics
        """
        if len(docs) < 3:
            logger.warning(f"Too few documents for topic modeling: {len(docs)}")
            return []
        
        n_topics = self._determine_n_topics(len(docs))
        
        # Try methods based on availability and corpus size
        if self.method == "tfidf" or (self.method == "auto" and len(docs) < 50):
            topics = self.extract_topics_tfidf_nmf(docs, n_topics)
        elif self.method == "embeddings" or self.method == "auto":
            topics = self.extract_topics_embeddings(docs, n_topics)
            # Fallback to TF-IDF if embedding method fails
            if not topics and SKLEARN_AVAILABLE:
                logger.info("Falling back to TF-IDF+NMF")
                topics = self.extract_topics_tfidf_nmf(docs, n_topics)
        else:
            topics = []
        
        self.topics = topics
        return topics


# ==================== PIPELINE ====================

class EnhancedDataPipeline:
    """Complete data processing pipeline"""
    
    def __init__(
        self,
        min_chars: int = 300,
        min_words: int = 50,
        chunk_size: int = 800,
        target_language: str = 'en'
    ):
        self.cleaner = EnhancedTextCleaner(
            min_chars=min_chars,
            min_words=min_words,
            target_language=target_language
        )
        self.chunker = DocumentChunker(chunk_size=chunk_size)
        self.deduplicator = Deduplicator()
        self.topic_modeler = TopicModeler()
        
        self.stats = defaultdict(int)
    
    def process_raw_articles(self, articles: List[Dict]) -> List[Document]:
        """Convert raw articles to Document objects"""
        docs = []
        
        for i, article in enumerate(articles):
            # Extract fields
            content = article.get('content', '')
            title = article.get('title', f'Document {i}')
            
            # Clean text
            clean_content = self.cleaner.clean_text(content)
            clean_title = self.cleaner.clean_text(title)
            
            # Validate
            is_valid, reason = self.cleaner.is_valid_document(clean_content)
            
            if not is_valid:
                self.stats[f'filtered_{reason}'] += 1
                continue
            
            # Create document
            doc = Document(
                id=article.get('id', f'doc_{i}'),
                title=clean_title,
                content=clean_content,
                url=article.get('url', ''),
                source=article.get('source', 'unknown'),
                author=article.get('author'),
                date=article.get('date'),
                sentiment_score=article.get('sentiment_score', 0.0),
                sentiment_label=article.get('sentiment_label', 'neutral'),
                language=self.cleaner.detect_language(clean_content),
                is_valid=True
            )
            
            docs.append(doc)
        
        self.stats['raw_articles'] = len(articles)
        self.stats['valid_documents'] = len(docs)
        
        logger.info(f"Processed: {len(articles)} raw → {len(docs)} valid documents")
        
        return docs
    
    def process(
        self,
        articles: List[Dict],
        extract_topics: bool = True
    ) -> Tuple[List[Document], List[Topic]]:
        """
        Full processing pipeline
        
        Returns:
            (processed_documents, topics)
        """
        logger.info("=" * 60)
        logger.info("Starting Enhanced Data Pipeline")
        logger.info("=" * 60)
        
        # Step 1: Convert and validate
        docs = self.process_raw_articles(articles)
        
        if not docs:
            logger.error("No valid documents after filtering")
            return [], []
        
        # Step 2: Deduplicate
        docs = self.deduplicator.deduplicate(docs)
        self.stats['after_deduplication'] = len(docs)
        
        # Step 3: Chunk long documents
        docs = self.chunker.chunk_corpus(docs)
        self.stats['after_chunking'] = len(docs)
        
        logger.info(f"Pipeline stats: {dict(self.stats)}")
        
        # Step 4: Topic modeling
        topics = []
        if extract_topics:
            if len(docs) < 10:
                logger.warning(
                    f"⚠️ Only {len(docs)} documents available. "
                    "Need at least 10 for reliable topic modeling"
                )
            
            topics = self.topic_modeler.extract_topics(docs)
            self.stats['topics_found'] = len(topics)
            
            if topics:
                logger.info(f"✓ Found {len(topics)} topics")
                for topic in topics:
                    logger.info(
                        f"  Topic {topic.topic_id}: {topic.label} "
                        f"({topic.doc_count} docs)"
                    )
            else:
                logger.warning("✗ No topics found")
        
        logger.info("=" * 60)
        logger.info(f"Pipeline complete: {len(docs)} documents, {len(topics)} topics")
        logger.info("=" * 60)
        
        return docs, topics
    
    def export_to_csv(self, docs: List[Document], filename: str = 'enhanced_results.csv'):
        """Export documents to CSV with full content"""
        data = []
        
        for doc in docs:
            data.append({
                'id': doc.id,
                'title': doc.title,
                'content': doc.content,  # Full content
                'url': doc.url,
                'source': doc.source,
                'author': doc.author or '',
                'date': doc.date or '',
                'word_count': doc.word_count,
                'sentiment_score': round(doc.sentiment_score, 3),
                'sentiment_label': doc.sentiment_label,
                'language': doc.language,
                'chunk_id': doc.chunk_id or '',
                'parent_id': doc.parent_id or ''
            })
        
        df = pd.DataFrame(data)
        df.to_csv(filename, index=False, encoding='utf-8')
        logger.info(f"Exported {len(docs)} documents to {filename}")
        
        return df
    
    def export_topics(self, topics: List[Topic], filename: str = 'topics.json'):
        """Export topics to JSON"""
        topics_data = {
            'topics': [topic.to_dict() for topic in topics],
            'n_topics': len(topics),
            'generated_at': datetime.now().isoformat()
        }
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(topics_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Exported {len(topics)} topics to {filename}")
        
        return topics_data


# ==================== CONVENIENCE FUNCTIONS ====================

def run_enhanced_pipeline(
    articles: List[Dict],
    min_words: int = 50,
    chunk_size: int = 800,
    export_csv: bool = True,
    export_topics: bool = True
) -> Tuple[List[Document], List[Topic]]:
    """
    Run complete enhanced pipeline
    
    Args:
        articles: Raw article dictionaries
        min_words: Minimum words for valid document
        chunk_size: Words per chunk for long documents
        export_csv: Export results to CSV
        export_topics: Export topics to JSON
        
    Returns:
        (documents, topics)
    """
    pipeline = EnhancedDataPipeline(
        min_words=min_words,
        chunk_size=chunk_size
    )
    
    docs, topics = pipeline.process(articles, extract_topics=True)
    
    if export_csv and docs:
        pipeline.export_to_csv(docs)
    
    if export_topics and topics:
        pipeline.export_topics(topics)
    
    return docs, topics


# ==================== TESTING ====================

if __name__ == "__main__":
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Test with varied documents
    test_articles = [
        {
            'id': '1',
            'title': 'Climate Change Impact on Agriculture',
            'content': ' '.join(['Climate change affects crop yields and farming practices.'] * 100),
            'url': 'https://example.com/climate',
            'source': 'climate_blog',
            'sentiment_score': 0.2,
            'sentiment_label': 'positive'
        },
        {
            'id': '2',
            'title': 'Machine Learning Advances in 2024',
            'content': ' '.join(['AI and ML continue to revolutionize technology sectors.'] * 100),
            'url': 'https://example.com/ml',
            'source': 'tech_blog',
            'sentiment_score': 0.5,
            'sentiment_label': 'positive'
        },
        {
            'id': '3',
            'title': 'Global Economic Trends',
            'content': ' '.join(['Economic indicators show mixed signals across markets.'] * 100),
            'url': 'https://example.com/econ',
            'source': 'finance_news',
            'sentiment_score': -0.1,
            'sentiment_label': 'neutral'
        },
        # Very long document (will be chunked)
        {
            'id': '4',
            'title': 'Comprehensive Guide to Python Programming',
            'content': ' '.join(['Python is a versatile programming language used in many domains.'] * 500),
            'url': 'https://example.com/python',
            'source': 'tech_docs',
            'sentiment_score': 0.3,
            'sentiment_label': 'positive'
        },
        # Duplicate
        {
            'id': '5',
            'title': 'Climate Change Impact on Agriculture',
            'content': ' '.join(['Climate change affects crop yields and farming practices.'] * 100),
            'url': 'https://example.com/climate2',
            'source': 'climate_blog',
            'sentiment_score': 0.2,
            'sentiment_label': 'positive'
        },
        # Too short (will be filtered)
        {
            'id': '6',
            'title': 'Short article',
            'content': 'This is too short.',
            'url': 'https://example.com/short',
            'source': 'blog',
            'sentiment_score': 0.0,
            'sentiment_label': 'neutral'
        },
        # Additional diverse topics
        {
            'id': '7',
            'title': 'Healthcare Innovation',
            'content': ' '.join(['Medical technology improves patient outcomes.'] * 80),
            'url': 'https://example.com/health',
            'source': 'health_news',
            'sentiment_score': 0.6,
            'sentiment_label': 'positive'
        },
        {
            'id': '8',
            'title': 'Space Exploration Updates',
            'content': ' '.join(['Space missions discover new phenomena.'] * 90),
            'url': 'https://example.com/space',
            'source': 'science_news',
            'sentiment_score': 0.4,
            'sentiment_label': 'positive'
        },
        {
            'id': '9',
            'title': 'Renewable Energy Trends',
            'content': ' '.join(['Solar and wind power adoption increases globally.'] * 85),
            'url': 'https://example.com/energy',
            'source': 'energy_blog',
            'sentiment_score': 0.3,
            'sentiment_label': 'positive'
        },
        {
            'id': '10',
            'title': 'Cybersecurity Threats',
            'content': ' '.join(['New cyber threats emerge targeting businesses.'] * 95),
            'url': 'https://example.com/security',
            'source': 'security_news',
            'sentiment_score': -0.4,
            'sentiment_label': 'negative'
        },
    ]
    
    print("\n" + "=" * 60)
    print("Running Enhanced Pipeline Test")
    print("=" * 60)
    
    docs, topics = run_enhanced_pipeline(
        test_articles,
        min_words=50,
        chunk_size=800,
        export_csv=True,
        export_topics=True
    )
    
    print(f"\n✓ Test complete: {len(docs)} documents, {len(topics)} topics")
    print(f"✓ Results exported to: enhanced_results.csv, topics.json")