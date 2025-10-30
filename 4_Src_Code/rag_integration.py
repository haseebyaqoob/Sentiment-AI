# rag_integration.py - Retrieval-Augmented Generation Module
"""
RAG implementation using FAISS vector store and Sentence Transformers
Provides context-aware insights by retrieving relevant articles
"""

import numpy as np
from typing import List, Dict, Any, Optional
from sentence_transformers import SentenceTransformer
import faiss
import json
import pickle
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class RAGSystem:
    """
    Retrieval-Augmented Generation System
    Uses FAISS for efficient similarity search and retrieval
    """
    
    def __init__(
        self,
        embedding_model: str = "all-MiniLM-L6-v2",
        vector_store_path: str = "./7_Results/vector_store"
    ):
        """
        Initialize RAG system
        
        Args:
            embedding_model: Sentence transformer model name
            vector_store_path: Path to store/load vector database
        """
        self.embedding_model_name = embedding_model
        self.embedding_model = SentenceTransformer(embedding_model)
        self.vector_store_path = Path(vector_store_path)
        self.vector_store_path.mkdir(parents=True, exist_ok=True)
        
        # Vector database
        self.index = None
        self.documents = []
        self.metadata = []
        
        # Dimension of embeddings
        self.embedding_dim = self.embedding_model.get_sentence_embedding_dimension()
        
        logger.info(f"RAG system initialized with model: {embedding_model}")
    
    def create_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Create embeddings for texts
        
        Args:
            texts: List of text strings
            
        Returns:
            Array of embeddings
        """
        logger.info(f"Creating embeddings for {len(texts)} texts")
        embeddings = self.embedding_model.encode(
            texts,
            show_progress_bar=True,
            batch_size=32
        )
        return embeddings.astype('float32')
    
    def build_index(self, articles: List[Dict[str, Any]]):
        """
        Build FAISS index from articles
        
        Args:
            articles: List of article dictionaries with 'content' field
        """
        logger.info(f"Building FAISS index for {len(articles)} articles")
        
        # Extract texts and metadata
        texts = []
        for article in articles:
            # Combine title and content for better context
            text = f"{article.get('title', '')} {article.get('content', '')}"
            texts.append(text)
            
            # Store metadata
            self.metadata.append({
                'url': article.get('url', ''),
                'title': article.get('title', ''),
                'sentiment_score': article.get('sentiment_score'),
                'sentiment_label': article.get('sentiment_label'),
                'topic_keywords': article.get('topic_keywords', []),
            })
        
        # Create embeddings
        embeddings = self.create_embeddings(texts)
        
        # Build FAISS index
        self.index = faiss.IndexFlatL2(self.embedding_dim)
        self.index.add(embeddings)
        
        # Store documents
        self.documents = texts
        
        logger.info(f"FAISS index built with {self.index.ntotal} vectors")
    
    def search(
        self,
        query: str,
        top_k: int = 5,
        filter_sentiment: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Search for relevant documents
        
        Args:
            query: Search query
            top_k: Number of results to return
            filter_sentiment: Optional sentiment filter ('positive', 'negative', 'neutral')
            
        Returns:
            List of relevant documents with metadata
        """
        if self.index is None or self.index.ntotal == 0:
            logger.warning("Index is empty, returning empty results")
            return []
        
        # Create query embedding
        query_embedding = self.create_embeddings([query])
        
        # Search
        distances, indices = self.index.search(query_embedding, min(top_k * 2, self.index.ntotal))
        
        # Collect results
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < len(self.documents):
                metadata = self.metadata[idx]
                
                # Apply sentiment filter if specified
                if filter_sentiment and metadata.get('sentiment_label') != filter_sentiment:
                    continue
                
                results.append({
                    'text': self.documents[idx][:500],  # Truncate for display
                    'distance': float(dist),
                    'similarity': 1 / (1 + float(dist)),  # Convert distance to similarity
                    **metadata
                })
                
                if len(results) >= top_k:
                    break
        
        return results
    
    def get_context_for_query(
        self,
        query: str,
        top_k: int = 3,
        max_context_length: int = 2000
    ) -> str:
        """
        Get relevant context for a query (for LLM prompts)
        
        Args:
            query: Query string
            top_k: Number of documents to retrieve
            max_context_length: Maximum context length in characters
            
        Returns:
            Formatted context string
        """
        results = self.search(query, top_k=top_k)
        
        if not results:
            return "No relevant context found."
        
        context_parts = []
        current_length = 0
        
        for i, result in enumerate(results, 1):
            part = f"\n[Document {i}]\nTitle: {result['title']}\nSentiment: {result['sentiment_label']} ({result['sentiment_score']:.2f})\nContent: {result['text']}\n"
            
            if current_length + len(part) > max_context_length:
                break
            
            context_parts.append(part)
            current_length += len(part)
        
        return "".join(context_parts)
    
    def get_sentiment_insights(self, articles: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Extract insights using RAG
        
        Args:
            articles: List of analyzed articles
            
        Returns:
            Dictionary of insights
        """
        # Build index
        self.build_index(articles)
        
        insights = {}
        
        # Find most positive content
        positive_results = self.search(
            "positive feedback success achievement",
            top_k=3,
            filter_sentiment='positive'
        )
        insights['most_positive'] = positive_results
        
        # Find most negative content
        negative_results = self.search(
            "criticism problem issue concern complaint",
            top_k=3,
            filter_sentiment='negative'
        )
        insights['most_negative'] = negative_results
        
        # Find trending topics
        topic_results = self.search(
            "trending popular discussion debate",
            top_k=5
        )
        insights['trending_topics'] = topic_results
        
        return insights
    
    def save_index(self, job_id: str):
        """
        Save FAISS index and metadata to disk
        
        Args:
            job_id: Job identifier for naming files
        """
        if self.index is None:
            logger.warning("No index to save")
            return
        
        index_path = self.vector_store_path / f"{job_id}_index.faiss"
        metadata_path = self.vector_store_path / f"{job_id}_metadata.pkl"
        documents_path = self.vector_store_path / f"{job_id}_documents.json"
        
        # Save FAISS index
        faiss.write_index(self.index, str(index_path))
        
        # Save metadata
        with open(metadata_path, 'wb') as f:
            pickle.dump(self.metadata, f)
        
        # Save documents
        with open(documents_path, 'w') as f:
            json.dump(self.documents, f)
        
        logger.info(f"Index saved to {self.vector_store_path}")
    
    def load_index(self, job_id: str):
        """
        Load FAISS index and metadata from disk
        
        Args:
            job_id: Job identifier
        """
        index_path = self.vector_store_path / f"{job_id}_index.faiss"
        metadata_path = self.vector_store_path / f"{job_id}_metadata.pkl"
        documents_path = self.vector_store_path / f"{job_id}_documents.json"
        
        if not index_path.exists():
            logger.warning(f"Index file not found: {index_path}")
            return
        
        # Load FAISS index
        self.index = faiss.read_index(str(index_path))
        
        # Load metadata
        with open(metadata_path, 'rb') as f:
            self.metadata = pickle.load(f)
        
        # Load documents
        with open(documents_path, 'r') as f:
            self.documents = json.load(f)
        
        logger.info(f"Index loaded: {self.index.ntotal} vectors")


# ============= INTEGRATION WITH GEMINI =============

class RAGWithGemini:
    """
    RAG system integrated with Google Gemini for enhanced insights
    """
    
    def __init__(self, api_key: str, rag_system: Optional[RAGSystem] = None):
        """
        Initialize RAG with Gemini
        
        Args:
            api_key: Google API key
            rag_system: Optional existing RAG system
        """
        import google.generativeai as genai
        
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel('gemini-pro')
        self.rag = rag_system or RAGSystem()
        
        logger.info("RAG with Gemini initialized")
    
    def generate_insights(
        self,
        articles: List[Dict[str, Any]],
        focus_area: str = "overall sentiment"
    ) -> str:
        """
        Generate AI-powered insights using RAG + Gemini
        
        Args:
            articles: List of analyzed articles
            focus_area: Area to focus insights on
            
        Returns:
            Generated insights text
        """
        # Build RAG index
        self.rag.build_index(articles)
        
        # Get relevant context
        context = self.rag.get_context_for_query(focus_area, top_k=5)
        
        # Create prompt
        prompt = f"""You are an expert sentiment analyst. Based on the following articles about "{focus_area}", 
provide actionable insights and trends.

Context from analyzed articles:
{context}

Please provide:
1. Overall sentiment trend and its implications
2. Key topics driving positive vs negative sentiment
3. Actionable recommendations based on the analysis
4. Notable patterns or anomalies

Keep the response concise and professional (max 500 words)."""
        
        # Generate with Gemini
        try:
            response = self.model.generate_content(prompt)
            insights = response.text
            logger.info("Gemini insights generated successfully")
            return insights
        except Exception as e:
            logger.error(f"Failed to generate Gemini insights: {e}")
            return f"Error generating insights: {str(e)}"
    
    def generate_summary(
        self,
        articles: List[Dict[str, Any]],
        summary_type: str = "executive"
    ) -> str:
        """
        Generate different types of summaries
        
        Args:
            articles: Analyzed articles
            summary_type: Type of summary ('executive', 'technical', 'detailed')
            
        Returns:
            Generated summary
        """
        # Calculate statistics
        total = len(articles)
        avg_sentiment = np.mean([a.get('sentiment_score', 0) for a in articles])
        sentiment_dist = {}
        for a in articles:
            label = a.get('sentiment_label', 'unknown')
            sentiment_dist[label] = sentiment_dist.get(label, 0) + 1
        
        # Get RAG context
        self.rag.build_index(articles)
        insights_data = self.rag.get_sentiment_insights(articles)
        
        # Build prompt based on summary type
        prompts = {
            'executive': f"""Create an executive summary of sentiment analysis for {total} articles.
Average sentiment: {avg_sentiment:.2f}
Distribution: {sentiment_dist}

Focus on: Business implications, key takeaways, and recommendations.""",
            
            'technical': f"""Create a technical analysis summary of {total} articles.
Include: Statistical analysis, methodology notes, and data quality observations.""",
            
            'detailed': f"""Create a detailed sentiment report covering all aspects of {total} analyzed articles.
Include specific examples, trends, and comprehensive insights."""
        }
        
        prompt = prompts.get(summary_type, prompts['executive'])
        
        try:
            response = self.model.generate_content(prompt)
            return response.text
        except Exception as e:
            logger.error(f"Failed to generate summary: {e}")
            return f"Error: {str(e)}"


# ============= EXAMPLE USAGE =============

if __name__ == "__main__":
    # Example articles
    sample_articles = [
        {
            'title': 'AI Revolution in Healthcare',
            'content': 'Artificial intelligence is transforming healthcare with improved diagnostics...',
            'url': 'https://example.com/ai-healthcare',
            'sentiment_score': 0.8,
            'sentiment_label': 'positive',
            'topic_keywords': ['AI', 'healthcare', 'innovation']
        },
        {
            'title': 'Privacy Concerns with AI',
            'content': 'Growing concerns about data privacy in AI applications...',
            'url': 'https://example.com/ai-privacy',
            'sentiment_score': -0.4,
            'sentiment_label': 'negative',
            'topic_keywords': ['AI', 'privacy', 'concerns']
        }
    ]
    
    # Initialize RAG
    rag = RAGSystem()
    rag.build_index(sample_articles)
    
    # Search
    results = rag.search("artificial intelligence benefits", top_k=2)
    print("Search Results:", results)
    
    # Get context
    context = rag.get_context_for_query("AI in healthcare")
    print("\nContext:", context)
    
    # Save/Load
    rag.save_index("test_job")
    rag.load_index("test_job")
    
    print("\n✓ RAG system demo completed")