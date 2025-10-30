# sentiment_analysis.py
"""
Sentiment analysis utilities with multiple models
Used by SentimentAgent for emotion and polarity detection
"""

from typing import Dict, List, Tuple, Optional
import logging
from enum import Enum

# Sentiment analysis libraries
try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    VADER_AVAILABLE = True
except ImportError:
    VADER_AVAILABLE = False
    logging.warning("VADER not available. Install: pip install vaderSentiment")

try:
    from textblob import TextBlob
    TEXTBLOB_AVAILABLE = True
except ImportError:
    TEXTBLOB_AVAILABLE = False
    logging.warning("TextBlob not available. Install: pip install textblob")

try:
    from transformers import pipeline
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    logging.warning("Transformers not available. Install: pip install transformers")

logger = logging.getLogger(__name__)


class SentimentLabel(str, Enum):
    """Sentiment classification labels"""
    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"
    UNKNOWN = "unknown"


class SentimentModel(str, Enum):
    """Available sentiment analysis models"""
    VADER = "vader"
    TEXTBLOB = "textblob"
    TRANSFORMERS = "transformers"


class SentimentAnalyzer:
    """
    Multi-model sentiment analyzer
    Supports VADER, TextBlob, and Transformer models
    """
    
    def __init__(self, model: str = "vader"):
        """
        Initialize sentiment analyzer
        
        Args:
            model: Model to use ('vader', 'textblob', 'transformers')
        """
        self.model = model.lower()
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize the selected model"""
        if self.model == SentimentModel.VADER:
            if not VADER_AVAILABLE:
                raise ImportError("VADER not available. Install: pip install vaderSentiment")
            self.analyzer = SentimentIntensityAnalyzer()
            logger.info("Initialized VADER sentiment analyzer")
            
        elif self.model == SentimentModel.TEXTBLOB:
            if not TEXTBLOB_AVAILABLE:
                raise ImportError("TextBlob not available. Install: pip install textblob")
            self.analyzer = None  # TextBlob doesn't need initialization
            logger.info("Initialized TextBlob sentiment analyzer")
            
        elif self.model == SentimentModel.TRANSFORMERS:
            if not TRANSFORMERS_AVAILABLE:
                raise ImportError("Transformers not available. Install: pip install transformers")
            self.analyzer = pipeline(
                "sentiment-analysis",
                model="distilbert-base-uncased-finetuned-sst-2-english"
            )
            logger.info("Initialized Transformers sentiment analyzer")
            
        else:
            raise ValueError(f"Unknown model: {self.model}. Use: vader, textblob, or transformers")
    
    def analyze(self, text: str) -> Dict[str, float]:
        """
        Analyze sentiment of text
        
        Args:
            text: Input text
            
        Returns:
            Dict with sentiment scores
        """
        if not text or not text.strip():
            return {
                'score': 0.0,
                'label': SentimentLabel.UNKNOWN,
                'confidence': 0.0
            }
        
        if self.model == SentimentModel.VADER:
            return self._analyze_vader(text)
        elif self.model == SentimentModel.TEXTBLOB:
            return self._analyze_textblob(text)
        elif self.model == SentimentModel.TRANSFORMERS:
            return self._analyze_transformers(text)
    
    def _analyze_vader(self, text: str) -> Dict[str, float]:
        """Analyze using VADER"""
        scores = self.analyzer.polarity_scores(text)
        
        # VADER returns: neg, neu, pos, compound
        compound = scores['compound']
        
        # Classify
        if compound >= 0.05:
            label = SentimentLabel.POSITIVE
        elif compound <= -0.05:
            label = SentimentLabel.NEGATIVE
        else:
            label = SentimentLabel.NEUTRAL
        
        return {
            'score': compound,  # -1 to 1
            'label': label,
            'confidence': abs(compound),
            'details': {
                'positive': scores['pos'],
                'negative': scores['neg'],
                'neutral': scores['neu']
            }
        }
    
    def _analyze_textblob(self, text: str) -> Dict[str, float]:
        """Analyze using TextBlob"""
        blob = TextBlob(text)
        polarity = blob.sentiment.polarity
        subjectivity = blob.sentiment.subjectivity
        
        # Classify
        if polarity > 0.1:
            label = SentimentLabel.POSITIVE
        elif polarity < -0.1:
            label = SentimentLabel.NEGATIVE
        else:
            label = SentimentLabel.NEUTRAL
        
        return {
            'score': polarity,  # -1 to 1
            'label': label,
            'confidence': abs(polarity),
            'details': {
                'subjectivity': subjectivity
            }
        }
    
    def _analyze_transformers(self, text: str) -> Dict[str, float]:
        """Analyze using Transformers"""
        # Truncate long texts (transformers have token limits)
        if len(text) > 500:
            text = text[:500]
        
        result = self.analyzer(text)[0]
        
        # Convert label
        label_map = {
            'POSITIVE': SentimentLabel.POSITIVE,
            'NEGATIVE': SentimentLabel.NEGATIVE,
            'NEUTRAL': SentimentLabel.NEUTRAL
        }
        
        label = label_map.get(result['label'], SentimentLabel.UNKNOWN)
        
        # Convert to -1 to 1 score
        score = result['score'] if label == SentimentLabel.POSITIVE else -result['score']
        
        return {
            'score': score,
            'label': label,
            'confidence': result['score'],
            'details': {
                'model_label': result['label']
            }
        }
    
    def analyze_batch(self, texts: List[str]) -> List[Dict[str, float]]:
        """
        Analyze multiple texts
        
        Args:
            texts: List of texts
            
        Returns:
            List of sentiment results
        """
        results = []
        
        for text in texts:
            result = self.analyze(text)
            results.append(result)
        
        return results


class ArticleSentimentAnalyzer:
    """
    Analyze sentiment for complete articles with comments
    """
    
    def __init__(self, model: str = "vader"):
        self.analyzer = SentimentAnalyzer(model=model)
    
    def analyze_article(self, article: Dict) -> Dict:
        """
        Analyze sentiment for article and its comments
        
        Args:
            article: Article dict with 'content' and 'comments'
            
        Returns:
            Article with sentiment analysis added
        """
        # Analyze main content
        content_sentiment = self.analyzer.analyze(article.get('content', ''))
        
        # Analyze comments
        comments = article.get('comments', [])
        comment_sentiments = []
        
        for comment in comments:
            comment_result = self.analyzer.analyze(comment)
            comment_sentiments.append(comment_result['score'])
        
        # Calculate averages
        avg_comment_sentiment = (
            sum(comment_sentiments) / len(comment_sentiments)
            if comment_sentiments else 0.0
        )
        
        # Add sentiment data
        article_with_sentiment = {
            **article,
            'sentiment_score': content_sentiment['score'],
            'sentiment_label': content_sentiment['label'],
            'sentiment_confidence': content_sentiment['confidence'],
            'sentiment_details': content_sentiment.get('details', {}),
            'comment_sentiments': comment_sentiments,
            'avg_comment_sentiment': avg_comment_sentiment,
            'engagement_score': len(comments)
        }
        
        return article_with_sentiment
    
    def analyze_batch(self, articles: List[Dict]) -> List[Dict]:
        """
        Analyze sentiment for multiple articles
        
        Args:
            articles: List of article dictionaries
            
        Returns:
            Articles with sentiment analysis
        """
        results = []
        
        for article in articles:
            result = self.analyze_article(article)
            results.append(result)
        
        logger.info(f"Sentiment analysis complete for {len(articles)} articles")
        
        return results


# Convenience function
def analyze_sentiment(
    articles: List[Dict],
    model: str = "vader"
) -> List[Dict]:
    """
    Analyze sentiment for articles
    
    Args:
        articles: List of articles with 'content' field
        model: Model to use ('vader', 'textblob', 'transformers')
        
    Returns:
        Articles with sentiment scores
    """
    analyzer = ArticleSentimentAnalyzer(model=model)
    return analyzer.analyze_batch(articles)


# Statistical functions
def calculate_sentiment_statistics(articles: List[Dict]) -> Dict[str, float]:
    """
    Calculate sentiment statistics across articles
    
    Args:
        articles: Articles with sentiment_score field
        
    Returns:
        Statistical summary
    """
    if not articles:
        return {}
    
    scores = [a.get('sentiment_score', 0) for a in articles]
    
    stats = {
        'mean': sum(scores) / len(scores),
        'min': min(scores),
        'max': max(scores),
        'positive_count': sum(1 for s in scores if s > 0.1),
        'negative_count': sum(1 for s in scores if s < -0.1),
        'neutral_count': sum(1 for s in scores if -0.1 <= s <= 0.1),
    }
    
    return stats


if __name__ == "__main__":
    # Test sentiment analysis
    test_texts = [
        "This is a great product! I love it!",
        "Terrible experience. Very disappointed.",
        "It's okay, nothing special."
    ]
    
    analyzer = SentimentAnalyzer(model="vader")
    
    for text in test_texts:
        result = analyzer.analyze(text)
        print(f"\nText: {text}")
        print(f"Score: {result['score']:.2f}")
        print(f"Label: {result['label']}")
        print(f"Confidence: {result['confidence']:.2f}")