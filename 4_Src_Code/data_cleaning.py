# data_cleaning.py
"""
Data cleaning and preprocessing utilities
Used by CleanerAgent for data preparation
"""

import re
from html import unescape
from typing import List, Dict, Optional
import logging
from langdetect import detect, LangDetectException

logger = logging.getLogger(__name__)


class TextCleaner:
    """
    Text cleaning and preprocessing utilities
    """
    
    def __init__(self, min_word_count: int = 50, target_language: str = 'en'):
        self.min_word_count = min_word_count
        self.target_language = target_language
    
    def clean_html(self, text: str) -> str:
        """Remove HTML entities and tags"""
        # Unescape HTML entities
        text = unescape(text)
        
        # Remove HTML tags
        text = re.sub(r'<[^>]+>', '', text)
        
        return text
    
    def normalize_whitespace(self, text: str) -> str:
        """Normalize whitespace and newlines"""
        # Replace multiple spaces with single space
        text = re.sub(r'\s+', ' ', text)
        
        # Remove leading/trailing whitespace
        text = text.strip()
        
        return text
    
    def remove_special_chars(self, text: str, keep_punctuation: bool = True) -> str:
        """Remove special characters while keeping text readable"""
        if keep_punctuation:
            # Keep alphanumeric, spaces, and basic punctuation
            text = re.sub(r'[^\w\s.,!?;:\'-]', '', text)
        else:
            # Keep only alphanumeric and spaces
            text = re.sub(r'[^\w\s]', '', text)
        
        return text
    
    def remove_urls(self, text: str) -> str:
        """Remove URLs from text"""
        # Remove http(s) URLs
        text = re.sub(r'https?://\S+', '', text)
        
        # Remove www URLs
        text = re.sub(r'www\.\S+', '', text)
        
        return text
    
    def remove_emails(self, text: str) -> str:
        """Remove email addresses"""
        text = re.sub(r'\S+@\S+', '', text)
        return text
    
    def detect_language(self, text: str) -> Optional[str]:
        """Detect text language"""
        try:
            if len(text) < 20:
                return None
            return detect(text)
        except LangDetectException:
            return None
    
    def clean_text(self, text: str, aggressive: bool = False) -> str:
        """
        Comprehensive text cleaning
        
        Args:
            text: Input text
            aggressive: If True, removes more content (URLs, emails)
            
        Returns:
            Cleaned text
        """
        # Step 1: HTML cleaning
        text = self.clean_html(text)
        
        # Step 2: Remove URLs and emails (optional)
        if aggressive:
            text = self.remove_urls(text)
            text = self.remove_emails(text)
        
        # Step 3: Remove special characters
        text = self.remove_special_chars(text, keep_punctuation=True)
        
        # Step 4: Normalize whitespace
        text = self.normalize_whitespace(text)
        
        return text
    
    def is_valid_content(self, text: str) -> bool:
        """
        Check if content is valid for analysis
        
        Returns:
            True if content meets quality criteria
        """
        if not text or not text.strip():
            return False
        
        # Check word count
        word_count = len(text.split())
        if word_count < self.min_word_count:
            logger.debug(f"Content too short: {word_count} words")
            return False
        
        # Check language
        lang = self.detect_language(text)
        if lang and lang != self.target_language:
            logger.debug(f"Wrong language: {lang}")
            return False
        
        return True


class DataCleaner:
    """
    Clean scraped data for analysis
    """
    
    def __init__(
        self,
        min_word_count: int = 50,
        target_language: str = 'en',
        remove_duplicates: bool = True
    ):
        self.text_cleaner = TextCleaner(min_word_count, target_language)
        self.remove_duplicates = remove_duplicates
        self.seen_content = set()
    
    def clean_article(self, article: Dict) -> Optional[Dict]:
        """
        Clean a single article
        
        Args:
            article: Article dictionary with 'content', 'title', etc.
            
        Returns:
            Cleaned article or None if invalid
        """
        try:
            # Clean title
            title = self.text_cleaner.clean_text(
                article.get('title', ''),
                aggressive=False
            )
            
            # Clean content
            content = self.text_cleaner.clean_text(
                article.get('content', ''),
                aggressive=True
            )
            
            # Validate content
            if not self.text_cleaner.is_valid_content(content):
                logger.info(f"Invalid content for: {title[:50]}")
                return None
            
            # Check for duplicates
            if self.remove_duplicates:
                content_hash = hash(content[:500])  # Hash first 500 chars
                if content_hash in self.seen_content:
                    logger.info(f"Duplicate content: {title[:50]}")
                    return None
                self.seen_content.add(content_hash)
            
            # Clean comments
            comments = []
            for comment in article.get('comments', []):
                clean_comment = self.text_cleaner.clean_text(comment, aggressive=True)
                if len(clean_comment.split()) >= 3:  # At least 3 words
                    comments.append(clean_comment)
            
            # Create cleaned article
            cleaned = {
                'url': article.get('url', ''),
                'title': title,
                'content': content,
                'author': article.get('author'),
                'date': article.get('date'),
                'comments': comments,
                'word_count': len(content.split()),
                'char_count': len(content),
                'comment_count': len(comments)
            }
            
            return cleaned
            
        except Exception as e:
            logger.error(f"Error cleaning article: {e}")
            return None
    
    def clean_batch(self, articles: List[Dict]) -> List[Dict]:
        """
        Clean multiple articles
        
        Args:
            articles: List of article dictionaries
            
        Returns:
            List of cleaned articles
        """
        cleaned_articles = []
        
        for article in articles:
            cleaned = self.clean_article(article)
            if cleaned:
                cleaned_articles.append(cleaned)
        
        logger.info(
            f"Cleaning complete: {len(cleaned_articles)}/{len(articles)} "
            f"articles retained ({len(articles) - len(cleaned_articles)} removed)"
        )
        
        return cleaned_articles
    
    def reset_duplicate_check(self):
        """Reset duplicate tracking"""
        self.seen_content.clear()


# Convenience function
def clean_scraped_data(
    articles: List[Dict],
    min_word_count: int = 50,
    target_language: str = 'en'
) -> List[Dict]:
    """
    Clean scraped articles
    
    Args:
        articles: List of scraped articles
        min_word_count: Minimum word count for valid content
        target_language: Target language code (e.g., 'en')
        
    Returns:
        List of cleaned articles
    """
    cleaner = DataCleaner(
        min_word_count=min_word_count,
        target_language=target_language,
        remove_duplicates=True
    )
    
    return cleaner.clean_batch(articles)


if __name__ == "__main__":
    # Test cleaning
    test_data = [
        {
            'title': '<h1>Test Article</h1>',
            'content': 'This is a test article with some content. ' * 20,
            'url': 'https://example.com/test',
            'comments': ['Great article!', 'Very helpful', 'Thanks!']
        }
    ]
    
    cleaned = clean_scraped_data(test_data)
    
    for article in cleaned:
        print(f"\nTitle: {article['title']}")
        print(f"Word count: {article['word_count']}")
        print(f"Comments: {article['comment_count']}")