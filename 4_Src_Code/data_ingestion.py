# data_ingestion.py
"""
Web scraping and data ingestion module
Used by CrawlerAgent for fetching online content
"""

import requests
from bs4 import BeautifulSoup
from urllib.robotparser import RobotFileParser
from urllib.parse import urlparse, urljoin
import time
from typing import List, Dict, Optional
import logging
from datetime import datetime

logger = logging.getLogger(__name__)


class WebScraper:
    """
    Web scraping utility with robots.txt compliance
    """
    
    def __init__(
        self,
        user_agent: str = "Agentic-Sentiment-Bot/1.0",
        rate_limit: float = 2.0,
        timeout: int = 30
    ):
        self.user_agent = user_agent
        self.rate_limit = rate_limit
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({'User-Agent': self.user_agent})
        self.last_request_time = {}
        
    def check_robots_txt(self, url: str) -> bool:
        """
        Check if URL is allowed by robots.txt
        """
        try:
            parsed = urlparse(url)
            robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
            
            rp = RobotFileParser()
            rp.set_url(robots_url)
            rp.read()
            
            return rp.can_fetch(self.user_agent, url)
        except Exception as e:
            logger.warning(f"Could not check robots.txt for {url}: {e}")
            return True  # If can't check, assume allowed
    
    def _apply_rate_limit(self, domain: str):
        """Apply rate limiting per domain"""
        current_time = time.time()
        
        if domain in self.last_request_time:
            elapsed = current_time - self.last_request_time[domain]
            if elapsed < self.rate_limit:
                sleep_time = self.rate_limit - elapsed
                logger.debug(f"Rate limiting: sleeping {sleep_time:.2f}s for {domain}")
                time.sleep(sleep_time)
        
        self.last_request_time[domain] = time.time()
    
    def scrape_url(self, url: str) -> Optional[Dict]:
        """
        Scrape a single URL
        
        Returns:
            Dict with title, content, author, date, comments
        """
        try:
            # Check robots.txt
            if not self.check_robots_txt(url):
                logger.warning(f"Skipping {url} - disallowed by robots.txt")
                return None
            
            # Apply rate limiting
            parsed = urlparse(url)
            domain = parsed.netloc
            self._apply_rate_limit(domain)
            
            # Fetch page
            logger.info(f"Scraping: {url}")
            response = self.session.get(url, timeout=self.timeout)
            response.raise_for_status()
            
            # Parse HTML
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Extract data
            result = {
                'url': url,
                'title': self._extract_title(soup),
                'content': self._extract_content(soup),
                'author': self._extract_author(soup),
                'date': self._extract_date(soup),
                'comments': self._extract_comments(soup),
                'scraped_at': datetime.utcnow().isoformat(),
                'status_code': response.status_code
            }
            
            logger.info(f"Successfully scraped: {url}")
            return result
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Failed to scrape {url}: {e}")
            return None
        except Exception as e:
            logger.error(f"Error parsing {url}: {e}")
            return None
    
    def _extract_title(self, soup: BeautifulSoup) -> str:
        """Extract article title"""
        # Try multiple selectors
        title = (
            soup.find('h1') or
            soup.find('title') or
            soup.find('meta', property='og:title')
        )
        
        if title:
            if title.name == 'meta':
                return title.get('content', '').strip()
            return title.get_text().strip()
        
        return 'Untitled'
    
    def _extract_content(self, soup: BeautifulSoup) -> str:
        """Extract main article content"""
        # Remove script and style elements
        for script in soup(['script', 'style', 'nav', 'footer', 'header']):
            script.decompose()
        
        # Try common article selectors
        article = (
            soup.find('article') or
            soup.find('div', class_=['content', 'article', 'post', 'entry-content']) or
            soup.find('main')
        )
        
        if article:
            # Get all paragraphs
            paragraphs = article.find_all('p')
            content = ' '.join([p.get_text().strip() for p in paragraphs])
        else:
            # Fallback: all paragraphs
            paragraphs = soup.find_all('p')
            content = ' '.join([p.get_text().strip() for p in paragraphs])
        
        return content.strip()
    
    def _extract_author(self, soup: BeautifulSoup) -> Optional[str]:
        """Extract author name"""
        author = (
            soup.find('meta', attrs={'name': 'author'}) or
            soup.find('span', class_=['author', 'by-author']) or
            soup.find('a', rel='author')
        )
        
        if author:
            if author.name == 'meta':
                return author.get('content', '').strip()
            return author.get_text().strip()
        
        return None
    
    def _extract_date(self, soup: BeautifulSoup) -> Optional[str]:
        """Extract publication date"""
        date = (
            soup.find('time') or
            soup.find('meta', property='article:published_time') or
            soup.find('span', class_=['date', 'published'])
        )
        
        if date:
            if date.name == 'time':
                return date.get('datetime') or date.get_text().strip()
            elif date.name == 'meta':
                return date.get('content', '').strip()
            return date.get_text().strip()
        
        return None
    
    def _extract_comments(self, soup: BeautifulSoup) -> List[str]:
        """Extract comments from page"""
        comments = []
        
        # Try common comment selectors
        comment_sections = soup.find_all(['div', 'li'], class_=[
            'comment', 'comment-body', 'comment-content',
            'reply', 'user-comment'
        ])
        
        for comment in comment_sections[:50]:  # Limit to 50 comments
            text = comment.get_text().strip()
            if len(text) > 10:  # Skip very short comments
                comments.append(text)
        
        return comments
    
    def scrape_multiple(self, urls: List[str]) -> List[Dict]:
        """
        Scrape multiple URLs
        
        Args:
            urls: List of URLs to scrape
            
        Returns:
            List of scraped data dictionaries
        """
        results = []
        
        for url in urls:
            result = self.scrape_url(url)
            if result:
                results.append(result)
        
        logger.info(f"Scraping complete: {len(results)}/{len(urls)} successful")
        return results


# Convenience function
def scrape_urls(
    urls: List[str],
    user_agent: str = "Agentic-Sentiment-Bot/1.0",
    rate_limit: float = 2.0
) -> List[Dict]:
    """
    Scrape multiple URLs with rate limiting
    
    Args:
        urls: List of URLs to scrape
        user_agent: User agent string
        rate_limit: Seconds between requests
        
    Returns:
        List of scraped articles
    """
    scraper = WebScraper(user_agent=user_agent, rate_limit=rate_limit)
    return scraper.scrape_multiple(urls)


if __name__ == "__main__":
    # Test scraping
    test_urls = [
        "https://example.com",
    ]
    
    results = scrape_urls(test_urls)
    
    for result in results:
        print(f"\nTitle: {result['title']}")
        print(f"Content length: {len(result['content'])} chars")
        print(f"Comments: {len(result['comments'])}")