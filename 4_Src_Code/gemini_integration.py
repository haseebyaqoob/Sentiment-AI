# gemini_integration.py
"""
Gemini AI Integration for Smart Topic Naming and Insights
Adds intelligent analysis on top of statistical topic modeling
"""

import os
import logging
from typing import List, Dict, Any, Optional
import json
from datetime import datetime

logger = logging.getLogger(__name__)

# Check for Gemini API availability
GEMINI_AVAILABLE = False
try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
    logger.info("Google Gemini API available")
except ImportError:
    logger.warning("google-generativeai not installed. Install: pip install google-generativeai")


class GeminiTopicAnalyzer:
    """
    Uses Gemini AI to generate human-readable topic names and insights
    """
    
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv('GEMINI_API_KEY')
        self.model = None
        self.available = False
        
        if GEMINI_AVAILABLE and self.api_key:
            try:
                genai.configure(api_key=self.api_key)
                self.model = genai.GenerativeModel('gemini-pro')
                self.available = True
                logger.info("Gemini AI initialized successfully")
            except Exception as e:
                logger.error(f"Failed to initialize Gemini: {e}")
        else:
            logger.warning("Gemini not available - using fallback naming")
    
    def generate_topic_name(
        self,
        topic_keywords: List[str],
        sample_titles: List[str]
    ) -> str:
        """
        Generate a human-readable topic name using Gemini
        
        Args:
            topic_keywords: Top keywords for the topic
            sample_titles: Sample article titles from this topic
            
        Returns:
            Human-readable topic name
        """
        if not self.available:
            # Fallback: Use top keywords
            return self._fallback_topic_name(topic_keywords)
        
        try:
            # Create prompt for Gemini
            prompt = f"""
Based on these keywords and article titles, generate a concise, descriptive topic name (2-4 words max).

Keywords: {', '.join(topic_keywords[:10])}

Sample Titles:
{chr(10).join(f'- {title}' for title in sample_titles[:5])}

Respond with ONLY the topic name, nothing else. Make it catchy and descriptive.
Examples: "Climate Change Crisis", "AI Technology Trends", "Global Economic Outlook"
"""
            
            response = self.model.generate_content(prompt)
            topic_name = response.text.strip().strip('"\'')
            
            # Validate length
            if len(topic_name) > 50:
                topic_name = topic_name[:50]
            
            logger.info(f"Generated topic name: {topic_name}")
            return topic_name
            
        except Exception as e:
            logger.error(f"Gemini topic naming failed: {e}")
            return self._fallback_topic_name(topic_keywords)
    
    def _fallback_topic_name(self, keywords: List[str]) -> str:
        """Fallback topic naming when Gemini is unavailable"""
        # Take top 2-3 keywords and capitalize
        top_words = [w.capitalize() for w in keywords[:3]]
        return " & ".join(top_words)
    
    def generate_article_summary(
        self,
        title: str,
        content: str,
        max_words: int = 100
    ) -> str:
        """
        Generate a concise summary of an article
        
        Args:
            title: Article title
            content: Article content
            max_words: Maximum words in summary
            
        Returns:
            Article summary
        """
        if not self.available:
            # Fallback: Use first N words
            words = content.split()[:max_words]
            return ' '.join(words) + '...'
        
        try:
            # Truncate content for API limits
            content_preview = content[:5000]
            
            prompt = f"""
Summarize this article in {max_words} words or less. Be concise and capture the main points.

Title: {title}

Content: {content_preview}

Summary:
"""
            
            response = self.model.generate_content(prompt)
            summary = response.text.strip()
            
            # Ensure it's not too long
            words = summary.split()
            if len(words) > max_words * 1.5:
                summary = ' '.join(words[:max_words]) + '...'
            
            return summary
            
        except Exception as e:
            logger.error(f"Gemini summarization failed: {e}")
            words = content.split()[:max_words]
            return ' '.join(words) + '...'
    
    def generate_sentiment_insights(
        self,
        summary_stats: Dict[str, Any],
        top_articles: List[Dict]
    ) -> str:
        """
        Generate AI-powered insights about sentiment trends
        
        Args:
            summary_stats: Overall statistics
            top_articles: Top articles by engagement/sentiment
            
        Returns:
            Insights text
        """
        if not self.available:
            return self._fallback_insights(summary_stats)
        
        try:
            prompt = f"""
Analyze this sentiment data and provide 2-3 key insights (max 150 words).

Statistics:
- Total Articles: {summary_stats.get('total_articles', 0)}
- Average Sentiment: {summary_stats.get('avg_sentiment', 0):.2f} (range: -1 to 1)
- Sentiment Distribution: {summary_stats.get('sentiment_distribution', {})}

Top Articles:
{chr(10).join(f"- {a.get('title', 'N/A')[:80]} (sentiment: {a.get('sentiment_score', 0):.2f})" for a in top_articles[:5])}

Provide insights about:
1. Overall sentiment trend
2. Notable patterns or outliers
3. Key themes or concerns

Be specific and data-driven.
"""
            
            response = self.model.generate_content(prompt)
            insights = response.text.strip()
            
            return insights
            
        except Exception as e:
            logger.error(f"Gemini insights generation failed: {e}")
            return self._fallback_insights(summary_stats)
    
    def _fallback_insights(self, summary_stats: Dict) -> str:
        """Generate basic insights without AI"""
        avg_sent = summary_stats.get('avg_sentiment', 0)
        total = summary_stats.get('total_articles', 0)
        dist = summary_stats.get('sentiment_distribution', {})
        
        if avg_sent > 0.2:
            tone = "predominantly positive"
        elif avg_sent < -0.2:
            tone = "predominantly negative"
        else:
            tone = "mostly neutral"
        
        insights = f"Analysis of {total} articles shows {tone} sentiment (avg: {avg_sent:.2f}). "
        insights += f"Distribution: {dist.get('positive', 0)} positive, "
        insights += f"{dist.get('neutral', 0)} neutral, {dist.get('negative', 0)} negative."
        
        return insights
    
    def extract_entities(self, text: str) -> Dict[str, List[str]]:
        """
        Extract named entities (people, orgs, locations)
        
        Args:
            text: Text to analyze
            
        Returns:
            Dictionary with entity types and lists
        """
        if not self.available:
            return {"people": [], "organizations": [], "locations": []}
        
        try:
            prompt = f"""
Extract named entities from this text. Return as JSON with keys: people, organizations, locations.

Text: {text[:2000]}

Return ONLY valid JSON, no other text:
{{
  "people": ["person1", "person2"],
  "organizations": ["org1", "org2"],
  "locations": ["loc1", "loc2"]
}}
"""
            
            response = self.model.generate_content(prompt)
            result_text = response.text.strip()
            
            # Try to parse JSON
            # Remove markdown code blocks if present
            if "```json" in result_text:
                result_text = result_text.split("```json")[1].split("```")[0]
            elif "```" in result_text:
                result_text = result_text.split("```")[1].split("```")[0]
            
            entities = json.loads(result_text.strip())
            
            return {
                "people": entities.get("people", [])[:10],
                "organizations": entities.get("organizations", [])[:10],
                "locations": entities.get("locations", [])[:10]
            }
            
        except Exception as e:
            logger.error(f"Entity extraction failed: {e}")
            return {"people": [], "organizations": [], "locations": []}
    
    def analyze_topics_batch(
        self,
        topics: List[Dict],
        articles: List[Dict]
    ) -> List[Dict]:
        """
        Analyze all topics and enhance with AI-generated names
        
        Args:
            topics: List of topic dictionaries
            articles: All articles
            
        Returns:
            Enhanced topics with AI-generated names
        """
        if not topics:
            return []
        
        logger.info(f"Analyzing {len(topics)} topics with Gemini AI")
        
        enhanced_topics = []
        
        for topic in topics:
            topic_id = topic.get('topic_id')
            keywords = topic.get('top_terms', [])
            doc_ids = topic.get('doc_ids', [])
            
            # Get sample article titles for this topic
            sample_titles = []
            for article in articles:
                if article.get('id') in doc_ids or article.get('topic_id') == topic_id:
                    sample_titles.append(article.get('title', ''))
                if len(sample_titles) >= 5:
                    break
            
            # Generate AI name
            ai_name = self.generate_topic_name(keywords, sample_titles)
            
            enhanced_topic = {
                **topic,
                'ai_generated_name': ai_name,
                'display_name': ai_name,
                'original_label': topic.get('label', f'Topic {topic_id}'),
                'enhanced_at': datetime.utcnow().isoformat()
            }
            
            enhanced_topics.append(enhanced_topic)
            
            logger.info(f"Topic {topic_id}: '{ai_name}' (from keywords: {keywords[:3]})")
        
        return enhanced_topics


# Convenience function
def enhance_topics_with_ai(
    topics: List[Dict],
    articles: List[Dict],
    api_key: Optional[str] = None
) -> List[Dict]:
    """
    Main function to enhance topics with AI
    
    Args:
        topics: Topics from statistical analysis
        articles: All analyzed articles
        api_key: Optional Gemini API key
        
    Returns:
        Enhanced topics with AI-generated names
    """
    analyzer = GeminiTopicAnalyzer(api_key=api_key)
    
    if not analyzer.available:
        logger.warning("Gemini not available - using fallback names")
        # Add fallback names
        for topic in topics:
            keywords = topic.get('top_terms', [])
            fallback_name = analyzer._fallback_topic_name(keywords)
            topic['ai_generated_name'] = fallback_name
            topic['display_name'] = fallback_name
            topic['original_label'] = topic.get('label', f"Topic {topic['topic_id']}")
        return topics
    
    return analyzer.analyze_topics_batch(topics, articles)


def generate_insights_for_job(
    summary_stats: Dict,
    articles: List[Dict],
    api_key: Optional[str] = None
) -> Dict[str, Any]:
    """
    Generate comprehensive AI insights for a completed job
    
    Args:
        summary_stats: Summary statistics
        articles: All articles
        api_key: Optional Gemini API key
        
    Returns:
        Dictionary with insights
    """
    analyzer = GeminiTopicAnalyzer(api_key=api_key)
    
    # Sort articles by sentiment for insights
    sorted_articles = sorted(
        articles,
        key=lambda x: abs(x.get('sentiment_score', 0)),
        reverse=True
    )
    
    # Generate insights
    insights_text = analyzer.generate_sentiment_insights(
        summary_stats,
        sorted_articles[:10]
    )
    
    # Extract entities from top articles
    all_entities = {"people": [], "organizations": [], "locations": []}
    
    for article in sorted_articles[:5]:
        content = article.get('content', '')[:3000]
        entities = analyzer.extract_entities(content)
        
        for key in all_entities:
            all_entities[key].extend(entities.get(key, []))
    
    # Deduplicate entities
    for key in all_entities:
        all_entities[key] = list(set(all_entities[key]))[:10]
    
    return {
        'insights_text': insights_text,
        'entities': all_entities,
        'generated_at': datetime.utcnow().isoformat(),
        'gemini_available': analyzer.available
    }


# Test function
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Test with sample data
    sample_topics = [
        {
            'topic_id': 0,
            'label': 'climate_change_global',
            'top_terms': ['climate', 'change', 'global', 'warming', 'emissions'],
            'doc_ids': ['1', '2'],
            'doc_count': 2
        },
        {
            'topic_id': 1,
            'label': 'technology_ai_innovation',
            'top_terms': ['technology', 'ai', 'innovation', 'machine', 'learning'],
            'doc_ids': ['3', '4'],
            'doc_count': 2
        }
    ]
    
    sample_articles = [
        {'id': '1', 'title': 'Climate Change Impact on Agriculture', 'topic_id': 0},
        {'id': '2', 'title': 'Global Warming Reaches New Records', 'topic_id': 0},
        {'id': '3', 'title': 'AI Revolution in Healthcare', 'topic_id': 1},
        {'id': '4', 'title': 'Machine Learning Breakthrough', 'topic_id': 1},
    ]
    
    print("\n=== Testing Gemini Topic Enhancement ===\n")
    
    enhanced = enhance_topics_with_ai(sample_topics, sample_articles)
    
    for topic in enhanced:
        print(f"Topic {topic['topic_id']}:")
        print(f"  Original: {topic['original_label']}")
        print(f"  AI Name: {topic['display_name']}")
        print(f"  Keywords: {', '.join(topic['top_terms'][:5])}")
        print()