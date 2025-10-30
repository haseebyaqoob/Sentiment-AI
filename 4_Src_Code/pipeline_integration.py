# pipeline_integration.py
"""
Integration module for enhanced data pipeline with existing API
Updates tasks.py to use the new pipeline
"""

import logging
from typing import List, Dict
from datetime import datetime
from enhanced_data_pipeline import (
    EnhancedDataPipeline,
    Document,
    Topic
)

logger = logging.getLogger(__name__)


def integrate_with_sentiment_analysis(
    articles: List[Dict],
    pipeline_config: Dict
) -> tuple[List[Dict], List[Dict], Dict]:
    """
    Integrate enhanced pipeline with sentiment analysis results
    
    Args:
        articles: Articles with sentiment scores from sentiment_analysis.py
        pipeline_config: Configuration dict with optional keys:
            - min_words: Minimum words per document (default: 50)
            - chunk_size: Words per chunk (default: 800)
            - target_language: Target language (default: 'en')
            - extract_topics: Whether to extract topics (default: True)
    
    Returns:
        (processed_articles, topics, stats)
    """
    logger.info(f"Integrating {len(articles)} articles into enhanced pipeline")
    
    # Extract config
    min_words = pipeline_config.get('min_words', 50)
    chunk_size = pipeline_config.get('chunk_size', 800)
    target_language = pipeline_config.get('target_language', 'en')
    extract_topics = pipeline_config.get('extract_topics', True)
    
    # Initialize pipeline
    pipeline = EnhancedDataPipeline(
        min_chars=min_words * 5,  # Approximate chars from words
        min_words=min_words,
        chunk_size=chunk_size,
        target_language=target_language
    )
    
    # Process articles
    docs, topics = pipeline.process(articles, extract_topics=extract_topics)
    
    # Convert back to dicts for API
    processed_articles = []
    for doc in docs:
        article_dict = {
            'id': doc.id,
            'title': doc.title,
            'content': doc.content,
            'url': doc.url,
            'source': doc.source,
            'author': doc.author,
            'date': doc.date,
            'word_count': doc.word_count,
            'sentiment_score': doc.sentiment_score,
            'sentiment_label': doc.sentiment_label,
            'language': doc.language,
            'chunk_id': doc.chunk_id,
            'parent_id': doc.parent_id,
            'topic_id': None,  # Will be assigned below
            'topic_keywords': []
        }
        processed_articles.append(article_dict)
    
    # Assign topics to articles
    for topic in topics:
        for doc_id in topic.doc_ids:
            # Find article with this ID
            for article in processed_articles:
                if article['id'] == doc_id:
                    article['topic_id'] = topic.topic_id
                    article['topic_keywords'] = topic.top_terms[:5]
                    break
    
    # Convert topics to dicts
    topics_dict = [topic.to_dict() for topic in topics]
    
    # Generate stats
    stats = {
        'raw_count': pipeline.stats.get('raw_articles', 0),
        'valid_count': pipeline.stats.get('valid_documents', 0),
        'after_dedup': pipeline.stats.get('after_deduplication', 0),
        'final_count': len(processed_articles),
        'topics_found': len(topics),
        'filtered_reasons': {
            k: v for k, v in pipeline.stats.items() 
            if k.startswith('filtered_')
        }
    }
    
    logger.info(f"Pipeline integration complete: {stats}")
    
    return processed_articles, topics_dict, stats


def save_enhanced_results(
    job_id: str,
    articles: List[Dict],
    topics: List[Dict],
    db_session
):
    """
    Save enhanced pipeline results to database
    
    Args:
        job_id: Pipeline job ID
        articles: Processed articles with topics
        topics: Extracted topics
        db_session: SQLAlchemy session
    """
    from api import Article, PipelineRun
    import json
    
    logger.info(f"Saving results for job {job_id}")
    
    # Update pipeline run with topics metadata
    pipeline_run = db_session.query(PipelineRun).filter(
        PipelineRun.id == job_id
    ).first()
    
    if pipeline_run:
        # Store topics in config field
        if not pipeline_run.config:
            pipeline_run.config = {}
        
        pipeline_run.config['topics'] = topics
        pipeline_run.config['n_topics'] = len(topics)
        db_session.commit()
    
    # Save articles
    for article_data in articles:
        article = Article(
            id=article_data['id'],
            pipeline_run_id=job_id,
            url=article_data['url'],
            title=article_data['title'],
            content=article_data['content'],
            author=article_data.get('author'),
            published_date=article_data.get('date'),
            word_count=article_data['word_count'],
            topic_id=article_data.get('topic_id'),
            topic_keywords=article_data.get('topic_keywords', []),
            sentiment_score=article_data['sentiment_score'],
            sentiment_label=article_data['sentiment_label'],
            subjectivity=0.0,  # Can be added if needed
            created_at=datetime.utcnow()
        )
        db_session.add(article)
    
    db_session.commit()
    logger.info(f"Saved {len(articles)} articles to database")


def generate_insufficient_data_message(stats: Dict) -> Dict:
    """
    Generate helpful message when insufficient data for topics
    
    Returns:
        Message dict with suggestions
    """
    final_count = stats.get('final_count', 0)
    filtered_reasons = stats.get('filtered_reasons', {})
    
    message = {
        'warning': 'Insufficient data for topic modeling',
        'documents_processed': final_count,
        'minimum_required': 10,
        'suggestions': []
    }
    
    # Analyze filtering reasons
    if filtered_reasons.get('filtered_too_short_words', 0) > 0:
        message['suggestions'].append(
            f"Provide longer articles (at least 50 words). "
            f"{filtered_reasons['filtered_too_short_words']} were too short."
        )
    
    if filtered_reasons.get('filtered_too_short_chars', 0) > 0:
        message['suggestions'].append(
            f"Articles need at least 300 characters. "
            f"{filtered_reasons['filtered_too_short_chars']} were removed."
        )
    
    if stats.get('raw_count', 0) - stats.get('after_dedup', 0) > 0:
        removed = stats['raw_count'] - stats['after_dedup']
        message['suggestions'].append(
            f"{removed} duplicate articles were removed. "
            "Provide more diverse content."
        )
    
    if final_count < 5:
        message['suggestions'].append(
            "Submit at least 10-15 URLs with substantial content for reliable topic detection."
        )
    
    if not message['suggestions']:
        message['suggestions'].append(
            "Provide more URLs with longer, diverse content for topic modeling."
        )
    
    return message


# ==================== UPDATED CELERY TASK ====================

def create_enhanced_pipeline_task():
    """
    Create updated Celery task that uses enhanced pipeline
    
    Add this to your tasks.py file
    """
    task_code = '''
from celery import Celery
from datetime import datetime
import logging
from sqlalchemy.orm import Session

from api import SessionLocal, PipelineRun
from sentiment_analysis import analyze_sentiment
from data_cleaning import clean_scraped_data
from pipeline_integration import (
    integrate_with_sentiment_analysis,
    save_enhanced_results,
    generate_insufficient_data_message
)

logger = logging.getLogger(__name__)

celery_app = Celery('tasks', broker='redis://localhost:6379/0')

@celery_app.task(bind=True)
def run_sentiment_pipeline(self, job_id: str, urls: list, config: dict):
    """
    Enhanced sentiment analysis pipeline with topic modeling
    """
    db = SessionLocal()
    
    try:
        # Update status to running
        pipeline_run = db.query(PipelineRun).filter(PipelineRun.id == job_id).first()
        if not pipeline_run:
            logger.error(f"Job {job_id} not found")
            return
        
        pipeline_run.status = 'running'
        pipeline_run.started_at = datetime.utcnow()
        pipeline_run.progress = 10
        db.commit()
        
        logger.info(f"Starting pipeline for job {job_id}")
        
        # STEP 1: Crawl articles (20-40%)
        self.update_state(state='PROGRESS', meta={'progress': 20})
        pipeline_run.progress = 20
        db.commit()
        
        # Mock crawling for now - replace with actual crawler
        raw_articles = [
            {
                'id': f'article_{i}',
                'url': url,
                'title': f'Article from {url}',
                'content': 'Sample content for testing. ' * 100,
                'source': url.split('/')[2] if '/' in url else 'unknown',
                'author': 'Test Author',
                'date': datetime.utcnow().isoformat()
            }
            for i, url in enumerate(urls)
        ]
        
        logger.info(f"Crawled {len(raw_articles)} articles")
        
        # STEP 2: Sentiment analysis (40-60%)
        self.update_state(state='PROGRESS', meta={'progress': 40})
        pipeline_run.progress = 40
        db.commit()
        
        sentiment_model = config.get('sentiment_model', 'vader')
        articles_with_sentiment = analyze_sentiment(raw_articles, model=sentiment_model)
        
        logger.info(f"Sentiment analysis complete")
        
        # STEP 3: Enhanced data processing & topic modeling (60-80%)
        self.update_state(state='PROGRESS', meta={'progress': 60})
        pipeline_run.progress = 60
        db.commit()
        
        pipeline_config = {
            'min_words': config.get('min_words', 50),
            'chunk_size': config.get('chunk_size', 800),
            'target_language': config.get('language', 'en'),
            'extract_topics': True
        }
        
        processed_articles, topics, stats = integrate_with_sentiment_analysis(
            articles_with_sentiment,
            pipeline_config
        )
        
        logger.info(f"Enhanced processing complete: {len(processed_articles)} articles, {len(topics)} topics")
        
        # STEP 4: Save results (80-100%)
        self.update_state(state='PROGRESS', meta={'progress': 80})
        pipeline_run.progress = 80
        db.commit()
        
        if len(topics) == 0 and len(processed_articles) < 10:
            # Generate helpful message
            message = generate_insufficient_data_message(stats)
            logger.warning(f"Insufficient data: {message}")
            
            # Store message in config
            if not pipeline_run.config:
                pipeline_run.config = {}
            pipeline_run.config['insufficient_data_message'] = message
        
        # Save to database
        save_enhanced_results(job_id, processed_articles, topics, db)
        
        # Update to completed
        pipeline_run.status = 'completed'
        pipeline_run.progress = 100
        pipeline_run.completed_at = datetime.utcnow()
        db.commit()
        
        logger.info(f"Pipeline {job_id} completed successfully")
        
        return {
            'status': 'completed',
            'articles_count': len(processed_articles),
            'topics_count': len(topics),
            'stats': stats
        }
        
    except Exception as e:
        logger.error(f"Pipeline {job_id} failed: {e}", exc_info=True)
        
        pipeline_run.status = 'failed'
        pipeline_run.error_message = str(e)
        pipeline_run.completed_at = datetime.utcnow()
        db.commit()
        
        raise
    
    finally:
        db.close()
'''
    
    return task_code


# ==================== DASHBOARD ENHANCEMENT ====================

def get_dashboard_topics_display(topics: List[Dict]) -> str:
    """
    Generate user-friendly topics display for dashboard
    
    Returns:
        Formatted string for display
    """
    if not topics:
        return """
        ### No Topics Found
        
        **Reasons:**
        - Not enough documents (need at least 10)
        - Documents too short (need at least 50 words each)
        - Content too similar (all duplicates)
        
        **Suggestions:**
        - Submit more URLs (10-15 minimum)
        - Ensure articles have substantial content
        - Use diverse sources and topics
        """
    
    display = f"### Found {len(topics)} Topics\n\n"
    
    for topic in topics:
        display += f"**Topic {topic['topic_id'] + 1}: {topic['label']}**\n"
        display += f"- Documents: {topic['doc_count']}\n"
        display += f"- Key terms: {', '.join(topic['top_terms'][:5])}\n\n"
    
    return display


# ==================== EXPORT UTILITIES ====================

def export_enhanced_csv(articles: List[Dict], topics: List[Dict], filename: str):
    """
    Export enhanced results to CSV with all required fields
    """
    import pandas as pd
    
    # Flatten data for CSV
    csv_data = []
    
    for article in articles:
        row = {
            'id': article['id'],
            'title': article['title'],
            'content': article['content'],  # Full content
            'url': article['url'],
            'source': article['source'],
            'author': article.get('author', ''),
            'date': article.get('date', ''),
            'word_count': article['word_count'],
            'sentiment_score': round(article['sentiment_score'], 3),
            'sentiment_label': article['sentiment_label'],
            'language': article.get('language', 'en'),
            'topic_id': article.get('topic_id', ''),
            'topic_keywords': ', '.join(article.get('topic_keywords', [])),
            'chunk_id': article.get('chunk_id', ''),
            'parent_id': article.get('parent_id', '')
        }
        csv_data.append(row)
    
    df = pd.DataFrame(csv_data)
    df.to_csv(filename, index=False, encoding='utf-8')
    
    logger.info(f"Exported {len(csv_data)} articles to {filename}")
    
    return df


if __name__ == "__main__":
    # Test integration
    logging.basicConfig(level=logging.INFO)
    
    print("\n" + "="*60)
    print("Pipeline Integration Test")
    print("="*60)
    
    # Sample articles with sentiment
    test_articles = [
        {
            'id': f'test_{i}',
            'title': f'Test Article {i}',
            'content': f'This is test content about topic {i % 3}. ' * 50,
            'url': f'https://example.com/article{i}',
            'source': 'test_source',
            'sentiment_score': 0.2 * (i % 5 - 2),
            'sentiment_label': ['negative', 'neutral', 'positive'][i % 3]
        }
        for i in range(12)
    ]
    
    config = {
        'min_words': 30,
        'chunk_size': 500,
        'target_language': 'en'
    }
    
    articles, topics, stats = integrate_with_sentiment_analysis(
        test_articles,
        config
    )
    
    print(f"\n✓ Processed {len(articles)} articles")
    print(f"✓ Found {len(topics)} topics")
    print(f"✓ Stats: {stats}")
    
    if topics:
        print("\nTopics:")
        for topic in topics:
            print(f"  - Topic {topic['topic_id']}: {topic['label']} ({topic['doc_count']} docs)")
    
    # Test export
    export_enhanced_csv(articles, topics, 'test_enhanced_export.csv')
    print("\n✓ Test complete!")