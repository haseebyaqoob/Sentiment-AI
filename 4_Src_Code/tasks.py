# tasks.py - ENHANCED with Gemini AI Integration
"""
Celery Tasks with Gemini AI for Smart Topic Naming & Insights
"""

from celery import Celery, Task
from celery.signals import task_prerun, task_postrun, task_failure
from celery.utils.log import get_task_logger
from kombu import Queue, Exchange
import os
from datetime import datetime
from typing import List, Dict, Any
import numpy as np
import json
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Configuration
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://sentiment_user:haseeb123@localhost:5432/sentiment_db")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# Initialize Celery
celery_app = Celery('sentiment_pipeline', broker=REDIS_URL, backend=REDIS_URL)

celery_app.conf.update(
    task_serializer='json',
    accept_content=['json'],
    result_serializer='json',
    timezone='UTC',
    enable_utc=True,
    task_track_started=True,
    task_time_limit=3600,
    task_soft_time_limit=3300,
    worker_prefetch_multiplier=1,
    worker_max_tasks_per_child=10,
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    result_expires=86400,
    task_routes={
        'tasks.run_sentiment_pipeline': {'queue': 'high_priority'},
        'tasks.crawl_urls': {'queue': 'crawler'},
        'tasks.analyze_sentiment': {'queue': 'analyzer'},
    },
    task_default_queue='default',
    task_default_exchange='default',
    task_default_routing_key='default',
)

celery_app.conf.task_queues = (
    Queue('default', Exchange('default'), routing_key='default'),
    Queue('high_priority', Exchange('high_priority'), routing_key='high_priority'),
    Queue('crawler', Exchange('crawler'), routing_key='crawler'),
    Queue('analyzer', Exchange('analyzer'), routing_key='analyzer'),
)

logger = get_task_logger(__name__)


# Custom Task Base Class
class ProgressTask(Task):
    def update_progress(self, job_id: str, progress: int, status: str, message: str = ""):
        import psycopg2
        
        try:
            conn = psycopg2.connect(DATABASE_URL)
            conn.autocommit = True
            cur = conn.cursor()
            
            cur.execute("""
                UPDATE pipeline_runs 
                SET progress = %s, status = %s 
                WHERE id = %s
            """, (progress, status, job_id))
            
            cur.close()
            conn.close()
            
            logger.info(f"Job {job_id}: {progress}% ({status}) - {message}")
            
        except Exception as e:
            logger.error(f"Failed to update progress: {e}")


# Signal Handlers
@task_prerun.connect
def task_prerun_handler(task_id, task, *args, **kwargs):
    logger.info(f"Task {task.name} [{task_id}] started")


@task_postrun.connect
def task_postrun_handler(task_id, task, *args, **kwargs):
    logger.info(f"Task {task.name} [{task_id}] completed")


@task_failure.connect
def task_failure_handler(task_id, exception, *args, **kwargs):
    logger.error(f"Task [{task_id}] failed: {exception}")


# ============= MAIN PIPELINE TASK (ENHANCED) =============

@celery_app.task(
    base=ProgressTask,
    bind=True,
    max_retries=3,
    default_retry_delay=60,
    name='tasks.run_sentiment_pipeline'
)
def run_sentiment_pipeline(self, job_id: str, urls: List[str], config: Dict[str, Any]):
    """
    ENHANCED: Main pipeline with Gemini AI integration
    """
    try:
        logger.info(f"🚀 Starting ENHANCED pipeline job {job_id} with {len(urls)} URLs")
        self.update_progress(job_id, 0, 'running', 'Initializing enhanced pipeline')
        
        # Stage 1: Crawling (0-20%)
        logger.info(f"📡 Job {job_id}: Stage 1 - Crawling")
        self.update_progress(job_id, 5, 'running', 'Crawling web content')
        
        crawl_result = crawl_urls(urls, config)
        self.update_progress(job_id, 20, 'running', f'Crawled {len(crawl_result)} articles')
        
        # Stage 2: Sentiment Analysis (20-40%)
        logger.info(f"💭 Job {job_id}: Stage 2 - Sentiment Analysis")
        self.update_progress(job_id, 25, 'running', 'Analyzing sentiment')
        
        sentiment_result = analyze_sentiment(crawl_result, config)
        self.update_progress(job_id, 40, 'running', f'Analyzed {len(sentiment_result)} articles')
        
        # Stage 3: Enhanced Data Processing & Topic Modeling (40-60%)
        logger.info(f"🔍 Job {job_id}: Stage 3 - Enhanced Data Processing")
        self.update_progress(job_id, 45, 'running', 'Processing and cleaning data')
        
        try:
            from enhanced_data_pipeline import EnhancedDataPipeline
            from pipeline_integration import integrate_with_sentiment_analysis
            
            logger.info(f"✨ Job {job_id}: Using ENHANCED pipeline")
            
            pipeline_config = {
                'min_words': config.get('min_words', 50),
                'chunk_size': config.get('chunk_size', 800),
                'target_language': config.get('language', 'en'),
                'extract_topics': True
            }
            
            self.update_progress(job_id, 50, 'running', 'Running enhanced data pipeline')
            
            processed_articles, topics, stats = integrate_with_sentiment_analysis(
                sentiment_result,
                pipeline_config
            )
            
            self.update_progress(job_id, 60, 'running', 
                f'Enhanced processing: {len(processed_articles)} docs, {len(topics)} topics')
            
        except ImportError as e:
            logger.warning(f"Enhanced pipeline not available: {e}")
            processed_articles = sentiment_result
            topics = []
            stats = {}
        
        # Stage 4: AI ENHANCEMENT with Gemini (60-75%)
        logger.info(f"🤖 Job {job_id}: Stage 4 - AI Enhancement with Gemini")
        self.update_progress(job_id, 65, 'running', 'Enhancing topics with AI')
        
        try:
            from gemini_integration import enhance_topics_with_ai, generate_insights_for_job
            
            if topics and GEMINI_API_KEY:
                logger.info(f"🎯 Enhancing {len(topics)} topics with Gemini AI")
                topics = enhance_topics_with_ai(topics, processed_articles, GEMINI_API_KEY)
                self.update_progress(job_id, 70, 'running', 'AI topic naming complete')
                
                # Generate AI insights
                summary_stats = {
                    'total_articles': len(processed_articles),
                    'avg_sentiment': np.mean([a.get('sentiment_score', 0) for a in processed_articles]),
                    'sentiment_distribution': {}
                }
                
                ai_insights = generate_insights_for_job(
                    summary_stats,
                    processed_articles,
                    GEMINI_API_KEY
                )
                
                stats['ai_insights'] = ai_insights
                self.update_progress(job_id, 75, 'running', 'AI insights generated')
            else:
                if not GEMINI_API_KEY:
                    logger.warning("Gemini API key not set - skipping AI enhancement")
                stats['ai_insights'] = {
                    'insights_text': 'AI insights not available - Gemini API key not configured',
                    'entities': {},
                    'gemini_available': False
                }
                self.update_progress(job_id, 75, 'running', 'Skipping AI enhancement')
                
        except ImportError as e:
            logger.warning(f"Gemini integration not available: {e}")
            stats['ai_insights'] = {
                'insights_text': 'AI insights not available - Gemini module not installed',
                'entities': {},
                'gemini_available': False
            }
        
        # Stage 5: Save Results (75-90%)
        logger.info(f"💾 Job {job_id}: Stage 5 - Saving Results")
        self.update_progress(job_id, 80, 'running', 'Saving results to database')
        
        save_enhanced_results_to_db(
            job_id=job_id,
            articles=processed_articles,
            topics=topics,
            stats=stats,
            insufficient_data_msg=None
        )
        
        self.update_progress(job_id, 90, 'running', 'Results saved')
        
        # Stage 6: Generate Report (90-100%)
        logger.info(f"📊 Job {job_id}: Stage 6 - Generating Report")
        self.update_progress(job_id, 95, 'running', 'Generating final report')
        
        report_result = generate_report(processed_articles, job_id, config)
        
        self.update_progress(job_id, 100, 'completed', 'Pipeline completed successfully')
        
        logger.info(f"✅ Pipeline job {job_id} completed successfully")
        logger.info(f"  - Articles: {len(processed_articles)}")
        logger.info(f"  - Topics: {len(topics)}")
        logger.info(f"  - AI Enhanced: {bool(GEMINI_API_KEY and topics)}")
        
        return {
            'job_id': job_id,
            'status': 'completed',
            'total_articles': len(processed_articles),
            'topics_count': len(topics),
            'ai_enhanced': bool(GEMINI_API_KEY and topics),
            'summary': report_result,
            'stats': stats
        }
        
    except Exception as e:
        logger.error(f"✗ Pipeline job {job_id} failed: {str(e)}")
        import traceback
        traceback.print_exc()
        
        self.update_progress(job_id, self.request.retries * 25, 'failed', f'Error: {str(e)}')
        
        import psycopg2
        
        try:
            conn = psycopg2.connect(DATABASE_URL)
            cur = conn.cursor()
            
            cur.execute("""
                UPDATE pipeline_runs 
                SET status = 'failed', error_message = %s, completed_at = NOW()
                WHERE id = %s
            """, (str(e), job_id))
            
            conn.commit()
            cur.close()
            conn.close()
        except Exception as db_error:
            logger.error(f"Failed to update database: {db_error}")
        
        raise


# ============= INDIVIDUAL STAGE TASKS =============

@celery_app.task(name='tasks.crawl_urls')
def crawl_urls(urls: List[str], config: Dict[str, Any]) -> List[Dict]:
    """Crawl web content from provided URLs"""
    import requests
    from bs4 import BeautifulSoup
    import time
    
    logger.info(f"Crawling {len(urls)} URLs")
    
    scraped_data = []
    rate_limit = config.get('rate_limit', 2)
    
    for idx, url in enumerate(urls):
        try:
            if idx > 0:
                time.sleep(rate_limit)
            
            headers = {
                'User-Agent': 'Agentic-Sentiment-Bot/1.0 (Educational Purpose)'
            }
            response = requests.get(url, headers=headers, timeout=30)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            title = soup.find('title')
            title = title.get_text() if title else url
            
            paragraphs = soup.find_all('p')
            content = ' '.join([p.get_text() for p in paragraphs])
            
            author = None
            author_meta = soup.find('meta', {'name': 'author'})
            if author_meta:
                author = author_meta.get('content')
            
            date = None
            date_meta = soup.find('meta', {'property': 'article:published_time'})
            if date_meta:
                date = date_meta.get('content')
            
            from urllib.parse import urlparse
            parsed_url = urlparse(url)
            source = parsed_url.netloc
            
            comments = []
            comment_sections = soup.find_all(['div', 'section'], class_=['comment', 'comments'])
            for section in comment_sections:
                comment_texts = section.find_all('p')
                comments.extend([c.get_text().strip() for c in comment_texts if c.get_text().strip()])
            
            scraped_data.append({
                'id': f'article_{idx}',
                'url': url,
                'title': title.strip(),
                'content': content.strip(),
                'author': author,
                'date': date,
                'source': source,
                'comments': comments[:50],
                'scraped_at': datetime.utcnow().isoformat()
            })
            
            logger.info(f"✓ Scraped: {url}")
            
        except Exception as e:
            logger.error(f"✗ Failed to scrape {url}: {str(e)}")
            continue
    
    logger.info(f"Crawling completed: {len(scraped_data)} articles")
    return scraped_data


@celery_app.task(name='tasks.analyze_sentiment')
def analyze_sentiment(analyzed_data: List[Dict], config: Dict[str, Any]) -> List[Dict]:
    """Perform sentiment analysis"""
    from textblob import TextBlob
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    import statistics
    
    logger.info(f"Analyzing sentiment for {len(analyzed_data)} articles")
    
    model_choice = config.get('sentiment_model', 'vader').lower()
    
    if model_choice == 'vader':
        analyzer = SentimentIntensityAnalyzer()
    
    sentiment_data = []
    
    for item in analyzed_data:
        try:
            content = item.get('content', '')
            
            if model_choice == 'vader':
                scores = analyzer.polarity_scores(content)
                sentiment_score = scores['compound']
            else:
                blob = TextBlob(content)
                sentiment_score = blob.sentiment.polarity
            
            if sentiment_score > 0.1:
                sentiment_label = 'positive'
            elif sentiment_score < -0.1:
                sentiment_label = 'negative'
            else:
                sentiment_label = 'neutral'
            
            comment_sentiments = []
            for comment in item.get('comments', []):
                if model_choice == 'vader':
                    c_scores = analyzer.polarity_scores(comment)
                    c_sentiment = c_scores['compound']
                else:
                    c_blob = TextBlob(comment)
                    c_sentiment = c_blob.sentiment.polarity
                
                comment_sentiments.append(c_sentiment)
            
            avg_comment_sentiment = statistics.mean(comment_sentiments) if comment_sentiments else 0
            
            sentiment_data.append({
                **item,
                'sentiment_score': round(sentiment_score, 3),
                'sentiment_label': sentiment_label,
                'comment_sentiment_avg': round(avg_comment_sentiment, 3),
                'comment_sentiment_scores': [round(s, 3) for s in comment_sentiments],
                'engagement_score': len(comment_sentiments),
                'word_count': len(content.split()) if content else 0
            })
            
        except Exception as e:
            logger.error(f"✗ Sentiment analysis failed for {item.get('url')}: {str(e)}")
            sentiment_data.append({
                **item,
                'sentiment_score': 0,
                'sentiment_label': 'unknown',
                'word_count': 0
            })
    
    logger.info(f"✓ Sentiment analysis complete: {len(sentiment_data)} articles")
    return sentiment_data


@celery_app.task(name='tasks.generate_report')
def generate_report(sentiment_data: List[Dict], job_id: str, config: Dict[str, Any]) -> Dict:
    """Generate summary report"""
    import pandas as pd
    from collections import Counter
    import numpy as np
    
    logger.info(f"Generating report for job {job_id}")
    
    if not sentiment_data:
        return {'total_articles': 0, 'error': 'No data to analyze'}
    
    df = pd.DataFrame(sentiment_data)
    
    def convert_to_json_serializable(obj):
        if isinstance(obj, (np.integer, np.int64)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_to_json_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_json_serializable(item) for item in obj]
        return obj
    
    summary = {
        'total_articles': int(len(df)),
        'avg_sentiment': float(round(df['sentiment_score'].mean(), 3)),
        'sentiment_distribution': {str(k): int(v) for k, v in df['sentiment_label'].value_counts().items()},
        'avg_engagement': float(round(df['engagement_score'].mean(), 2)) if 'engagement_score' in df else 0,
        'top_topics': {str(k): int(v) for k, v in df['topic_id'].value_counts().head(5).items()} if 'topic_id' in df else {},
        'total_comments': int(df['engagement_score'].sum()) if 'engagement_score' in df else 0
    }
    
    summary = convert_to_json_serializable(summary)
    
    logger.info(f"✓ Report generated for job {job_id}")
    return summary



from psycopg2.extras import Json
import psycopg2

def save_enhanced_results_to_db(
    job_id: str,
    articles: List[Dict],
    topics: List[Dict],
    stats: Dict,
    insufficient_data_msg: str = None
):
    """
    Save enhanced results to database with proper JSONB handling
    FIXED: Uses correct table/column names
    - pipeline_runs table with 'id' column
    - articles table with 'pipeline_run_id' column (NOT job_id)
    
    Args:
        job_id: Pipeline job ID
        articles: Processed articles with sentiment
        topics: AI-enhanced topics
        stats: Pipeline statistics including AI insights
        insufficient_data_msg: Optional message if data was insufficient
    """
    conn = None
    try:
        conn = psycopg2.connect(DATABASE_URL)
        cur = conn.cursor()
        
        # Use pipeline_runs table with 'id' column
        cur.execute("SELECT config FROM pipeline_runs WHERE id = %s", (job_id,))
        result = cur.fetchone()
        
        if not result:
            raise ValueError(f"Job {job_id} not found in database")
        
        # Merge config in Python (safer than SQL operations)
        existing_config = result[0] or {}
        existing_config.update({
            "topics": topics,
            "stats": stats
        })
        
        # Add insufficient data message if present
        if insufficient_data_msg:
            existing_config['insufficient_data_msg'] = insufficient_data_msg
        
        # Calculate summary from articles
        summary = calculate_summary(articles)
        
        # Update database using Json wrapper for automatic JSONB conversion
        update_query = """
            UPDATE pipeline_runs
            SET config = %s,
                summary = %s,
                updated_at = NOW()
            WHERE id = %s
        """
        
        cur.execute(update_query, (
            Json(existing_config),
            Json(summary),
            job_id
        ))
        
        # Save articles to database
        save_articles_to_db(cur, job_id, articles)
        
        conn.commit()
        logger.info(f"Enhanced results saved for job {job_id}: "
                   f"{len(articles)} articles, {len(topics)} topics, stats included")
        
        cur.close()
        
    except Exception as e:
        logger.error(f"Error saving enhanced results to DB: {e}")
        if conn:
            conn.rollback()
        raise
    finally:
        if conn:
            conn.close()


def calculate_summary(articles: List[Dict]) -> Dict:
    """Calculate summary statistics from articles"""
    if not articles:
        return {
            'total_articles': 0,
            'avg_sentiment': 0,
            'sentiment_distribution': {},
            'avg_engagement': 0
        }
    
    from collections import Counter
    import numpy as np
    
    sentiment_scores = [a.get('sentiment_score', 0) for a in articles]
    sentiment_labels = [a.get('sentiment_label', 'unknown') for a in articles]
    engagement_scores = [a.get('engagement_score', 0) for a in articles]
    
    label_counts = Counter(sentiment_labels)
    
    return {
        'total_articles': len(articles),
        'avg_sentiment': float(round(np.mean(sentiment_scores), 3)) if sentiment_scores else 0,
        'sentiment_distribution': dict(label_counts),
        'avg_engagement': float(round(np.mean(engagement_scores), 2)) if engagement_scores else 0,
        'total_comments': sum(engagement_scores)
    }


def save_articles_to_db(cursor, job_id: str, articles: List[Dict]):
    """Save articles with explicit UUID generation"""
    import uuid
    
    try:
        cursor.execute("DELETE FROM articles WHERE pipeline_run_id = %s", (job_id,))
        logger.info(f"Deleted existing articles for pipeline_run_id: {job_id}")
        
        for idx, article in enumerate(articles):
            # Generate UUID for id column
            article_id = str(uuid.uuid4())
            
            insert_query = """
                INSERT INTO articles (
                    id, pipeline_run_id, url, title, content,
                    author, published_date, source, language, sentiment_score,
                    sentiment_label, word_count, topic_id, engagement_score
                ) VALUES (
                    %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s,
                    %s, %s, %s, %s
                )
            """
            
            values = (
                article_id,  # id - EXPLICITLY GENERATED
                job_id,  # pipeline_run_id
                article.get('url'),
                article.get('title'),
                article.get('content'),
                article.get('author'),
                article.get('date') or article.get('published_date'),
                article.get('source'),
                article.get('language', 'en'),
                article.get('sentiment_score', 0),
                article.get('sentiment_label', 'unknown'),
                article.get('word_count', 0),
                article.get('topic_id'),
                article.get('engagement_score', 0)
            )
            
            cursor.execute(insert_query, values)
        
        logger.info(f"✓ Saved {len(articles)} articles")
        
    except Exception as e:
        logger.error(f"✗ Error saving articles: {e}")
        raise    
    
if __name__ == '__main__':
    celery_app.start()