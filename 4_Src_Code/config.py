# AGENTIC MODE FLAG - Set to True for autonomous agent-driven execution
USE_AGENTIC_ORCHESTRATOR = True  # Toggle for hackathon demos
from tasks import celery_app, ProgressTask

@celery_app.task(
    base=ProgressTask,
    bind=True,
    max_retries=3,
    default_retry_delay=60,
    autoretry_for=(Exception,),
    retry_backoff=True,
    name='tasks.run_sentiment_pipeline'
)
def run_sentiment_pipeline(self, job_id: str, urls: List[str], config: Dict[str, Any]):
    """
    Main task that orchestrates the complete sentiment analysis pipeline
    
    🤖 AGENTIC AI INTEGRATION:
    When USE_AGENTIC_ORCHESTRATOR=True, this uses LangChain-based autonomous agents
    that make intelligent decisions about workflow, quality, and task execution.
    
    AGENTIC FEATURES:
    - Autonomous decision-making at each stage
    - Dynamic routing based on data quality  
    - Self-correction and retry logic
    - Inter-agent communication via shared state
    - Goal-oriented reasoning (not just sequential execution)
    
    Args:
        job_id: Unique identifier for this pipeline run
        urls: List of URLs to analyze
        config: Configuration dictionary
    
    Returns:
        Dict with results summary
    """
    try:
        logger.info(f"Starting pipeline job {job_id} with {len(urls)} URLs")
        self.update_progress(job_id, 0, 'running', 'Initializing pipeline')
        
        # ============= AGENTIC MODE =============
        if USE_AGENTIC_ORCHESTRATOR:
            logger.info("🤖 AGENTIC MODE: Using LangChain autonomous orchestration")
            
            import os
            from langchain_agentic_orchestrator import run_with_agentic_orchestrator
            
            # Let autonomous agents decide the workflow
            agentic_result = asyncio.run(run_with_agentic_orchestrator(
                urls,
                config,
                openai_api_key=os.getenv('OPENAI_API_KEY')
            ))
            
            logger.info(f"🎉 Agentic execution completed: {agentic_result['autonomous_decisions']} autonomous decisions made")
            
            # Extract results from agentic execution
            # The agentic system may have decided to skip steps, retry, or branch
            sentiment_result = agentic_result.get('state').data if agentic_result.get('state') else []
            
            # Update progress based on agentic decisions
            self.update_progress(job_id, 100, 'completed', 'Agentic pipeline completed')
            
        # ============= TRADITIONAL MODE (Fallback) =============
        else:
            logger.info("📋 TRADITIONAL MODE: Using sequential pipeline")
            
            # Stage 1: Crawling (0-20%)
            logger.info(f"Job {job_id}: Starting crawling stage")
            self.update_progress(job_id, 5, 'running', 'Crawling web content')
            
            crawl_result = crawl_urls.delay(urls, config).get(timeout=600)
            self.update_progress(job_id, 20, 'running', f'Crawled {len(crawl_result)} articles')
            
            # Stage 2: Cleaning (20-40%)
            logger.info(f"Job {job_id}: Starting cleaning stage")
            self.update_progress(job_id, 25, 'running', 'Cleaning data')
            
            clean_result = clean_data.delay(crawl_result, config).get(timeout=300)
            self.update_progress(job_id, 40, 'running', f'Cleaned {len(clean_result)} articles')
            
            # Stage 3: Topic Analysis (40-60%)
            logger.info(f"Job {job_id}: Starting topic analysis")
            self.update_progress(job_id, 45, 'running', 'Analyzing topics')
            
            analyze_result = analyze_topics.delay(clean_result, config).get(timeout=600)
            self.update_progress(job_id, 60, 'running', 'Topic analysis complete')
            
            # Stage 4: Sentiment Analysis (60-80%)
            logger.info(f"Job {job_id}: Starting sentiment analysis")
            self.update_progress(job_id, 65, 'running', 'Analyzing sentiment')
            
            sentiment_result = analyze_sentiment.delay(analyze_result, config).get(timeout=600)
            self.update_progress(job_id, 80, 'running', 'Sentiment analysis complete')
        
        # Stage 5: Report Generation (80-100%) - Same for both modes
        logger.info(f"Job {job_id}: Generating report")
        self.update_progress(job_id, 85, 'running', 'Generating report')
        
        report_result = generate_report.delay(sentiment_result, job_id, config).get(timeout=300)
        
        # Save results to database
        save_results_to_db(job_id, sentiment_result)
        
        self.update_progress(job_id, 100, 'completed', 'Pipeline completed successfully')
        
        logger.info(f"Pipeline job {job_id} completed successfully")
        
        return {
            'job_id': job_id,
            'status': 'completed',
            'total_articles': len(sentiment_result),
            'summary': report_result,
            'agentic_mode': USE_AGENTIC_ORCHESTRATOR
        }
        
    except Exception as e:
        logger.error(f"Pipeline job {job_id} failed: {str(e)}")
        self.update_progress(job_id, self.request.retries * 25, 'failed', f'Error: {str(e)}')
        
        # Retry if within retry limit
        if self.request.retries < self.max_retries:
            logger.info(f"Retrying job {job_id} (attempt {self.request.retries + 1}/{self.max_retries})")
            raise self.retry(exc=e)
        
        # Mark as failed after all retries
        from sqlalchemy import create_engine
        from sqlalchemy.orm import sessionmaker
        
        engine = create_engine(DATABASE_URL)
        Session = sessionmaker(bind=engine)
        session = Session()
        
        try:
            from api import PipelineRun
            session.query(PipelineRun).filter(PipelineRun.id == job_id).update({
                'status': 'failed',
                'error_message': str(e),
                'completed_at': datetime.utcnow()
            })
            session.commit()
        finally:
            session.close()
        
        raise# tasks.py - Celery Tasks for Async Pipeline Execution
"""
Celery worker configuration for handling async sentiment analysis tasks
Provides retry logic, progress tracking, and error recovery
"""

from celery import Celery, Task
from celery.signals import task_prerun, task_postrun, task_failure
from celery.utils.log import get_task_logger
from kombu import Queue, Exchange
import os
from datetime import datetime
from typing import List, Dict, Any
import asyncio

# Configuration
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://sentiment_user:haseeb123@localhost:5432/sentiment_db")

# Initialize Celery
celery_app = Celery(
    'sentiment_pipeline',
    broker=REDIS_URL,
    backend=REDIS_URL
)

# Celery Configuration
celery_app.conf.update(
    task_serializer='json',
    accept_content=['json'],
    result_serializer='json',
    timezone='UTC',
    enable_utc=True,
    task_track_started=True,
    task_time_limit=3600,  # 1 hour max
    task_soft_time_limit=3300,  # 55 minutes soft limit
    worker_prefetch_multiplier=1,
    worker_max_tasks_per_child=10,
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    result_expires=86400,  # Results expire after 24 hours
    task_routes={
        'tasks.run_sentiment_pipeline': {'queue': 'high_priority'},
        'tasks.crawl_urls': {'queue': 'crawler'},
        'tasks.analyze_sentiment': {'queue': 'analyzer'},
    },
    task_default_queue='default',
    task_default_exchange='default',
    task_default_routing_key='default',
)

# Define queues
celery_app.conf.task_queues = (
    Queue('default', Exchange('default'), routing_key='default'),
    Queue('high_priority', Exchange('high_priority'), routing_key='high_priority'),
    Queue('crawler', Exchange('crawler'), routing_key='crawler'),
    Queue('analyzer', Exchange('analyzer'), routing_key='analyzer'),
)

# Logger
logger = get_task_logger(__name__)


# Custom Task Base Class with Progress Tracking
class ProgressTask(Task):
    """Base task class with progress tracking"""
    
    def update_progress(self, job_id: str, progress: int, status: str, message: str = ""):
        """Update task progress in Redis"""
        from sqlalchemy import create_engine
        from sqlalchemy.orm import sessionmaker
        
        engine = create_engine(DATABASE_URL)
        Session = sessionmaker(bind=engine)
        session = Session()
        
        try:
            from api import PipelineRun  # Import database model
            
            session.query(PipelineRun).filter(
                PipelineRun.id == job_id
            ).update({
                'progress': progress,
                'status': status
            })
            session.commit()
            
            logger.info(f"Job {job_id}: {progress}% - {message}")
            
        except Exception as e:
            logger.error(f"Failed to update progress: {e}")
            session.rollback()
        finally:
            session.close()


# Signal Handlers
@task_prerun.connect
def task_prerun_handler(task_id, task, *args, **kwargs):
    """Log task start"""
    logger.info(f"Task {task.name} [{task_id}] started")


@task_postrun.connect
def task_postrun_handler(task_id, task, *args, **kwargs):
    """Log task completion"""
    logger.info(f"Task {task.name} [{task_id}] completed")


@task_failure.connect
def task_failure_handler(task_id, exception, *args, **kwargs):
    """Handle task failure"""
    logger.error(f"Task [{task_id}] failed: {exception}")


# ============= MAIN PIPELINE TASK =============

@celery_app.task(
    base=ProgressTask,
    bind=True,
    max_retries=3,
    default_retry_delay=60,
    autoretry_for=(Exception,),
    retry_backoff=True,
    name='tasks.run_sentiment_pipeline'
)
def run_sentiment_pipeline(self, job_id: str, urls: List[str], config: Dict[str, Any]):
    """
    Main task that orchestrates the complete sentiment analysis pipeline
    
    Args:
        job_id: Unique identifier for this pipeline run
        urls: List of URLs to analyze
        config: Configuration dictionary
    
    Returns:
        Dict with results summary
    """
    try:
        logger.info(f"Starting pipeline job {job_id} with {len(urls)} URLs")
        self.update_progress(job_id, 0, 'running', 'Initializing pipeline')
        
        # Stage 1: Crawling (0-20%)
        logger.info(f"Job {job_id}: Starting crawling stage")
        self.update_progress(job_id, 5, 'running', 'Crawling web content')
        
        crawl_result = crawl_urls.delay(urls, config).get(timeout=600)
        self.update_progress(job_id, 20, 'running', f'Crawled {len(crawl_result)} articles')
        
        # Stage 2: Cleaning (20-40%)
        logger.info(f"Job {job_id}: Starting cleaning stage")
        self.update_progress(job_id, 25, 'running', 'Cleaning data')
        
        clean_result = clean_data.delay(crawl_result, config).get(timeout=300)
        self.update_progress(job_id, 40, 'running', f'Cleaned {len(clean_result)} articles')
        
        # Stage 3: Topic Analysis (40-60%)
        logger.info(f"Job {job_id}: Starting topic analysis")
        self.update_progress(job_id, 45, 'running', 'Analyzing topics')
        
        analyze_result = analyze_topics.delay(clean_result, config).get(timeout=600)
        self.update_progress(job_id, 60, 'running', 'Topic analysis complete')
        
        # Stage 4: Sentiment Analysis (60-80%)
        logger.info(f"Job {job_id}: Starting sentiment analysis")
        self.update_progress(job_id, 65, 'running', 'Analyzing sentiment')
        
        sentiment_result = analyze_sentiment.delay(analyze_result, config).get(timeout=600)
        self.update_progress(job_id, 80, 'running', 'Sentiment analysis complete')
        
        # Stage 5: Report Generation (80-100%)
        logger.info(f"Job {job_id}: Generating report")
        self.update_progress(job_id, 85, 'running', 'Generating report')
        
        report_result = generate_report.delay(sentiment_result, job_id, config).get(timeout=300)
        
        # Save results to database
        save_results_to_db(job_id, sentiment_result)
        
        self.update_progress(job_id, 100, 'completed', 'Pipeline completed successfully')
        
        logger.info(f"Pipeline job {job_id} completed successfully")
        
        return {
            'job_id': job_id,
            'status': 'completed',
            'total_articles': len(sentiment_result),
            'summary': report_result
        }
        
    except Exception as e:
        logger.error(f"Pipeline job {job_id} failed: {str(e)}")
        self.update_progress(job_id, self.request.retries * 25, 'failed', f'Error: {str(e)}')
        
        # Retry if within retry limit
        if self.request.retries < self.max_retries:
            logger.info(f"Retrying job {job_id} (attempt {self.request.retries + 1}/{self.max_retries})")
            raise self.retry(exc=e)
        
        # Mark as failed after all retries
        from sqlalchemy import create_engine
        from sqlalchemy.orm import sessionmaker
        
        engine = create_engine(DATABASE_URL)
        Session = sessionmaker(bind=engine)
        session = Session()
        
        try:
            from api import PipelineRun
            session.query(PipelineRun).filter(PipelineRun.id == job_id).update({
                'status': 'failed',
                'error_message': str(e),
                'completed_at': datetime.utcnow()
            })
            session.commit()
        finally:
            session.close()
        
        raise


# ============= INDIVIDUAL STAGE TASKS =============

@celery_app.task(
    bind=True,
    max_retries=3,
    name='tasks.crawl_urls'
)
def crawl_urls(self, urls: List[str], config: Dict[str, Any]) -> List[Dict]:
    """
    Crawl web content from provided URLs
    
    Args:
        urls: List of URLs to crawl
        config: Crawling configuration
    
    Returns:
        List of scraped article data
    """
    import requests
    from bs4 import BeautifulSoup
    import time
    from urllib.robotparser import RobotFileParser
    
    logger.info(f"Crawling {len(urls)} URLs")
    
    scraped_data = []
    rate_limit = config.get('rate_limit', 2)
    
    for idx, url in enumerate(urls):
        try:
            # Check robots.txt
            rp = RobotFileParser()
            rp.set_url(f"{url.rsplit('/', 1)[0]}/robots.txt")
            
            try:
                rp.read()
                if not rp.can_fetch("*", url):
                    logger.warning(f"Skipping {url} - disallowed by robots.txt")
                    continue
            except:
                logger.info(f"No robots.txt for {url}, proceeding")
            
            # Respect rate limiting
            if idx > 0:
                time.sleep(rate_limit)
            
            # Fetch content
            headers = {
                'User-Agent': 'Agentic-Sentiment-Bot/1.0 (Educational Purpose)'
            }
            response = requests.get(url, headers=headers, timeout=30)
            response.raise_for_status()
            
            # Parse HTML
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Extract title
            title = soup.find('title')
            title = title.get_text() if title else url
            
            # Extract main content (simplified)
            # In production, use better content extraction
            paragraphs = soup.find_all('p')
            content = ' '.join([p.get_text() for p in paragraphs])
            
            # Extract comments (if present)
            comments = []
            comment_sections = soup.find_all(['div', 'section'], class_=['comment', 'comments'])
            for section in comment_sections:
                comment_texts = section.find_all('p')
                comments.extend([c.get_text().strip() for c in comment_texts if c.get_text().strip()])
            
            scraped_data.append({
                'url': url,
                'title': title.strip(),
                'content': content.strip(),
                'comments': comments[:50],  # Limit comments
                'scraped_at': datetime.utcnow().isoformat()
            })
            
            logger.info(f"Successfully scraped: {url}")
            
        except Exception as e:
            logger.error(f"Failed to scrape {url}: {str(e)}")
            continue
    
    logger.info(f"Crawling completed: {len(scraped_data)} articles")
    return scraped_data


@celery_app.task(
    bind=True,
    max_retries=2,
    name='tasks.clean_data'
)
def clean_data(self, raw_data: List[Dict], config: Dict[str, Any]) -> List[Dict]:
    """
    Clean and preprocess scraped data
    
    Args:
        raw_data: Raw scraped articles
        config: Cleaning configuration
    
    Returns:
        Cleaned article data
    """
    import re
    from html import unescape
    
    logger.info(f"Cleaning {len(raw_data)} articles")
    
    cleaned_data = []
    
    for item in raw_data:
        try:
            # Clean content
            content = unescape(item['content'])
            content = re.sub(r'\s+', ' ', content).strip()
            content = re.sub(r'[^\w\s.,!?;:\'-]', '', content)
            
            # Skip if too short
            word_count = len(content.split())
            if word_count < 50:
                logger.warning(f"Skipping article (too short): {item['title']}")
                continue
            
            # Clean comments
            cleaned_comments = []
            for comment in item.get('comments', []):
                comment_clean = re.sub(r'[^\w\s.,!?;:\'-]', '', comment).strip()
                if len(comment_clean.split()) >= 3:
                    cleaned_comments.append(comment_clean)
            
            cleaned_data.append({
                'url': item['url'],
                'title': item['title'],
                'content': content,
                'word_count': word_count,
                'char_count': len(content),
                'comments': cleaned_comments,
                'comment_count': len(cleaned_comments)
            })
            
        except Exception as e:
            logger.error(f"Failed to clean article {item.get('url')}: {str(e)}")
            continue
    
    logger.info(f"Cleaning completed: {len(cleaned_data)} articles (removed {len(raw_data) - len(cleaned_data)})")
    return cleaned_data


@celery_app.task(
    bind=True,
    max_retries=2,
    name='tasks.analyze_topics'
)
def analyze_topics(self, cleaned_data: List[Dict], config: Dict[str, Any]) -> List[Dict]:
    """
    Perform topic modeling on cleaned articles
    
    Args:
        cleaned_data: Cleaned article data
        config: Analysis configuration
    
    Returns:
        Articles with topic assignments
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import NMF
    import numpy as np
    
    logger.info(f"Analyzing topics for {len(cleaned_data)} articles")
    
    # Extract corpus
    corpus = [item['content'] for item in cleaned_data]
    
    # TF-IDF Vectorization
    n_topics = config.get('topic_count', 5)
    
    vectorizer = TfidfVectorizer(
        max_features=1000,
        stop_words='english',
        ngram_range=(1, 2),
        min_df=2
    )
    
    try:
        tfidf_matrix = vectorizer.fit_transform(corpus)
        
        # NMF Topic Modeling
        nmf_model = NMF(n_components=n_topics, random_state=42, max_iter=200)
        doc_topic_matrix = nmf_model.fit_transform(tfidf_matrix)
        
        # Extract topic keywords
        feature_names = vectorizer.get_feature_names_out()
        topics_data = []
        
        for topic_idx, topic in enumerate(nmf_model.components_):
            top_indices = topic.argsort()[-10:][::-1]
            keywords = [feature_names[i] for i in top_indices]
            topics_data.append(keywords)
            logger.info(f"Topic {topic_idx}: {', '.join(keywords[:5])}")
        
        # Assign topics to documents
        for i, item in enumerate(cleaned_data):
            dominant_topic = int(np.argmax(doc_topic_matrix[i]))
            item['topic_id'] = dominant_topic
            item['topic_keywords'] = topics_data[dominant_topic][:5]
            item['topic_distribution'] = doc_topic_matrix[i].tolist()
        
        logger.info(f"Topic analysis completed: {n_topics} topics identified")
        
    except Exception as e:
        logger.error(f"Topic analysis failed: {str(e)}")
        # Continue without topic assignment
        for item in cleaned_data:
            item['topic_id'] = None
            item['topic_keywords'] = []
    
    return cleaned_data


@celery_app.task(
    bind=True,
    max_retries=2,
    name='tasks.analyze_sentiment'
)
def analyze_sentiment(self, analyzed_data: List[Dict], config: Dict[str, Any]) -> List[Dict]:
    """
    Perform sentiment analysis on articles and comments
    
    Args:
        analyzed_data: Articles with topic assignments
        config: Sentiment analysis configuration
    
    Returns:
        Articles with sentiment scores
    """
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
            # Analyze main content
            if model_choice == 'vader':
                scores = analyzer.polarity_scores(item['content'])
                sentiment_score = scores['compound']
            else:  # TextBlob
                blob = TextBlob(item['content'])
                sentiment_score = blob.sentiment.polarity
            
            # Classify sentiment
            if sentiment_score > 0.1:
                sentiment_label = 'positive'
            elif sentiment_score < -0.1:
                sentiment_label = 'negative'
            else:
                sentiment_label = 'neutral'
            
            # Analyze comments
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
                'engagement_score': len(comment_sentiments)
            })
            
        except Exception as e:
            logger.error(f"Sentiment analysis failed for {item.get('url')}: {str(e)}")
            sentiment_data.append({
                **item,
                'sentiment_score': 0,
                'sentiment_label': 'unknown'
            })
    
    avg_sentiment = statistics.mean([item['sentiment_score'] for item in sentiment_data])
    logger.info(f"Sentiment analysis completed. Avg sentiment: {avg_sentiment:.3f}")
    
    return sentiment_data


@celery_app.task(
    bind=True,
    max_retries=2,
    name='tasks.generate_report'
)
def generate_report(self, sentiment_data: List[Dict], job_id: str, config: Dict[str, Any]) -> Dict:
    """
    Generate summary report with RAG + Gemini insights
    
    Args:
        sentiment_data: Articles with sentiment analysis
        job_id: Pipeline job ID
        config: Report configuration
    
    Returns:
        Summary statistics with AI-generated insights
    """
    import pandas as pd
    from collections import Counter
    import statistics
    import os
    
    logger.info(f"Generating report for job {job_id}")
    
    df = pd.DataFrame(sentiment_data)
    
    # Calculate summary statistics
    summary = {
        'total_articles': len(df),
        'avg_sentiment': round(df['sentiment_score'].mean(), 3),
        'sentiment_distribution': dict(df['sentiment_label'].value_counts()),
        'avg_engagement': round(df['engagement_score'].mean(), 2),
        'top_topics': dict(df['topic_id'].value_counts().head(5)) if 'topic_id' in df else {},
        'total_comments': int(df['comment_count'].sum()) if 'comment_count' in df else 0
    }
    
    # Basic insights (fallback if RAG/Gemini fails)
    positive_articles = df[df['sentiment_label'] == 'positive']
    negative_articles = df[df['sentiment_label'] == 'negative']
    
    basic_insights = []
    
    if len(positive_articles) > 0:
        most_positive = positive_articles.nlargest(1, 'sentiment_score').iloc[0]
        basic_insights.append(f"Most positive: '{most_positive['title']}' (score: {most_positive['sentiment_score']:.2f})")
    
    if len(negative_articles) > 0:
        most_negative = negative_articles.nsmallest(1, 'sentiment_score').iloc[0]
        basic_insights.append(f"Most negative: '{most_negative['title']}' (score: {most_negative['sentiment_score']:.2f})")
    
    if 'topic_keywords' in df.columns:
        all_keywords = []
        for keywords in df['topic_keywords']:
            if keywords:
                all_keywords.extend(keywords)
        
        if all_keywords:
            common_keywords = Counter(all_keywords).most_common(5)
            basic_insights.append(f"Top keywords: {', '.join([k for k, _ in common_keywords])}")
    
    # Try to generate AI insights with RAG + Gemini
    try:
        from rag_integration import RAGWithGemini
        
        google_api_key = os.getenv('GOOGLE_API_KEY')
        
        if google_api_key and len(sentiment_data) > 0:
            logger.info("Generating AI-powered insights with RAG + Gemini")
            
            rag_gemini = RAGWithGemini(api_key=google_api_key)
            
            # Generate comprehensive insights
            ai_insights = rag_gemini.generate_insights(
                sentiment_data,
                focus_area="overall sentiment and engagement trends"
            )
            
            # Generate executive summary
            executive_summary = rag_gemini.generate_summary(
                sentiment_data,
                summary_type='executive'
            )
            
            summary['ai_insights'] = ai_insights
            summary['executive_summary'] = executive_summary
            summary['insights'] = basic_insights  # Keep basic insights as backup
            
            # Save RAG index for future queries
            rag_gemini.rag.save_index(job_id)
            
            logger.info("AI insights generated successfully")
        else:
            logger.warning("Google API key not found or no data, using basic insights")
            summary['insights'] = basic_insights
            summary['ai_insights'] = None
            
    except Exception as e:
        logger.error(f"Failed to generate AI insights: {str(e)}")
        summary['insights'] = basic_insights
        summary['ai_insights'] = f"Error generating AI insights: {str(e)}"
    
    logger.info(f"Report generated: {summary['total_articles']} articles, avg sentiment {summary['avg_sentiment']}")
    
    return summary


def save_results_to_db(job_id: str, sentiment_data: List[Dict]):
    """
    Save analysis results to database
    
    Args:
        job_id: Pipeline job ID
        sentiment_data: Complete analyzed data
    """
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    import uuid
    
    engine = create_engine(DATABASE_URL)
    Session = sessionmaker(bind=engine)
    session = Session()
    
    try:
        from api import Article, Comment
        
        for article_data in sentiment_data:
            # Save article
            article = Article(
                id=str(uuid.uuid4()),
                pipeline_run_id=job_id,
                url=article_data['url'],
                title=article_data['title'],
                content=article_data['content'],
                word_count=article_data.get('word_count', 0),
                topic_id=article_data.get('topic_id'),
                topic_keywords=article_data.get('topic_keywords'),
                sentiment_score=article_data.get('sentiment_score'),
                sentiment_label=article_data.get('sentiment_label')
            )
            session.add(article)
            
            # Save comments
            for comment_text, comment_sentiment in zip(
                article_data.get('comments', []),
                article_data.get('comment_sentiment_scores', [])
            ):
                comment = Comment(
                    id=str(uuid.uuid4()),
                    article_id=article.id,
                    content=comment_text,
                    sentiment_score=comment_sentiment
                )
                session.add(comment)
        
        session.commit()
        logger.info(f"Saved {len(sentiment_data)} articles to database")
        
    except Exception as e:
        logger.error(f"Failed to save results to database: {str(e)}")
        session.rollback()
    finally:
        session.close()


# ============= MONITORING TASKS =============

@celery_app.task(name='tasks.cleanup_old_jobs')
def cleanup_old_jobs():
    """
    Periodic task to clean up old completed jobs
    Scheduled to run daily
    """
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from datetime import timedelta
    
    logger.info("Running cleanup task")
    
    engine = create_engine(DATABASE_URL)
    Session = sessionmaker(bind=engine)
    session = Session()
    
    try:
        from api import PipelineRun
        
        # Delete jobs older than 30 days
        cutoff_date = datetime.utcnow() - timedelta(days=30)
        
        deleted_count = session.query(PipelineRun).filter(
            PipelineRun.completed_at < cutoff_date,
            PipelineRun.status.in_(['completed', 'failed'])
        ).delete()
        
        session.commit()
        logger.info(f"Cleaned up {deleted_count} old jobs")
        
    except Exception as e:
        logger.error(f"Cleanup failed: {str(e)}")
        session.rollback()
    finally:
        session.close()


# Celery Beat Schedule (Periodic Tasks)
celery_app.conf.beat_schedule = {
    'cleanup-old-jobs-daily': {
        'task': 'tasks.cleanup_old_jobs',
        'schedule': 86400.0,  # Run daily
    },
}


if __name__ == '__main__':
    celery_app.start()