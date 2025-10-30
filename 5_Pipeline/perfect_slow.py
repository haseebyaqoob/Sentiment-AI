# prefect_flow.py
"""
Prefect Flow for Agentic Sentiment Intelligence Pipeline
Alternative to Airflow - Modern data orchestration
"""
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "4_Src_Code"))



from prefect import flow, task
from prefect.task_runners import ConcurrentTaskRunner
from typing import List, Dict, Any
from datetime import timedelta
import asyncio
import logging


from data_ingestion import scrape_urls
from data_cleaning import clean_scraped_data
from sentiment_analysis import analyze_sentiment

logger = logging.getLogger(__name__)


@task(name="crawl_web_content", retries=3, retry_delay_seconds=60)
def crawl_task(urls: List[str], config: Dict[str, Any]) -> List[Dict]:
    """
    Prefect task for web crawling
    
    Args:
        urls: List of URLs to scrape
        config: Configuration dict
        
    Returns:
        List of scraped articles
    """
    logger.info(f"🕷️ Crawling {len(urls)} URLs...")
    
    rate_limit = config.get('rate_limit', 2.0)
    scraped_data = scrape_urls(urls, rate_limit=rate_limit)
    
    logger.info(f"✓ Crawled {len(scraped_data)} articles")
    return scraped_data


@task(name="clean_data", retries=2)
def clean_task(raw_data: List[Dict], config: Dict[str, Any]) -> List[Dict]:
    """
    Prefect task for data cleaning
    
    Args:
        raw_data: Raw scraped articles
        config: Configuration dict
        
    Returns:
        List of cleaned articles
    """
    logger.info(f"🧹 Cleaning {len(raw_data)} articles...")
    
    min_words = config.get('min_word_count', 50)
    language = config.get('language', 'en')
    
    cleaned_data = clean_scraped_data(
        raw_data,
        min_word_count=min_words,
        target_language=language
    )
    
    logger.info(f"✓ Cleaned {len(cleaned_data)} articles")
    return cleaned_data


@task(name="analyze_topics", retries=2)
def analyze_topics_task(cleaned_data: List[Dict], config: Dict[str, Any]) -> List[Dict]:
    """
    Prefect task for topic modeling
    
    Args:
        cleaned_data: Cleaned articles
        config: Configuration dict
        
    Returns:
        Articles with topic assignments
    """
    logger.info(f"🔍 Analyzing topics for {len(cleaned_data)} articles...")
    
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import NMF
    import numpy as np
    
    n_topics = config.get('topic_count', 5)
    
    corpus = [item['content'] for item in cleaned_data]
    
    vectorizer = TfidfVectorizer(
        max_features=1000,
        stop_words='english',
        ngram_range=(1, 2),
        min_df=2
    )
    
    tfidf_matrix = vectorizer.fit_transform(corpus)
    nmf_model = NMF(n_components=n_topics, random_state=42, max_iter=200)
    doc_topic_matrix = nmf_model.fit_transform(tfidf_matrix)
    
    feature_names = vectorizer.get_feature_names_out()
    
    for i, item in enumerate(cleaned_data):
        dominant_topic = int(np.argmax(doc_topic_matrix[i]))
        
        # Get top keywords for this topic
        topic_keywords = [
            feature_names[idx]
            for idx in nmf_model.components_[dominant_topic].argsort()[-5:][::-1]
        ]
        
        item['topic_id'] = dominant_topic
        item['topic_keywords'] = topic_keywords
    
    logger.info(f"✓ Identified {n_topics} topics")
    return cleaned_data


@task(name="analyze_sentiment", retries=2)
def sentiment_task(analyzed_data: List[Dict], config: Dict[str, Any]) -> List[Dict]:
    """
    Prefect task for sentiment analysis
    
    Args:
        analyzed_data: Articles with topics
        config: Configuration dict
        
    Returns:
        Articles with sentiment scores
    """
    logger.info(f"😊 Analyzing sentiment for {len(analyzed_data)} articles...")
    
    model = config.get('sentiment_model', 'vader')
    sentiment_data = analyze_sentiment(analyzed_data, model=model)
    
    logger.info(f"✓ Sentiment analysis complete")
    return sentiment_data


@task(name="generate_report")
def report_task(sentiment_data: List[Dict], config: Dict[str, Any]) -> Dict:
    """
    Prefect task for report generation
    
    Args:
        sentiment_data: Articles with sentiment
        config: Configuration dict
        
    Returns:
        Summary report
    """
    logger.info(f"📝 Generating report...")
    
    import pandas as pd
    from collections import Counter
    
    df = pd.DataFrame(sentiment_data)
    
    summary = {
        'total_articles': len(df),
        'avg_sentiment': round(df['sentiment_score'].mean(), 3),
        'sentiment_distribution': dict(df['sentiment_label'].value_counts()),
        'avg_engagement': round(df['engagement_score'].mean(), 2) if 'engagement_score' in df else 0,
        'top_topics': dict(df['topic_id'].value_counts().head(5)) if 'topic_id' in df else {}
    }
    
    logger.info(f"✓ Report generated: {summary['total_articles']} articles analyzed")
    return summary


@flow(
    name="sentiment_intelligence_pipeline",
    description="Agentic Sentiment Intelligence Pipeline with Prefect",
    task_runner=ConcurrentTaskRunner(),
    retries=2,
    retry_delay_seconds=60
)
def sentiment_pipeline(urls: List[str], config: Dict[str, Any] = None) -> Dict:
    """
    Main Prefect flow for sentiment analysis pipeline
    
    Args:
        urls: List of URLs to analyze
        config: Pipeline configuration
        
    Returns:
        Pipeline results
    """
    if config is None:
        config = {}
    
    logger.info("="*60)
    logger.info("🚀 Starting Sentiment Intelligence Pipeline (Prefect)")
    logger.info(f"URLs to analyze: {len(urls)}")
    logger.info("="*60)
    
    # Stage 1: Crawl
    raw_data = crawl_task(urls, config)
    
    if not raw_data:
        logger.error("❌ No data crawled. Aborting pipeline.")
        return {'status': 'failed', 'error': 'No data retrieved'}
    
    # Stage 2: Clean
    cleaned_data = clean_task(raw_data, config)
    
    if not cleaned_data:
        logger.error("❌ No data after cleaning. Aborting pipeline.")
        return {'status': 'failed', 'error': 'All data filtered out'}
    
    # Stage 3: Analyze Topics
    analyzed_data = analyze_topics_task(cleaned_data, config)
    
    # Stage 4: Sentiment Analysis
    sentiment_data = sentiment_task(analyzed_data, config)
    
    # Stage 5: Generate Report
    report = report_task(sentiment_data, config)
    
    logger.info("="*60)
    logger.info("✅ Pipeline Complete!")
    logger.info("="*60)
    
    return {
        'status': 'completed',
        'summary': report,
        'data': sentiment_data
    }


# Subflow for parallel processing
@flow(name="parallel_sentiment_batch")
def parallel_sentiment_batch(articles_batch: List[Dict], config: Dict[str, Any]) -> List[Dict]:
    """
    Process articles in parallel batches
    Demonstrates Prefect's concurrent execution
    """
    # Split into chunks
    chunk_size = 10
    chunks = [articles_batch[i:i+chunk_size] for i in range(0, len(articles_batch), chunk_size)]
    
    # Process chunks concurrently
    results = []
    for chunk in chunks:
        result = sentiment_task(chunk, config)
        results.extend(result)
    
    return results


# Scheduled flow example
@flow(
    name="scheduled_sentiment_pipeline",
    description="Daily sentiment analysis pipeline"
)
def scheduled_pipeline():
    """
    Scheduled pipeline that runs daily
    Configure with Prefect deployment
    """
    # Example: Analyze news from predefined sources
    urls = [
        "https://example.com/tech-news",
        "https://example.com/ai-updates"
    ]
    
    config = {
        'sentiment_model': 'vader',
        'topic_count': 5,
        'rate_limit': 2.0
    }
    
    result = sentiment_pipeline(urls, config)
    return result


if __name__ == "__main__":
    # Example usage
    test_urls = [
        "https://example.com/article1",
        "https://example.com/article2"
    ]
    
    test_config = {
        'sentiment_model': 'vader',
        'topic_count': 5,
        'min_word_count': 50,
        'rate_limit': 2.0
    }
    
    # Run the flow
    result = sentiment_pipeline(test_urls, test_config)
    
    print("\n📊 Pipeline Results:")
    print(f"Status: {result['status']}")
    if 'summary' in result:
        print(f"Articles Analyzed: {result['summary']['total_articles']}")
        print(f"Average Sentiment: {result['summary']['avg_sentiment']}")


# Deployment instructions
"""
To deploy this flow with Prefect:

1. Install Prefect:
   pip install prefect

2. Start Prefect server:
   prefect server start

3. Create deployment:
   prefect deployment build prefect_flow.py:sentiment_pipeline \
       --name "sentiment-pipeline" \
       --tag "production"

4. Apply deployment:
   prefect deployment apply sentiment_pipeline-deployment.yaml

5. Run deployment:
   prefect deployment run sentiment_intelligence_pipeline/sentiment-pipeline

6. Schedule deployment (daily at 9 AM):
   prefect deployment build prefect_flow.py:scheduled_pipeline \
       --name "daily-sentiment-analysis" \
       --cron "0 9 * * *"
""" 