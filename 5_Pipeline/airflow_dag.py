# airflow_dag.py
"""
Apache Airflow DAG for Agentic Sentiment Intelligence Pipeline
Orchestrates the entire workflow from data collection to report generation
"""
import sys
from pathlib import Path

# Fix imports
sys.path.insert(0, str(Path(__file__).parent.parent / "4_Src_Code"))

from sentiment_analysis import analyze_sentiment
from data_cleaning import clean_scraped_data
from data_ingestion import scrape_urls



from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator
from airflow.utils.dates import days_ago
import json
import pandas as pd
from pathlib import Path

# Default arguments
default_args = {
    'owner': 'sentiment-intelligence',
    'depends_on_past': False,
    'start_date': days_ago(1),
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 2,
    'retry_delay': timedelta(minutes=5),
}

# Initialize DAG
dag = DAG(
    'agentic_sentiment_pipeline',
    default_args=default_args,
    description='Multi-agent sentiment analysis pipeline',
    schedule_interval=timedelta(days=1),  # Run daily
    catchup=False,
    tags=['sentiment', 'agentic-ai', 'nlp'],
)

# Data paths
DATA_DIR = Path('/opt/airflow/data')
RAW_DIR = DATA_DIR / 'raw'
CLEANED_DIR = DATA_DIR / 'cleaned'
PROCESSED_DIR = DATA_DIR / 'processed'
RESULTS_DIR = DATA_DIR / 'results'

# Ensure directories exist
for dir_path in [RAW_DIR, CLEANED_DIR, PROCESSED_DIR, RESULTS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)


# Task 1: Web Crawling
def crawl_web_content(**context):
    """Crawler Agent: Scrape web content"""
    import requests
    from bs4 import BeautifulSoup
    import time
    
    print("🕷️ Starting web crawling...")
    
    # Target URLs (can be configured via Airflow Variables)
    urls = context['dag_run'].conf.get('urls', [
        'https://example.com/blog',
        'https://example.com/reviews'
    ])
    
    scraped_data = []
    
    for url in urls:
        try:
            # Respect robots.txt and rate limits
            time.sleep(2)
            
            # Simulated scraping (replace with actual implementation)
            data = {
                'url': url,
                'title': f'Article from {url}',
                'content': 'Sample content for sentiment analysis...',
                'author': 'Author Name',
                'date': datetime.now().isoformat(),
                'comments': [
                    'Great article!',
                    'Very informative.',
                    'I disagree with some points.'
                ]
            }
            scraped_data.append(data)
            print(f"✓ Scraped: {url}")
            
        except Exception as e:
            print(f"✗ Failed to scrape {url}: {str(e)}")
    
    # Save raw data
    output_file = RAW_DIR / f'blogs_{datetime.now().strftime("%Y%m%d")}.jsonl'
    with open(output_file, 'w') as f:
        for item in scraped_data:
            f.write(json.dumps(item) + '\n')
    
    print(f"📦 Saved {len(scraped_data)} articles to {output_file}")
    
    # Push data to XCom for next task
    context['task_instance'].xcom_push(key='raw_data_file', value=str(output_file))
    context['task_instance'].xcom_push(key='article_count', value=len(scraped_data))


# Task 2: Data Cleaning
def clean_data(**context):
    """Cleaner Agent: Clean and preprocess data"""
    import re
    from html import unescape
    
    print("🧹 Starting data cleaning...")
    
    # Get input file from previous task
    raw_file = context['task_instance'].xcom_pull(
        task_ids='crawl_web', 
        key='raw_data_file'
    )
    
    # Load raw data
    raw_data = []
    with open(raw_file, 'r') as f:
        for line in f:
            raw_data.append(json.loads(line))
    
    cleaned_data = []
    
    for item in raw_data:
        # Clean HTML entities
        content = unescape(item['content'])
        
        # Remove extra whitespace
        content = re.sub(r'\s+', ' ', content).strip()
        
        # Remove special characters (keep alphanumeric and basic punctuation)
        content = re.sub(r'[^\w\s.,!?;:\'-]', '', content)
        
        # Skip if too short
        if len(content.split()) < 10:
            continue
        
        cleaned_item = {
            **item,
            'content': content,
            'word_count': len(content.split()),
            'char_count': len(content)
        }
        
        # Clean comments
        cleaned_item['comments'] = [
            re.sub(r'[^\w\s.,!?;:\'-]', '', comment).strip()
            for comment in item.get('comments', [])
            if len(comment.strip()) > 0
        ]
        
        cleaned_data.append(cleaned_item)
    
    # Save cleaned data
    output_file = CLEANED_DIR / f'cleaned_{datetime.now().strftime("%Y%m%d")}.jsonl'
    with open(output_file, 'w') as f:
        for item in cleaned_data:
            f.write(json.dumps(item) + '\n')
    
    print(f"✨ Cleaned {len(cleaned_data)} articles (removed {len(raw_data) - len(cleaned_data)})")
    
    context['task_instance'].xcom_push(key='cleaned_data_file', value=str(output_file))


# Task 3: Topic Analysis
def analyze_topics(**context):
    """Analyzer Agent: Topic modeling with NMF/LDA"""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import NMF
    import numpy as np
    
    print("🔍 Starting topic analysis...")
    
    cleaned_file = context['task_instance'].xcom_pull(
        task_ids='clean_data',
        key='cleaned_data_file'
    )
    
    # Load cleaned data
    data = []
    with open(cleaned_file, 'r') as f:
        for line in f:
            data.append(json.loads(line))
    
    # Extract corpus
    corpus = [item['content'] for item in data]
    
    # TF-IDF Vectorization
    vectorizer = TfidfVectorizer(
        max_features=1000,
        stop_words='english',
        ngram_range=(1, 2)
    )
    tfidf_matrix = vectorizer.fit_transform(corpus)
    
    # Topic Modeling with NMF
    n_topics = 5
    nmf_model = NMF(n_components=n_topics, random_state=42)
    doc_topic_matrix = nmf_model.fit_transform(tfidf_matrix)
    
    # Get top words per topic
    feature_names = vectorizer.get_feature_names_out()
    topics = []
    
    for topic_idx, topic in enumerate(nmf_model.components_):
        top_indices = topic.argsort()[-10:][::-1]
        top_words = [feature_names[i] for i in top_indices]
        topics.append({
            'topic_id': topic_idx,
            'keywords': top_words
        })
        print(f"Topic {topic_idx}: {', '.join(top_words[:5])}")
    
    # Assign dominant topic to each document
    for i, item in enumerate(data):
        dominant_topic = np.argmax(doc_topic_matrix[i])
        item['topic_id'] = int(dominant_topic)
        item['topic_keywords'] = topics[dominant_topic]['keywords'][:5]
        item['topic_scores'] = doc_topic_matrix[i].tolist()
    
    # Save analyzed data
    output_file = PROCESSED_DIR / f'analyzed_{datetime.now().strftime("%Y%m%d")}.jsonl'
    with open(output_file, 'w') as f:
        for item in data:
            f.write(json.dumps(item) + '\n')
    
    print(f"📊 Identified {n_topics} topics across {len(data)} articles")
    
    context['task_instance'].xcom_push(key='analyzed_data_file', value=str(output_file))
    context['task_instance'].xcom_push(key='topics', value=topics)


# Task 4: Sentiment Analysis
def analyze_sentiment(**context):
    """Sentiment Agent: Detect emotion and polarity"""
    from textblob import TextBlob
    import statistics
    
    print("😊 Starting sentiment analysis...")
    
    analyzed_file = context['task_instance'].xcom_pull(
        task_ids='analyze_topics',
        key='analyzed_data_file'
    )
    
    # Load analyzed data
    data = []
    with open(analyzed_file, 'r') as f:
        for line in f:
            data.append(json.loads(line))
    
    sentiment_data = []
    
    for item in data:
        # Analyze main content sentiment
        blob = TextBlob(item['content'])
        content_sentiment = blob.sentiment.polarity  # -1 to 1
        content_subjectivity = blob.sentiment.subjectivity  # 0 to 1
        
        # Analyze comment sentiments
        comment_sentiments = []
        for comment in item.get('comments', []):
            comment_blob = TextBlob(comment)
            comment_sentiments.append(comment_blob.sentiment.polarity)
        
        avg_comment_sentiment = statistics.mean(comment_sentiments) if comment_sentiments else 0
        
        # Classify overall sentiment
        if content_sentiment > 0.1:
            sentiment_label = 'positive'
        elif content_sentiment < -0.1:
            sentiment_label = 'negative'
        else:
            sentiment_label = 'neutral'
        
        sentiment_item = {
            **item,
            'sentiment_score': content_sentiment,
            'sentiment_label': sentiment_label,
            'subjectivity': content_subjectivity,
            'comment_sentiment_avg': avg_comment_sentiment,
            'comment_sentiment_scores': comment_sentiments,
            'engagement_indicator': len(comment_sentiments)
        }
        
        sentiment_data.append(sentiment_item)
    
    # Save sentiment data
    output_file = PROCESSED_DIR / f'sentiment_{datetime.now().strftime("%Y%m%d")}.jsonl'
    with open(output_file, 'w') as f:
        for item in sentiment_data:
            f.write(json.dumps(item) + '\n')
    
    # Calculate aggregates
    avg_sentiment = statistics.mean([item['sentiment_score'] for item in sentiment_data])
    positive_count = sum(1 for item in sentiment_data if item['sentiment_label'] == 'positive')
    
    print(f"💡 Avg sentiment: {avg_sentiment:.2f} | Positive: {positive_count}/{len(sentiment_data)}")
    
    context['task_instance'].xcom_push(key='sentiment_data_file', value=str(output_file))


# Task 5: Generate Report
def generate_report(**context):
    """Reporter Agent: Create insights and visualizations"""
    import matplotlib.pyplot as plt
    from wordcloud import WordCloud
    import seaborn as sns
    
    print("📝 Generating report...")
    
    sentiment_file = context['task_instance'].xcom_pull(
        task_ids='analyze_sentiment',
        key='sentiment_data_file'
    )
    
    # Load sentiment data
    data = []
    with open(sentiment_file, 'r') as f:
        for line in f:
            data.append(json.loads(line))
    
    df = pd.DataFrame(data)
    
    # Generate Summary
    summary = {
        'total_articles': len(df),
        'avg_sentiment': df['sentiment_score'].mean(),
        'sentiment_distribution': df['sentiment_label'].value_counts().to_dict(),
        'avg_engagement': df['engagement_indicator'].mean(),
        'top_topics': df.groupby('topic_id').size().to_dict()
    }
    
    # Create visualizations
    viz_dir = RESULTS_DIR / 'visualizations'
    viz_dir.mkdir(exist_ok=True)
    
    # 1. Sentiment Distribution
    plt.figure(figsize=(10, 6))
    df['sentiment_label'].value_counts().plot(kind='bar', color=['green', 'gray', 'red'])
    plt.title('Sentiment Distribution')
    plt.xlabel('Sentiment')
    plt.ylabel('Count')
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(viz_dir / 'sentiment_distribution.png')
    plt.close()
    
    # 2. Topic vs Sentiment
    plt.figure(figsize=(12, 6))
    topic_sentiment = df.groupby('topic_id')['sentiment_score'].mean().sort_values()
    topic_sentiment.plot(kind='barh', color='skyblue')
    plt.title('Average Sentiment by Topic')
    plt.xlabel('Sentiment Score')
    plt.ylabel('Topic ID')
    plt.tight_layout()
    plt.savefig(viz_dir / 'topic_sentiment.png')
    plt.close()
    
    # 3. Word Cloud
    all_text = ' '.join(df['content'])
    wordcloud = WordCloud(width=800, height=400, background_color='white').generate(all_text)
    plt.figure(figsize=(12, 6))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.title('Most Common Terms')
    plt.tight_layout()
    plt.savefig(viz_dir / 'wordcloud.png')
    plt.close()
    
    # Save summary CSV
    summary_df = df[['title', 'sentiment_score', 'sentiment_label', 'topic_id', 'engagement_indicator']]
    summary_df.to_csv(RESULTS_DIR / 'sentiment_summary.csv', index=False)
    
    # Generate insights
    insights = f"""
    SENTIMENT INTELLIGENCE REPORT
    ============================
    
    Total Articles Analyzed: {summary['total_articles']}
    Average Sentiment: {summary['avg_sentiment']:.2f}
    
    Sentiment Breakdown:
    {json.dumps(summary['sentiment_distribution'], indent=2)}
    
    Key Insights:
    - Topic {max(summary['top_topics'], key=summary['top_topics'].get)} has the most coverage
    - Average engagement: {summary['avg_engagement']:.1f} comments per article
    - Overall sentiment is {'positive' if summary['avg_sentiment'] > 0 else 'negative'}
    
    Visualizations saved to: {viz_dir}
    """
    
    with open(RESULTS_DIR / 'insight_report.txt', 'w') as f:
        f.write(insights)
    
    print(insights)
    print(f"✅ Report generation complete!")


# Define tasks
task_crawl = PythonOperator(
    task_id='crawl_web',
    python_callable=crawl_web_content,
    dag=dag,
)

task_clean = PythonOperator(
    task_id='clean_data',
    python_callable=clean_data,
    dag=dag,
)

task_analyze = PythonOperator(
    task_id='analyze_topics',
    python_callable=analyze_topics,
    dag=dag,
)

task_sentiment = PythonOperator(
    task_id='analyze_sentiment',
    python_callable=analyze_sentiment,
    dag=dag,
)

task_report = PythonOperator(
    task_id='generate_report',
    python_callable=generate_report,
    dag=dag,
)

# Cleanup task (optional)
task_cleanup = BashOperator(
    task_id='cleanup_temp_files',
    bash_command='echo "Pipeline completed successfully!"',
    dag=dag,
)

# Define task dependencies
task_crawl >> task_clean >> task_analyze >> task_sentiment >> task_report >> task_cleanup