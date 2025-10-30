# setup_database.py
import psycopg2
from psycopg2 import sql

# Connection parameters
conn_params = {
    "host": "localhost",
    "database": "sentiment_db",
    "user": "sentiment_user",
    "password": "haseeb123",
    "port": "5432"
}

# SQL to create tables
create_tables_sql = """
-- Users table
CREATE TABLE IF NOT EXISTS users (
    id VARCHAR(50) PRIMARY KEY,
    username VARCHAR(100) UNIQUE NOT NULL,
    email VARCHAR(255) UNIQUE NOT NULL,
    hashed_password VARCHAR(255) NOT NULL,
    is_active INTEGER DEFAULT 1,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Pipeline runs table
CREATE TABLE IF NOT EXISTS pipeline_runs (
    id VARCHAR(50) PRIMARY KEY,
    user_id VARCHAR(50) REFERENCES users(id),
    urls JSON,
    status VARCHAR(20),
    progress INTEGER DEFAULT 0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    started_at TIMESTAMP,
    completed_at TIMESTAMP,
    error_message TEXT,
    config JSON
);

-- Articles table
CREATE TABLE IF NOT EXISTS articles (
    id VARCHAR(50) PRIMARY KEY,
    pipeline_run_id VARCHAR(50) REFERENCES pipeline_runs(id),
    url VARCHAR(500),
    title VARCHAR(500),
    content TEXT,
    author VARCHAR(255),
    published_date TIMESTAMP,
    word_count INTEGER,
    topic_id INTEGER,
    topic_keywords JSON,
    sentiment_score FLOAT,
    sentiment_label VARCHAR(20),
    subjectivity FLOAT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Comments table
CREATE TABLE IF NOT EXISTS comments (
    id VARCHAR(50) PRIMARY KEY,
    article_id VARCHAR(50) REFERENCES articles(id),
    content TEXT,
    sentiment_score FLOAT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Create indexes
CREATE INDEX IF NOT EXISTS idx_pipeline_runs_user ON pipeline_runs(user_id);
CREATE INDEX IF NOT EXISTS idx_pipeline_runs_status ON pipeline_runs(status);
CREATE INDEX IF NOT EXISTS idx_articles_pipeline ON articles(pipeline_run_id);
CREATE INDEX IF NOT EXISTS idx_articles_sentiment ON articles(sentiment_score);
CREATE INDEX IF NOT EXISTS idx_comments_article ON comments(article_id);
"""

try:
    print("Connecting to database...")
    conn = psycopg2.connect(**conn_params)
    cur = conn.cursor()
    
    print("Creating tables...")
    cur.execute(create_tables_sql)
    conn.commit()
    
    print("✅ Tables created successfully!")
    
    # Verify tables
    cur.execute("""
        SELECT table_name 
        FROM information_schema.tables 
        WHERE table_schema = 'public'
        ORDER BY table_name;
    """)
    
    tables = cur.fetchall()
    print(f"\n📊 Tables in database:")
    for table in tables:
        print(f"  - {table[0]}")
    
    cur.close()
    conn.close()
    
except Exception as e:
    print(f"❌ Error: {e}")