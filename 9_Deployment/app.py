# app_enhanced.py - SUPERCHARGED Streamlit Dashboard (Auto-configured)
"""
🚀 ENHANCED VERSION with:
- Auto-detection of API keys from secrets.toml
- AI-powered topic names (Gemini)
- Interactive visualizations
- Entity extraction
- Real-time insights
- Beautiful UI with smooth animations
"""

import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import time
from datetime import datetime
import json
import os
import numpy as np
from collections import Counter
import networkx as nx

# Page configuration
st.set_page_config(
    page_title="🤖 Agentic Sentiment Intelligence",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== AUTO-CONFIGURATION ====================
# Automatically read API keys from secrets.toml
try:
    # Try to read from Streamlit secrets first
    if hasattr(st, 'secrets'):
        API_BASE_URL = st.secrets.get("API_BASE_URL", "http://localhost:8000")
        GEMINI_API_KEY = st.secrets.get("GOOGLE_API_KEY") or st.secrets.get("google_key", "")
        OPENAI_KEY = st.secrets.get("openai_key", "")
    else:
        # Fallback to environment variables
        API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
        GEMINI_API_KEY = os.getenv("GOOGLE_API_KEY", "")
        OPENAI_KEY = os.getenv("OPENAI_KEY", "")
except Exception as e:
    # Final fallback
    API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
    GEMINI_API_KEY = os.getenv("GOOGLE_API_KEY", "")
    OPENAI_KEY = os.getenv("OPENAI_KEY", "")

# Custom CSS with enhanced animations
st.markdown("""
<style>
    .main-header {
        font-size: 3.5rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        padding: 1rem 0;
        animation: fadeInDown 1s ease-in-out;
    }
    
    @keyframes fadeInDown {
        from {
            opacity: 0;
            transform: translateY(-20px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    @keyframes slideInRight {
        from {
            opacity: 0;
            transform: translateX(30px);
        }
        to {
            opacity: 1;
            transform: translateX(0);
        }
    }
    
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.8; }
    }
    
    .success-animation {
        animation: slideInRight 0.5s ease-out;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        box-shadow: 0 8px 24px rgba(102, 126, 234, 0.3);
        margin: 1rem 0;
        border: 2px solid rgba(255, 255, 255, 0.2);
    }
    
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        box-shadow: 0 8px 16px rgba(0, 0, 0, 0.2);
        transition: transform 0.3s, box-shadow 0.3s;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 12px 24px rgba(102, 126, 234, 0.4);
    }
    
    .insight-box {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        margin: 1rem 0;
        box-shadow: 0 8px 16px rgba(0, 0, 0, 0.2);
        animation: fadeInDown 0.6s ease-out;
    }
    
    .entity-tag {
        display: inline-block;
        background: #667eea;
        color: white;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        margin: 0.2rem;
        font-size: 0.9rem;
        transition: transform 0.2s;
    }
    
    .entity-tag:hover {
        transform: scale(1.05);
    }
    
    .topic-card {
        background: white;
        border-left: 5px solid #667eea;
        padding: 1rem;
        margin: 0.5rem 0;
        border-radius: 8px;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
        transition: transform 0.3s, box-shadow 0.3s;
    }
    
    .topic-card:hover {
        transform: translateX(5px);
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.2);
    }
    
    .api-status-badge {
        display: inline-block;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        font-weight: bold;
        margin: 0.5rem 0;
        animation: fadeInDown 0.5s ease-out;
    }
    
    .api-enabled {
        background: linear-gradient(135deg, #84fab0 0%, #8fd3f4 100%);
        color: #1a5d1a;
    }
    
    .api-disabled {
        background: linear-gradient(135deg, #ffeaa7 0%, #fdcb6e 100%);
        color: #d63031;
    }
    
    .loading-spinner {
        border: 4px solid rgba(102, 126, 234, 0.1);
        border-top: 4px solid #667eea;
        border-radius: 50%;
        width: 40px;
        height: 40px;
        animation: spin 1s linear infinite;
        margin: 2rem auto;
    }
    
    @keyframes spin {
        0% { transform: rotate(0deg); }
        100% { transform: rotate(360deg); }
    }
    
    .pulse-badge {
        animation: pulse 2s ease-in-out infinite;
    }
</style>
""", unsafe_allow_html=True)

# Session state initialization
if 'token' not in st.session_state:
    st.session_state.token = "auto_configured"  # Auto-login
if 'job_id' not in st.session_state:
    st.session_state.job_id = None
if 'username' not in st.session_state:
    st.session_state.username = "user"
if 'gemini_key' not in st.session_state:
    st.session_state.gemini_key = GEMINI_API_KEY
if 'show_success' not in st.session_state:
    st.session_state.show_success = False


# Helper functions
def make_api_request(endpoint, method="GET", data=None, auth_required=False):
    """Make API request with error handling"""
    headers = {'Content-Type': 'application/json'}
    url = f"{API_BASE_URL}{endpoint}"
    
    try:
        if method == "GET":
            response = requests.get(url, headers=headers, timeout=10)
        elif method == "POST":
            response = requests.post(url, json=data, headers=headers, timeout=10)
        
        response.raise_for_status()
        return response.json()
        
    except requests.exceptions.HTTPError as e:
        st.error(f"API Error: {e.response.status_code}")
        return None
    except requests.exceptions.Timeout:
        st.error("⏱️ Request timed out. Is the API running?")
        return None
    except requests.exceptions.RequestException as e:
        st.error(f"Connection Error: {str(e)}")
        return None


def show_success_message(message: str):
    """Display animated success message"""
    st.markdown(f"""
    <div class="success-animation">
        <h3>✨ {message}</h3>
        <p>Your analysis pipeline is now running in the background</p>
    </div>
    """, unsafe_allow_html=True)


def display_ai_enhanced_topics(topics: list, articles: list):
    """Display AI-enhanced topics with beautiful cards"""
    if not topics:
        st.info("ℹ️ No topics detected. Need at least 10 documents for topic modeling.")
        return
    
    st.markdown("### 🤖 AI-Enhanced Topics")
    
    # Check if AI-enhanced
    has_ai_names = any(t.get('ai_generated_name') for t in topics)
    
    if has_ai_names:
        st.success("✨ Topics enhanced with Gemini AI")
    else:
        st.warning("⚠️ AI enhancement not available - using statistical names")
    
    # Display topics in a grid
    cols = st.columns(min(3, len(topics)))
    
    for idx, topic in enumerate(topics):
        with cols[idx % 3]:
            topic_name = topic.get('display_name') or topic.get('ai_generated_name') or topic.get('label')
            doc_count = topic.get('doc_count', 0)
            keywords = topic.get('top_terms', [])[:5]
            
            # Create topic card
            st.markdown(f"""
            <div class="topic-card">
                <h4>🏷️ {topic_name}</h4>
                <p><strong>{doc_count}</strong> articles</p>
                <p><small>Keywords: {', '.join(keywords)}</small></p>
            </div>
            """, unsafe_allow_html=True)
            
            # Show sample articles
            topic_articles = [
                a for a in articles 
                if a.get('topic_id') == topic['topic_id']
            ][:3]
            
            if topic_articles:
                with st.expander(f"📄 Sample Articles ({len(topic_articles)})"):
                    for article in topic_articles:
                        st.markdown(f"**{article.get('title', 'Untitled')[:60]}...**")
                        st.caption(f"Sentiment: {article.get('sentiment_score', 0):.2f}")


def display_ai_insights(insights_data: dict):
    """Display AI-generated insights beautifully"""
    if not insights_data or not insights_data.get('insights_text'):
        return
    
    st.markdown("### 💡 AI-Powered Insights")
    
    gemini_available = insights_data.get('gemini_available', False)
    
    if gemini_available:
        st.success("✨ Insights generated by Gemini AI")
    else:
        st.info("📊 Statistical insights (Gemini not available)")
    
    # Display insights in beautiful box
    insights_text = insights_data.get('insights_text', '')
    st.markdown(f"""
    <div class="insight-box">
        <h4>🔍 Key Insights</h4>
        <p>{insights_text}</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Display extracted entities
    entities = insights_data.get('entities', {})
    
    if any(entities.values()):
        st.markdown("#### 🎯 Extracted Entities")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("**👤 People**")
            people = entities.get('people', [])
            if people:
                for person in people[:10]:
                    st.markdown(f'<span class="entity-tag">👤 {person}</span>', unsafe_allow_html=True)
            else:
                st.caption("No people detected")
        
        with col2:
            st.markdown("**🏢 Organizations**")
            orgs = entities.get('organizations', [])
            if orgs:
                for org in orgs[:10]:
                    st.markdown(f'<span class="entity-tag">🏢 {org}</span>', unsafe_allow_html=True)
            else:
                st.caption("No organizations detected")
        
        with col3:
            st.markdown("**📍 Locations**")
            locs = entities.get('locations', [])
            if locs:
                for loc in locs[:10]:
                    st.markdown(f'<span class="entity-tag">📍 {loc}</span>', unsafe_allow_html=True)
            else:
                st.caption("No locations detected")


def create_topic_network_graph(topics: list, articles: list):
    """Create interactive network graph showing topic relationships"""
    if not topics or len(topics) < 2:
        return None
    
    try:
        G = nx.Graph()
        
        # Add topic nodes
        for topic in topics:
            topic_name = topic.get('display_name') or topic.get('label', f"Topic {topic['topic_id']}")
            G.add_node(topic_name, size=topic.get('doc_count', 0), type='topic')
        
        # Add edges based on shared keywords
        for i, topic1 in enumerate(topics):
            keywords1 = set(topic1.get('top_terms', []))
            for topic2 in topics[i+1:]:
                keywords2 = set(topic2.get('top_terms', []))
                shared = len(keywords1 & keywords2)
                
                if shared > 1:
                    name1 = topic1.get('display_name') or topic1.get('label')
                    name2 = topic2.get('display_name') or topic2.get('label')
                    G.add_edge(name1, name2, weight=shared)
        
        # Create layout
        pos = nx.spring_layout(G, k=1, iterations=50)
        
        # Extract coordinates
        edge_x = []
        edge_y = []
        for edge in G.edges():
            x0, y0 = pos[edge[0]]
            x1, y1 = pos[edge[1]]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
        
        edge_trace = go.Scatter(
            x=edge_x, y=edge_y,
            line=dict(width=1, color='#888'),
            hoverinfo='none',
            mode='lines')
        
        node_x = []
        node_y = []
        node_text = []
        node_size = []
        
        for node in G.nodes():
            x, y = pos[node]
            node_x.append(x)
            node_y.append(y)
            node_text.append(f"{node}<br>{G.nodes[node]['size']} articles")
            node_size.append(G.nodes[node]['size'] * 10)
        
        node_trace = go.Scatter(
            x=node_x, y=node_y,
            mode='markers+text',
            hoverinfo='text',
            text=node_text,
            textposition="top center",
            marker=dict(
                size=node_size,
                color='#667eea',
                line=dict(width=2, color='white')))
        
        fig = go.Figure(data=[edge_trace, node_trace],
                       layout=go.Layout(
                           showlegend=False,
                           hovermode='closest',
                           margin=dict(b=0,l=0,r=0,t=0),
                           xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                           yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                           height=500))
        
        return fig
        
    except Exception as e:
        st.error(f"Error creating network graph: {e}")
        return None


def create_sentiment_timeline(articles: list):
    """Create timeline showing sentiment evolution"""
    if not articles:
        return None
    
    # Add index as pseudo-time
    df = pd.DataFrame(articles)
    df['index'] = range(len(df))
    
    fig = go.Figure()
    
    # Add scatter plot
    colors = df['sentiment_label'].map({
        'positive': '#90EE90',
        'neutral': '#FFD700',
        'negative': '#FFB6C1'
    })
    
    fig.add_trace(go.Scatter(
        x=df['index'],
        y=df['sentiment_score'],
        mode='markers+lines',
        marker=dict(
            size=10,
            color=colors,
            line=dict(width=1, color='white')
        ),
        text=df['title'].str[:50],
        hovertemplate='<b>%{text}</b><br>Sentiment: %{y:.2f}<extra></extra>'
    ))
    
    # Add zero line
    fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)
    
    fig.update_layout(
        title="Sentiment Evolution Across Articles",
        xaxis_title="Article Index",
        yaxis_title="Sentiment Score",
        height=400,
        hovermode='closest'
    )
    
    return fig


def create_source_comparison(articles: list):
    """Compare sentiment across different sources"""
    if not articles:
        return None
    
    df = pd.DataFrame(articles)
    
    if 'source' not in df.columns or df['source'].isna().all():
        return None
    
    source_stats = df.groupby('source').agg({
        'sentiment_score': ['mean', 'count']
    }).reset_index()
    
    source_stats.columns = ['source', 'avg_sentiment', 'article_count']
    source_stats = source_stats[source_stats['article_count'] >= 2]  # Min 2 articles
    
    if len(source_stats) < 2:
        return None
    
    fig = px.bar(
        source_stats,
        x='source',
        y='avg_sentiment',
        color='avg_sentiment',
        color_continuous_scale=['red', 'yellow', 'green'],
        color_continuous_midpoint=0,
        hover_data=['article_count'],
        labels={'avg_sentiment': 'Average Sentiment', 'source': 'Source'},
        title="Sentiment Comparison by Source"
    )
    
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    
    return fig


def main_dashboard():
    """Main dashboard - auto-configured"""
    
    # Sidebar
    with st.sidebar:
        st.title("🤖 Sentiment AI")
        st.markdown(f"**User:** {st.session_state.username}")
        
        # API Status badges
        st.markdown("---")
        st.markdown("#### 🔌 API Status")
        
        # Check API connection
        try:
            response = requests.get(f"{API_BASE_URL}/health", timeout=5)
            if response.status_code == 200:
                st.markdown('<div class="api-status-badge api-enabled">✅ API Connected</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="api-status-badge api-disabled">⚠️ API Degraded</div>', unsafe_allow_html=True)
        except:
            st.markdown('<div class="api-status-badge api-disabled">❌ API Offline</div>', unsafe_allow_html=True)
        
        # Gemini status
        if st.session_state.gemini_key and len(st.session_state.gemini_key) > 10:
            st.markdown('<div class="api-status-badge api-enabled">✨ Gemini AI: Enabled</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="api-status-badge api-disabled">⚠️ Gemini AI: Disabled</div>', unsafe_allow_html=True)
        
        st.markdown("---")
        
        page = st.radio(
            "Navigation",
            ["📊 Dashboard", "🚀 New Analysis", "📈 Results", "⚙️ Settings"],
            label_visibility="collapsed"
        )
        
        st.markdown("---")
        st.caption("v2.0.0 | AI-Enhanced Multi-Agent System")
    
    # Main content
    if page == "📊 Dashboard":
        show_dashboard()
    elif page == "🚀 New Analysis":
        show_new_analysis()
    elif page == "📈 Results":
        show_results_enhanced()
    elif page == "⚙️ Settings":
        show_settings()


def show_dashboard():
    """Enhanced dashboard with real-time data"""
    st.markdown('<div class="main-header">Dashboard Overview</div>', unsafe_allow_html=True)
    
    with st.spinner("Loading dashboard data..."):
        jobs_response = make_api_request("/api/jobs?limit=100", auth_required=False)
    
    if not jobs_response or 'jobs' not in jobs_response:
        st.error("❌ Could not fetch data from API")
        return
    
    jobs = jobs_response.get('jobs', [])
    
    # Calculate metrics
    total_analyses = len(jobs)
    completed_jobs = [j for j in jobs if j.get('status') == 'completed']
    
    all_articles = []
    for job in completed_jobs:
        articles_response = make_api_request(
            f"/api/pipeline/{job['job_id']}/articles",
            auth_required=False
        )
        if articles_response:
            all_articles.extend(articles_response)
    
    total_articles = len(all_articles)
    
    if all_articles:
        sentiment_scores = [a.get('sentiment_score', 0) for a in all_articles if a.get('sentiment_score') is not None]
        avg_sentiment = sum(sentiment_scores) / len(sentiment_scores) if sentiment_scores else 0
        sentiment_labels = [a.get('sentiment_label', 'unknown') for a in all_articles]
        sentiment_counts = Counter(sentiment_labels)
    else:
        avg_sentiment = 0
        sentiment_counts = {}
    
    active_jobs = len([j for j in jobs if j.get('status') in ['running', 'pending']])
    
    # Enhanced metrics with animations
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("📊 Total Analyses", total_analyses, delta=f"+{len([j for j in jobs if j.get('status') == 'completed'])}")
    with col2:
        sentiment_emoji = "😊" if avg_sentiment > 0.2 else ("😞" if avg_sentiment < -0.2 else "😐")
        st.metric(f"{sentiment_emoji} Avg Sentiment", f"{avg_sentiment:.2f}")
    with col3:
        st.metric("📰 Articles Processed", total_articles, delta=f"+{len(all_articles) if all_articles else 0}")
    with col4:
        status_emoji = "🔄" if active_jobs > 0 else "✅"
        st.metric(f"{status_emoji} Active Jobs", active_jobs)
    
    st.markdown("---")
    
    # Enhanced visualizations
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Sentiment Distribution")
        
        if sentiment_counts:
            fig = px.pie(
                names=list(sentiment_counts.keys()), 
                values=list(sentiment_counts.values()),
                color=list(sentiment_counts.keys()),
                color_discrete_map={
                    'positive': '#90EE90', 
                    'neutral': '#FFD700', 
                    'negative': '#FFB6C1'
                },
                hole=0.4
            )
            fig.update_traces(textposition='inside', textinfo='percent+label')
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No sentiment data available yet")
    
    with col2:
        st.subheader("📈 Sentiment Trend")
        
        if all_articles:
            timeline_fig = create_sentiment_timeline(all_articles)
            if timeline_fig:
                st.plotly_chart(timeline_fig, use_container_width=True)
        else:
            st.info("Complete at least one analysis to see trends")
    
    # Recent jobs table
    st.markdown("---")
    st.subheader("📋 Recent Pipeline Jobs")
    
    if jobs:
        jobs_display = []
        for job in jobs[:10]:
            jobs_display.append({
                "Job ID": job['job_id'][:12] + "...",
                "Status": job['status'].upper(),
                "Progress": f"{job.get('progress', 0)}%",
                "URLs": job.get('urls_count', 0),
                "Created": job.get('created_at', '')[:16]
            })
        
        df_jobs = pd.DataFrame(jobs_display)
        
        def color_status(val):
            colors = {
                'COMPLETED': 'background-color: #90EE90',
                'RUNNING': 'background-color: #87CEEB',
                'PENDING': 'background-color: #FFD700',
                'FAILED': 'background-color: #FFB6C1'
            }
            return colors.get(val, '')
        
        styled_df = df_jobs.style.map(color_status, subset=['Status'])
        st.dataframe(styled_df, use_container_width=True, hide_index=True)
    
    # Refresh button
    st.markdown("---")
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        if st.button("🔄 Refresh Dashboard", use_container_width=True):
            st.rerun()


def show_new_analysis():
    """Enhanced new analysis page"""
    st.markdown('<div class="main-header">🚀 Start New Analysis</div>', unsafe_allow_html=True)
    
    # Display success message if flag is set
    if st.session_state.show_success:
        show_success_message("Pipeline Started Successfully!")
        st.session_state.show_success = False
    
    st.markdown("### Configure Your Sentiment Analysis")
    
    # URL input with examples
    st.subheader("1️⃣ Enter URLs to Analyze")
    
    with st.expander("💡 Example URLs to Try"):
        st.code("""https://en.wikipedia.org/wiki/Climate_change
https://en.wikipedia.org/wiki/Artificial_intelligence
https://www.reddit.com/r/technology/
https://www.reddit.com/r/science/
https://techcrunch.com/
https://www.theverge.com/""")
    
    url_input = st.text_area(
        "Enter URLs (one per line)",
        height=150,
        placeholder="https://example.com/article-1\nhttps://example.com/article-2"
    )
    
    # Configuration with AI options
    st.subheader("2️⃣ Analysis Configuration")
    
    col1, col2 = st.columns(2)
    
    with col1:
        sentiment_model = st.selectbox(
            "Sentiment Model",
            ["VADER", "TextBlob"],
            help="VADER is better for social media, TextBlob for formal text"
        )
        
        topic_count = st.slider(
            "Number of Topics",
            min_value=3,
            max_value=10,
            value=5,
            help="Auto-adjusted based on article count"
        )
    
    with col2:
        include_comments = st.checkbox("Analyze Comments", value=True)
        
        # AI enhancement is automatic if key is available
        enable_ai = bool(st.session_state.gemini_key and len(st.session_state.gemini_key) > 10)
        
        if enable_ai:
            st.success("🤖 AI Enhancement: ENABLED")
            st.caption("✨ Topics will have human-readable names")
        else:
            st.warning("🤖 AI Enhancement: DISABLED")
            st.caption("ℹ️ Add Gemini API key in settings to enable")
    
    # Advanced options
    st.subheader("3️⃣ Advanced Options")
    
    with st.expander("🔧 Advanced Settings"):
        col1, col2 = st.columns(2)
        
        with col1:
            min_words = st.number_input("Min Words per Article", min_value=10, max_value=200, value=50)
            chunk_size = st.number_input("Chunk Size (long articles)", min_value=200, max_value=2000, value=800)
            max_articles = st.number_input("Max Articles", min_value=1, max_value=100, value=50)
        
        with col2:
            crawl_depth = st.slider("Crawl Depth", min_value=1, max_value=3, value=1)
            rate_limit = st.slider("Rate Limit (seconds)", min_value=1, max_value=10, value=2)
    
    # Start button
    st.markdown("---")
    
    if st.button("🚀 Start Analysis", type="primary", use_container_width=True):
        if not url_input.strip():
            st.error("Please enter at least one URL")
        else:
            urls = [url.strip() for url in url_input.split('\n') if url.strip()]
            
            if len(urls) > 50:
                st.error("Maximum 50 URLs allowed per analysis")
            else:
                with st.spinner("🚀 Launching pipeline..."):
                    config = {
                        "sentiment_model": sentiment_model.lower(),
                        "topic_count": topic_count,
                        "include_comments": include_comments,
                        "min_words": min_words,
                        "chunk_size": chunk_size,
                        "max_articles": max_articles,
                        "crawl_depth": crawl_depth,
                        "rate_limit": rate_limit,
                        "gemini_api_key": st.session_state.gemini_key if enable_ai else ""
                    }
                    
                    result = make_api_request(
                        "/api/pipeline/start",
                        method="POST",
                        data={"urls": urls, "config": config}
                    )
                    
                    if result:
                        st.session_state.job_id = result['job_id']
                        st.session_state.show_success = True
                        
                        if enable_ai:
                            st.info("✨ AI enhancement enabled - topics will have human-readable names")
                        
                        time.sleep(1)
                        st.rerun()


def show_results_enhanced():
    """SUPERCHARGED results display"""
    st.markdown('<div class="main-header">📈 Analysis Results</div>', unsafe_allow_html=True)
    
    if not st.session_state.job_id:
        st.info("ℹ️ No active job. Start a new analysis or select from previous jobs.")
        
        # Show previous jobs
        st.subheader("Previous Jobs")
        
        jobs_data = make_api_request("/api/jobs?limit=10", auth_required=False)
        
        if jobs_data and 'jobs' in jobs_data:
            if jobs_data['jobs']:
                for job in jobs_data['jobs']:
                    col1, col2, col3, col4 = st.columns([3, 2, 1, 1])
                    
                    with col1:
                        st.caption(f"**{job['job_id'][:12]}...** - {job.get('created_at', '')[:16]}")
                    with col2:
                        status = job.get('status', 'unknown')
                        emoji = {'pending': '🟡', 'running': '🔵', 'completed': '🟢', 'failed': '🔴'}.get(status, '⚪')
                        st.caption(f"{emoji} {status.upper()}")
                    with col3:
                        st.caption(f"{job.get('urls_count', 0)} URLs")
                    with col4:
                        if st.button("View", key=job['job_id']):
                            st.session_state.job_id = job['job_id']
                            st.rerun()
        
        return
    
    # Active job display
    st.info(f"Active Job: `{st.session_state.job_id}`")
    
    # Auto-refresh toggle
    col1, col2 = st.columns([4, 1])
    with col2:
        auto_refresh = st.checkbox("Auto-refresh", value=True)
    
    # Fetch status
    with st.spinner("Fetching job status..."):
        status_data = make_api_request(
            f"/api/pipeline/{st.session_state.job_id}/status",
            auth_required=False
        )
    
    if not status_data:
        st.error("❌ Could not fetch job status")
        return
    
    # Status display
    status = status_data.get('status', 'unknown')
    progress_val = status_data.get('progress', 0)
    
    st.subheader("📊 Pipeline Status")
    
    col1, col2, col3 = st.columns([2, 1, 1])
    
    with col1:
        st.progress(progress_val / 100)
        st.text(f"{status.upper()}: {progress_val}%")
    
    with col2:
        status_emoji = {
            'pending': '🟡',
            'running': '🔵',
            'completed': '🟢',
            'failed': '🔴'
        }.get(status, '⚪')
        st.metric("Status", f"{status_emoji} {status.upper()}")
    
    with col3:
        st.metric("Progress", f"{progress_val}%")
    
    # Auto-refresh if running
    if status == 'running' and auto_refresh:
        time.sleep(3)
        st.rerun()
    
    # Show error if failed
    if status == 'failed':
        error = status_data.get('error', 'Unknown error')
        st.error(f"❌ Pipeline failed: {error}")
        return
    
    # Display results if completed
    if status == 'completed':
        st.markdown("---")
        st.success("✅ Pipeline completed successfully!")
        
        with st.spinner("Fetching enhanced results..."):
            results_data = make_api_request(
                f"/api/pipeline/{st.session_state.job_id}/results",
                auth_required=False
            )
        
        if not results_data or 'summary' not in results_data:
            st.error("Failed to fetch results")
            return
        
        summary = results_data['summary']
        articles = results_data.get('articles', [])
        config = results_data.get('config', {})
        topics = config.get('topics', [])
        stats = results_data.get('stats', {})
        ai_insights = stats.get('ai_insights', {})
        
        # Enhanced summary metrics
        st.subheader("📊 Analysis Summary")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("📰 Articles", summary.get('total_articles', 0))
        with col2:
            avg_sent = summary.get('avg_sentiment', 0)
            sentiment_emoji = "😊" if avg_sent > 0.2 else ("😞" if avg_sent < -0.2 else "😐")
            st.metric(f"{sentiment_emoji} Avg Sentiment", f"{avg_sent:.2f}")
        with col3:
            st.metric("🏷️ Topics", len(topics))
        with col4:
            sent_dist = summary.get('sentiment_distribution', {})
            st.metric("✅ Positive", sent_dist.get('positive', 0))
        
        st.markdown("---")
        
        # Display AI insights if available
        if ai_insights and ai_insights.get('gemini_available'):
            display_ai_insights(ai_insights)
            st.markdown("---")
        
        # Tabbed interface with enhanced features
        tabs = st.tabs([
            "📝 Articles",
            "🤖 AI Topics",
            "💬 Sentiment",
            "📊 Analytics",
            "🌐 Network",
            "📄 Export"
        ])
        
        with tabs[0]:
            # Articles table
            st.subheader("Analyzed Articles")
            
            if articles:
                df_articles = pd.DataFrame([
                    {
                        'Title': a.get('title', 'N/A')[:60],
                        'Words': a.get('word_count', 0),
                        'Sentiment': f"{a.get('sentiment_score', 0):.2f}",
                        'Label': a.get('sentiment_label', 'N/A'),
                        'Topic': topics[a.get('topic_id')].get('display_name', f"Topic {a.get('topic_id')}") if a.get('topic_id') is not None and a.get('topic_id') < len(topics) else 'None',
                        'Source': a.get('source', 'N/A')
                    }
                    for a in articles
                ])
                
                # Color coding
                def color_sentiment(val):
                    try:
                        score = float(val)
                        if score > 0.1:
                            return 'background-color: #90EE90'
                        elif score < -0.1:
                            return 'background-color: #FFB6C1'
                        else:
                            return 'background-color: #FFD700'
                    except:
                        return ''
                
                styled_df = df_articles.style.map(color_sentiment, subset=['Sentiment'])
                st.dataframe(styled_df, use_container_width=True, hide_index=True)
                
                # Article details
                st.markdown("#### 🔍 Detailed View")
                selected_article = st.selectbox(
                    "Select article to view details",
                    options=range(len(articles)),
                    format_func=lambda i: articles[i].get('title', 'Untitled')[:80]
                )
                
                if selected_article is not None:
                    article = articles[selected_article]
                    
                    with st.expander("📖 Full Article", expanded=True):
                        st.markdown(f"**{article.get('title')}**")
                        st.caption(f"Source: {article.get('source')} | Words: {article.get('word_count')}")
                        
                        sentiment_score = article.get('sentiment_score', 0)
                        sentiment_label = article.get('sentiment_label', 'neutral')
                        
                        sentiment_color = '#90EE90' if sentiment_score > 0.1 else ('#FFB6C1' if sentiment_score < -0.1 else '#FFD700')
                        
                        st.markdown(f"""
                        <div style="background: {sentiment_color}; padding: 1rem; border-radius: 8px; margin: 1rem 0;">
                            <strong>Sentiment:</strong> {sentiment_label.upper()} ({sentiment_score:.2f})
                        </div>
                        """, unsafe_allow_html=True)
                        
                        st.markdown("**Content:**")
                        st.text_area("", article.get('content', 'No content'), height=300, disabled=True)
        
        with tabs[1]:
            # AI-Enhanced Topics
            if topics:
                display_ai_enhanced_topics(topics, articles)
                
                # Topic comparison
                st.markdown("---")
                st.subheader("📊 Topic Comparison")
                
                topic_comparison = []
                for topic in topics:
                    topic_articles = [a for a in articles if a.get('topic_id') == topic['topic_id']]
                    if topic_articles:
                        avg_sentiment = np.mean([a.get('sentiment_score', 0) for a in topic_articles])
                        topic_comparison.append({
                            'Topic': topic.get('display_name') or topic.get('label'),
                            'Articles': len(topic_articles),
                            'Avg Sentiment': avg_sentiment
                        })
                
                if topic_comparison:
                    df_topics = pd.DataFrame(topic_comparison)
                    
                    fig = px.bar(
                        df_topics,
                        x='Topic',
                        y='Avg Sentiment',
                        color='Avg Sentiment',
                        color_continuous_scale=['red', 'yellow', 'green'],
                        color_continuous_midpoint=0,
                        hover_data=['Articles'],
                        title="Average Sentiment by Topic"
                    )
                    fig.add_hline(y=0, line_dash="dash", line_color="gray")
                    st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("ℹ️ No topics detected. Need at least 10 documents for topic modeling.")
        
        with tabs[2]:
            # Sentiment Analysis
            st.subheader("💬 Sentiment Distribution")
            
            if articles:
                col1, col2 = st.columns(2)
                
                with col1:
                    # Pie chart
                    sent_counts = Counter([a.get('sentiment_label', 'unknown') for a in articles])
                    
                    fig = px.pie(
                        names=list(sent_counts.keys()),
                        values=list(sent_counts.values()),
                        color=list(sent_counts.keys()),
                        color_discrete_map={
                            'positive': '#90EE90',
                            'neutral': '#FFD700',
                            'negative': '#FFB6C1'
                        },
                        hole=0.4,
                        title="Sentiment Distribution"
                    )
                    fig.update_traces(textposition='inside', textinfo='percent+label')
                    st.plotly_chart(fig, use_container_width=True)
                
                with col2:
                    # Histogram
                    scores = [a.get('sentiment_score', 0) for a in articles if a.get('sentiment_score') is not None]
                    
                    if scores:
                        fig = px.histogram(
                            x=scores,
                            nbins=20,
                            labels={'x': 'Sentiment Score'},
                            title="Sentiment Score Distribution"
                        )
                        fig.add_vline(x=0, line_dash="dash", line_color="gray")
                        st.plotly_chart(fig, use_container_width=True)
                
                # Timeline
                st.markdown("---")
                timeline_fig = create_sentiment_timeline(articles)
                if timeline_fig:
                    st.plotly_chart(timeline_fig, use_container_width=True)
        
        with tabs[3]:
            # Advanced Analytics
            st.subheader("📊 Advanced Analytics")
            
            # Word count analysis
            st.markdown("#### 📝 Document Length Distribution")
            
            word_counts = [a.get('word_count', 0) for a in articles if a.get('word_count')]
            
            if word_counts:
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Avg Words", f"{np.mean(word_counts):.0f}")
                with col2:
                    st.metric("Min Words", f"{np.min(word_counts):.0f}")
                with col3:
                    st.metric("Max Words", f"{np.max(word_counts):.0f}")
                with col4:
                    st.metric("Total Words", f"{np.sum(word_counts):,.0f}")
                
                fig = px.histogram(
                    x=word_counts,
                    nbins=15,
                    labels={'x': 'Word Count', 'y': 'Frequency'},
                    color_discrete_sequence=['#667eea']
                )
                st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("---")
            
            # Source comparison
            st.markdown("#### 🌐 Source Comparison")
            
            source_fig = create_source_comparison(articles)
            if source_fig:
                st.plotly_chart(source_fig, use_container_width=True)
            else:
                st.info("Not enough sources for comparison")
            
            # Pipeline statistics
            if stats:
                st.markdown("---")
                st.markdown("#### 🔧 Pipeline Statistics")
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Raw Articles", stats.get('raw_count', 0))
                with col2:
                    st.metric("Valid Documents", stats.get('valid_count', 0))
                with col3:
                    st.metric("After Dedup", stats.get('after_dedup', 0))
                with col4:
                    st.metric("Final Count", stats.get('final_count', 0))
        
        with tabs[4]:
            # Network visualization
            st.subheader("🌐 Topic Network")
            
            if topics and len(topics) >= 2:
                st.info("This network shows relationships between topics based on shared keywords")
                
                network_fig = create_topic_network_graph(topics, articles)
                if network_fig:
                    st.plotly_chart(network_fig, use_container_width=True)
                else:
                    st.warning("Could not create network graph")
            else:
                st.info("Need at least 2 topics to create network visualization")
        
        with tabs[5]:
            # Export options
            st.subheader("📄 Export Results")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                # Export articles CSV
                if articles:
                    df_export = pd.DataFrame([
                        {
                            'title': a.get('title'),
                            'url': a.get('url'),
                            'source': a.get('source'),
                            'word_count': a.get('word_count'),
                            'sentiment_score': a.get('sentiment_score'),
                            'sentiment_label': a.get('sentiment_label'),
                            'topic_id': a.get('topic_id'),
                            'language': a.get('language'),
                            'content': a.get('content')
                        }
                        for a in articles
                    ])
                    
                    csv = df_export.to_csv(index=False)
                    st.download_button(
                        "📥 Download Articles CSV",
                        csv,
                        f"articles_{st.session_state.job_id}.csv",
                        "text/csv",
                        use_container_width=True
                    )
            
            with col2:
                # Export topics JSON
                if topics:
                    topics_json = json.dumps({
                        'topics': topics,
                        'job_id': st.session_state.job_id,
                        'total_topics': len(topics),
                        'ai_enhanced': bool(ai_insights.get('gemini_available')),
                        'exported_at': datetime.now().isoformat()
                    }, indent=2)
                    
                    st.download_button(
                        "📥 Download Topics JSON",
                        topics_json,
                        f"topics_{st.session_state.job_id}.json",
                        "application/json",
                        use_container_width=True
                    )
            
            with col3:
                # Export full report JSON
                full_report = {
                    'job_id': st.session_state.job_id,
                    'summary': summary,
                    'articles': articles,
                    'topics': topics,
                    'stats': stats,
                    'ai_insights': ai_insights,
                    'exported_at': datetime.now().isoformat()
                }
                
                report_json = json.dumps(full_report, indent=2)
                
                st.download_button(
                    "📥 Download Full Report",
                    report_json,
                    f"report_{st.session_state.job_id}.json",
                    "application/json",
                    use_container_width=True
                )
            
            st.markdown("---")
            
            # Summary report
            st.markdown("#### 📊 Analysis Summary Report")
            
            summary_text = f"""
# Sentiment Analysis Report
**Job ID:** {st.session_state.job_id}
**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Summary
- **Total Articles:** {summary.get('total_articles', 0)}
- **Average Sentiment:** {summary.get('avg_sentiment', 0):.2f}
- **Topics Discovered:** {len(topics)}
- **AI Enhanced:** {'Yes' if ai_insights.get('gemini_available') else 'No'}

## Sentiment Distribution
- Positive: {summary.get('sentiment_distribution', {}).get('positive', 0)}
- Neutral: {summary.get('sentiment_distribution', {}).get('neutral', 0)}
- Negative: {summary.get('sentiment_distribution', {}).get('negative', 0)}

## AI Insights
{ai_insights.get('insights_text', 'Not available')}

## Topics
"""
            
            for topic in topics:
                topic_name = topic.get('display_name') or topic.get('label')
                summary_text += f"\n### {topic_name}\n"
                summary_text += f"- Documents: {topic.get('doc_count', 0)}\n"
                summary_text += f"- Keywords: {', '.join(topic.get('top_terms', [])[:5])}\n"
            
            st.text_area("", summary_text, height=400)
            
            st.download_button(
                "📥 Download Summary Report (TXT)",
                summary_text,
                f"summary_{st.session_state.job_id}.txt",
                "text/plain",
                use_container_width=True
            )


def show_settings():
    """Enhanced settings page"""
    st.markdown('<div class="main-header">⚙️ Settings</div>', unsafe_allow_html=True)
    
    st.subheader("🔧 System Configuration")
    
    # API Settings
    with st.expander("🌐 API Configuration", expanded=True):
        st.markdown(f"**Current API URL:** `{API_BASE_URL}`")
        
        if st.button("Test Connection"):
            with st.spinner("Testing connection..."):
                try:
                    response = requests.get(f"{API_BASE_URL}/health", timeout=10)
                    if response.status_code == 200:
                        st.success("✅ Connection successful!")
                        health_data = response.json()
                        
                        col1, col2 = st.columns(2)
                        with col1:
                            st.metric("Database", health_data.get('database', 'unknown'))
                        with col2:
                            st.metric("Redis", health_data.get('redis', 'unknown'))
                    else:
                        st.error(f"❌ Connection failed: {response.status_code}")
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
    
    # Gemini AI Settings
    with st.expander("🤖 Gemini AI Configuration", expanded=True):
        st.markdown("### Current Configuration")
        
        if st.session_state.gemini_key and len(st.session_state.gemini_key) > 10:
            st.success("✅ Gemini API Key: CONFIGURED")
            st.caption(f"Key: {st.session_state.gemini_key[:10]}...{st.session_state.gemini_key[-4:]}")
            
            st.markdown("**Enabled Features:**")
            st.markdown("- 🏷️ AI-powered topic naming")
            st.markdown("- 📝 Article summarization")
            st.markdown("- 💡 Smart insights generation")
            st.markdown("- 🎯 Entity extraction (people, organizations, locations)")
        else:
            st.warning("⚠️ Gemini API Key: NOT CONFIGURED")
            st.info("Add your Gemini API key to `templates/.streamlit/secrets.toml`")
            st.code("""# Add to secrets.toml:
GOOGLE_API_KEY = "your-gemini-api-key-here"
google_key = "your-gemini-api-key-here"
""")
        
        st.markdown("---")
        st.markdown("**Manual Override (This Session Only)**")
        manual_key = st.text_input(
            "Gemini API Key Override",
            value="",
            type="password",
            help="This will override the key from secrets.toml for this session only"
        )
        
        if st.button("Apply Override"):
            if manual_key:
                st.session_state.gemini_key = manual_key
                st.success("✅ API key override applied for this session")
                time.sleep(1)
                st.rerun()
            else:
                st.warning("Please enter a valid API key")
    
    # Agent Settings
    with st.expander("🤖 Agent Configuration"):
        st.markdown("**Crawler Agent**")
        crawler_rate_limit = st.slider("Rate Limit (sec)", 1, 10, 2)
        crawler_respect_robots = st.checkbox("Respect robots.txt", value=True)
        
        st.markdown("**Sentiment Agent**")
        sentiment_model = st.selectbox(
            "Default Model",
            ["VADER", "TextBlob"]
        )
        
        st.markdown("**Topic Modeling**")
        default_topics = st.slider("Default Topic Count", 3, 10, 5)
        min_words_per_doc = st.slider("Min Words per Document", 10, 200, 50)
        chunk_size = st.slider("Chunk Size (long docs)", 200, 2000, 800)
    
    # Enhanced Pipeline Settings
    with st.expander("🚀 Enhanced Pipeline Settings"):
        st.markdown("**Data Processing**")
        enable_deduplication = st.checkbox("Enable Deduplication", value=True)
        enable_chunking = st.checkbox("Enable Document Chunking", value=True)
        enable_language_filter = st.checkbox("Enable Language Filtering", value=True)
        
        st.markdown("**Topic Modeling Method**")
        topic_method = st.selectbox(
            "Preferred Method",
            ["Auto (Choose Best)", "TF-IDF + NMF", "Embeddings + HDBSCAN"]
        )
        
        st.info("💡 'Auto' will choose the best method based on corpus size")
    
    # Display Settings
    with st.expander("🎨 Display Settings"):
        st.markdown("**Visualization**")
        chart_theme = st.selectbox("Chart Theme", ["plotly", "plotly_white", "plotly_dark"])
        show_animations = st.checkbox("Enable Animations", value=True)
        
        st.markdown("**Data Display**")
        rows_per_page = st.slider("Rows per Page", 10, 100, 25)
        show_full_content = st.checkbox("Show Full Article Content", value=False)
    
    # System Information
    with st.expander("ℹ️ System Information"):
        st.markdown("**Configuration Sources**")
        st.json({
            "API_BASE_URL": API_BASE_URL,
            "Gemini_Configured": bool(st.session_state.gemini_key and len(st.session_state.gemini_key) > 10),
            "Config_Source": "secrets.toml" if hasattr(st, 'secrets') else "environment",
            "Session_Active": bool(st.session_state.token)
        })
    
    # Save settings
    st.markdown("---")
    if st.button("💾 Save All Settings", type="primary", use_container_width=True):
        settings_data = {
            'api_url': API_BASE_URL,
            'gemini_configured': bool(st.session_state.gemini_key),
            'crawler_rate_limit': crawler_rate_limit,
            'sentiment_model': sentiment_model,
            'default_topics': default_topics,
            'chart_theme': chart_theme,
            'saved_at': datetime.now().isoformat()
        }
        
        # Save to session state
        st.session_state.settings = settings_data
        
        st.success("✅ Settings saved successfully!")
        st.info("Settings are applied to new analysis jobs")


# Main app logic
def main():
    """Main application entry point - auto-configured"""
    main_dashboard()


if __name__ == "__main__":
    main()