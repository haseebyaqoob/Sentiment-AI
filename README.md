# SentiMind AI

> Autonomous Multi-Agent Sentiment Intelligence Platform



**SentiMind AI** analyzes web content using autonomous AI agents to extract sentiment insights, discover topics, and generate actionable business intelligence.

## ✨ Features

- 🤖 **Dual-Layer Agentic AI**: Custom agents + LangChain orchestration
- 🧠 **Gemini AI Enhancement**: Human-readable topic names & insights
- 📊 **Real-Time Dashboard**: Interactive Streamlit interface
- 🔄 **Distributed Processing**: Celery + Redis for scalability
- 💾 **PostgreSQL Storage**: Robust data persistence with JSONB

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- PostgreSQL
- Redis

### Installation

```bash
# Clone repository
git clone https://github.com/yourusername/sentimind-ai.git
cd sentimind-ai

# Install dependencies
pip install -r 9_Deployment/requirements.txt

# Setup database
python 9_Deployment/setup_database.py
```

### Configuration

Create `9_Deployment/templates/.streamlit/secrets.toml`:

```toml
API_BASE_URL = "http://localhost:8000"
GOOGLE_API_KEY = "your-gemini-api-key"
```

Update `9_Deployment/.env`:

```bash
DATABASE_URL=postgresql://sentiment_user:haseeb123@localhost:5432/sentiment_db
REDIS_URL=redis://localhost:6379
GOOGLE_API_KEY=your-gemini-api-key
```

### Run

**Terminal 1 - API:**
```bash
cd 9_Deployment
python api.py
```

**Terminal 2 - Celery Worker:**
```bash
cd 4_Src_Code
celery -A tasks worker --loglevel=info --pool=solo
```

**Terminal 3 - Dashboard:**
```bash
cd 9_Deployment
streamlit run app_enhanced.py
```

Open `http://localhost:8501` 🎉

## 📁 Project Structure

```
AGENTIC AI/
├── 4_Src_Code/              # Core agents & pipeline
│   ├── agentic_ai_pipeline.py        # Custom multi-agent system
│   ├── langchain_agentic_orchestrator.py  # LangChain intelligence layer
│   ├── gemini_integration.py         # AI topic naming
│   ├── enhanced_data_pipeline.py     # Data processing
│   ├── api.py                        # FastAPI backend
│   └── tasks.py                      # Celery tasks
└── 9_Deployment/            # Frontend & deployment
    ├── app_enhanced.py              # Streamlit dashboard
    ├── templates/.streamlit/        # Configuration
    └── docker-compose.yml           # Container orchestration
```

##  Usage

1. **Start New Analysis**: Enter URLs → Configure settings → Launch pipeline
2. **Monitor Progress**: Real-time status updates with auto-refresh
3. **View Results**: Interactive dashboards with AI-enhanced topics
4. **Export Data**: Download CSV, JSON, or text reports

## Architecture

**Layer 1 - Custom Agents:**
- CrawlerAgent → CleanerAgent → AnalyzerAgent → SentimentAgent → ReporterAgent

**Layer 2 - LangChain Intelligence:**
- Quality assessment with LLM reasoning
- Autonomous decision-making (CONTINUE/RETRY/SKIP/BRANCH)
- Dynamic workflow routing

**Layer 3 - AI Enhancement:**
- Gemini AI for topic naming
- Entity extraction (people, orgs, locations)
- Smart insight generation

## 🛠️ Tech Stack

- **Agents**: LangChain, Custom Multi-Agent Framework
- **AI**: Google Gemini, OpenAI GPT-4
- **NLP**: VADER, TextBlob, sentence-transformers, HDBSCAN
- **Backend**: FastAPI, Celery, Redis, PostgreSQL
- **Frontend**: Streamlit, Plotly
- **Deployment**: Docker, nginx

## 📊 Example Output

```
Analysis of 50 articles:
├── Topics: "Climate Change Crisis", "AI Technology Trends"
├── Sentiment: +0.08 (Slightly Positive)
├── Distribution: 45% positive, 35% neutral, 20% negative
└── Entities: 23 people, 34 organizations, 18 locations
```


## Acknowledgments

Built with LangChain, Gemini AI, and open-source technologies.

---

**⭐ Star this repo if you find it useful!**
