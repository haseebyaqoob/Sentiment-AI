# ================== CONFIGURATION ==================

import os
import sys
import uuid
import asyncio
import logging
from pathlib import Path
from datetime import datetime, timedelta
from enum import Enum
from typing import List, Optional, Dict, Any

from fastapi import FastAPI, HTTPException, Depends, WebSocket, WebSocketDisconnect, BackgroundTasks, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, HttpUrl, Field
from sqlalchemy import create_engine, Column, String, DateTime, JSON, Integer, Float, Text, ForeignKey
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session, relationship
from databases import Database
import redis
from rq import Queue
from dotenv import load_dotenv
import jwt
from jwt import ExpiredSignatureError, PyJWTError

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://sentiment_user:haseeb123@localhost:5432/sentiment_db")
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")
SECRET_KEY = os.getenv("SECRET_KEY", "your-secret-key-change-in-production")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 30

# ================== LOGGING SETUP (FIX UNICODE ERRORS) ==================

# Fix Windows console encoding for emojis
if sys.platform == 'win32':
    # Use UTF-8 for console output
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

# Configure logging without emojis for Windows compatibility
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("api.log", encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# ================== FASTAPI SETUP ==================

app = FastAPI(
    title="Agentic Sentiment Intelligence API",
    description="REST API for autonomous sentiment analysis pipeline",
    version="1.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ================== DATABASE ==================

Base = declarative_base()
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
database = Database(DATABASE_URL)

# ================== REDIS / TASK QUEUE ==================

redis_conn = redis.from_url(REDIS_URL)
task_queue = Queue("sentiment_pipeline", connection=redis_conn)

# ================== SECURITY ==================

security = HTTPBearer()

# ================== DATABASE MODELS ==================

class User(Base):
    """User model - MUST be defined before PipelineRun"""
    __tablename__ = "users"
    id = Column(String, primary_key=True, index=True)
    username = Column(String, unique=True, index=True)
    email = Column(String, unique=True, index=True)
    hashed_password = Column(String)
    is_active = Column(Integer, default=1)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationship
    pipeline_runs = relationship("PipelineRun", back_populates="user")


class PipelineRun(Base):
    """Pipeline Run model - references User"""
    __tablename__ = "pipeline_runs"
    id = Column(String, primary_key=True, index=True)
    user_id = Column(String, ForeignKey('users.id', ondelete='CASCADE'), index=True, nullable=True)
    urls = Column(JSON)
    status = Column(String, index=True)
    progress = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)
    started_at = Column(DateTime, nullable=True)
    completed_at = Column(DateTime, nullable=True)
    error_message = Column(Text, nullable=True)
    config = Column(JSON)
    
    # Relationship
    user = relationship("User", back_populates="pipeline_runs")
    articles = relationship("Article", back_populates="pipeline_run", cascade="all, delete-orphan")


class Article(Base):
    __tablename__ = "articles"
    id = Column(String, primary_key=True, index=True)
    pipeline_run_id = Column(String, ForeignKey('pipeline_runs.id', ondelete='CASCADE'), index=True)
    url = Column(String, index=True)
    title = Column(String)
    content = Column(Text)
    author = Column(String, nullable=True)
    published_date = Column(DateTime, nullable=True)
    word_count = Column(Integer)
    topic_id = Column(Integer, nullable=True)
    topic_keywords = Column(JSON, nullable=True)
    sentiment_score = Column(Float, nullable=True)
    sentiment_label = Column(String, nullable=True)
    subjectivity = Column(Float, nullable=True)
    
    # NEW: Additional fields for enhanced pipeline
    language = Column(String, nullable=True, default='en')
    chunk_id = Column(Integer, nullable=True)
    parent_id = Column(String, nullable=True)
    source = Column(String, nullable=True)
    
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    pipeline_run = relationship("PipelineRun", back_populates="articles")
    comments = relationship("Comment", back_populates="article", cascade="all, delete-orphan")


class Comment(Base):
    __tablename__ = "comments"
    id = Column(String, primary_key=True, index=True)
    article_id = Column(String, ForeignKey('articles.id', ondelete='CASCADE'), index=True)
    content = Column(Text)
    sentiment_score = Column(Float)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationship
    article = relationship("Article", back_populates="comments")


# Create tables
try:
    Base.metadata.create_all(bind=engine)
    logger.info("Database tables created/verified successfully")
except Exception as e:
    logger.error(f"Database table creation error: {e}")


# ================== PYDANTIC MODELS ==================

class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"

class PipelineRequest(BaseModel):
    urls: List[HttpUrl] = Field(..., min_items=1, max_items=50)
    config: Optional[Dict[str, Any]] = Field(default_factory=dict)

class PipelineResponse(BaseModel):
    job_id: str
    status: TaskStatus
    message: str
    created_at: datetime

class JobStatusResponse(BaseModel):
    job_id: str
    status: TaskStatus
    progress: int
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    created_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None

class ArticleResponse(BaseModel):
    id: str
    url: str
    title: str
    sentiment_score: Optional[float]
    sentiment_label: Optional[str]
    topic_keywords: Optional[List[str]]
    word_count: int

class TokenResponse(BaseModel):
    access_token: str
    token_type: str

class UserCreate(BaseModel):
    username: str
    email: str
    password: str


# ================== AUTHENTICATION ==================

def create_access_token(data: dict):
    to_encode = data.copy()
    expire = datetime.utcnow() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    return encoded_jwt

def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security)):
    try:
        token = credentials.credentials
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        user_id: str = payload.get("sub")
        if user_id is None:
            raise HTTPException(status_code=401, detail="Invalid authentication credentials")
        return user_id
    except ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token has expired")
    except PyJWTError:
        raise HTTPException(status_code=401, detail="Could not validate credentials")

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# Helper function to get or create demo user
def get_or_create_demo_user(db: Session) -> str:
    """Get or create a demo user for pipeline runs"""
    demo_user_id = "demo_user_default"
    
    existing_user = db.query(User).filter(User.id == demo_user_id).first()
    
    if not existing_user:
        demo_user = User(
            id=demo_user_id,
            username="demo_user",
            email="demo@example.com",
            hashed_password="demo_password_hash",
            is_active=1
        )
        db.add(demo_user)
        db.commit()
        logger.info("Created demo user")
    
    return demo_user_id


# ================== API ENDPOINTS ==================

@app.on_event("startup")
async def startup():
    await database.connect()
    logger.info("API started successfully")

@app.on_event("shutdown")
async def shutdown():
    await database.disconnect()
    logger.info("API shutdown")

@app.get("/")
async def root():
    return {
        "message": "Agentic Sentiment Intelligence API",
        "version": "1.0.0",
        "status": "running",
        "docs": "/api/docs"
    }

@app.get("/health")
async def health_check():
    try:
        await database.fetch_one("SELECT 1")
        db_status = "healthy"
    except Exception as e:
        db_status = f"unhealthy: {str(e)}"
    
    try:
        redis_conn.ping()
        redis_status = "healthy"
    except Exception as e:
        redis_status = f"unhealthy: {str(e)}"
    
    return {
        "status": "healthy" if db_status == "healthy" and redis_status == "healthy" else "degraded",
        "database": db_status,
        "redis": redis_status
    }

@app.post("/api/auth/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
async def register(user: UserCreate, db: Session = Depends(get_db)):
    existing_user = db.query(User).filter(
        (User.username == user.username) | (User.email == user.email)
    ).first()
    
    if existing_user:
        access_token = create_access_token(data={"sub": existing_user.id})
        return {"access_token": access_token, "token_type": "bearer"}
    
    new_user = User(
        id=str(uuid.uuid4()),
        username=user.username,
        email=user.email,
        hashed_password=user.password
    )
    db.add(new_user)
    db.commit()
    access_token = create_access_token(data={"sub": new_user.id})
    return {"access_token": access_token, "token_type": "bearer"}


@app.post("/api/pipeline/start", response_model=PipelineResponse)
async def start_pipeline(request: PipelineRequest, db: Session = Depends(get_db)):
    """Start a new sentiment analysis pipeline"""
    try:
        job_id = str(uuid.uuid4())
        
        # Get or create demo user
        user_id = get_or_create_demo_user(db)
        
        pipeline_run = PipelineRun(
            id=job_id,
            user_id=user_id,
            urls=[str(url) for url in request.urls],
            status="pending",
            progress=0,
            config=request.config or {},
            created_at=datetime.utcnow()
        )
        db.add(pipeline_run)
        db.commit()
        db.refresh(pipeline_run)
        logger.info(f"Created pipeline job: {job_id}")

        # Celery dispatch
        try:
            # Import Celery task
            from tasks import run_sentiment_pipeline
            
            # Dispatch task with proper arguments
            task = run_sentiment_pipeline.apply_async(
                args=[job_id, [str(url) for url in request.urls], request.config or {}],
                task_id=job_id,  # Use job_id as task_id for easy tracking
                queue='high_priority'
            )
            logger.info(f"Celery task dispatched: {task.id}")
        except Exception as celery_error:
            logger.warning(f"Celery not available: {celery_error}")
            # Task will remain in pending state until Celery picks it up

        return PipelineResponse(
            job_id=job_id,
            status="pending",
            message="Pipeline started successfully",
            created_at=datetime.utcnow()
        )
        
    except Exception as e:
        logger.error(f"Error in start_pipeline: {e}", exc_info=True)
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Failed to start pipeline: {str(e)}")


@app.get("/api/pipeline/{job_id}/status", response_model=JobStatusResponse)
async def get_job_status(job_id: str, db: Session = Depends(get_db)):
    """Get status of a pipeline job"""
    job = db.query(PipelineRun).filter(PipelineRun.id == job_id).first()
    
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    return JobStatusResponse(
        job_id=job.id,
        status=job.status,
        progress=job.progress,
        created_at=job.created_at,
        started_at=job.started_at,
        completed_at=job.completed_at,
        error=job.error_message
    )


# Legacy endpoint for backward compatibility
@app.get("/api/pipeline/{job_id}", response_model=JobStatusResponse)
async def get_job_status_legacy(job_id: str, db: Session = Depends(get_db)):
    """Get status of a pipeline job (legacy endpoint)"""
    return await get_job_status(job_id, db)


@app.get("/api/pipeline/{job_id}/articles", response_model=List[ArticleResponse])
async def get_job_articles(job_id: str, db: Session = Depends(get_db)):
    """Get articles from a completed pipeline job"""
    articles = db.query(Article).filter(Article.pipeline_run_id == job_id).all()
    
    return [
        ArticleResponse(
            id=article.id,
            url=article.url,
            title=article.title,
            sentiment_score=article.sentiment_score,
            sentiment_label=article.sentiment_label,
            topic_keywords=article.topic_keywords,
            word_count=article.word_count
        )
        for article in articles
    ]


@app.get("/api/pipeline/{job_id}/results")
async def get_job_results(job_id: str, db: Session = Depends(get_db)):
    """
    ENHANCED: Get complete results including topics and full content
    """
    
    # Get pipeline run
    pipeline_run = db.query(PipelineRun).filter(PipelineRun.id == job_id).first()
    
    if not pipeline_run:
        raise HTTPException(status_code=404, detail="Job not found")
    
    if pipeline_run.status != 'completed':
        raise HTTPException(status_code=400, detail=f"Job is {pipeline_run.status}, not completed")
    
    # Get articles
    articles = db.query(Article).filter(Article.pipeline_run_id == job_id).all()
    
    # Build summary
    if articles:
        import statistics
        
        sentiment_scores = [a.sentiment_score for a in articles if a.sentiment_score is not None]
        sentiment_labels = [a.sentiment_label for a in articles if a.sentiment_label]
        
        from collections import Counter
        label_counts = Counter(sentiment_labels)
        
        summary = {
            'total_articles': len(articles),
            'avg_sentiment': round(statistics.mean(sentiment_scores), 3) if sentiment_scores else 0,
            'sentiment_distribution': dict(label_counts),
            'avg_engagement': 0,  # Calculate if needed
            'top_topics': {},
            'total_comments': 0
        }
        
        # ENHANCED: Include FULL content + new fields
        articles_data = [
            {
                'id': a.id,
                'url': a.url,
                'title': a.title,
                'content': a.content,  # ← FULL CONTENT (not truncated)
                'author': a.author,
                'date': a.published_date.isoformat() if a.published_date else None,
                'sentiment_score': a.sentiment_score,
                'sentiment_label': a.sentiment_label,
                'topic_keywords': a.topic_keywords or [],
                'word_count': a.word_count,
                'topic_id': a.topic_id,
                # NEW fields
                'language': a.language or 'en',
                'chunk_id': a.chunk_id,
                'parent_id': a.parent_id,
                'source': a.source or ''
            }
            for a in articles
        ]
    else:
        summary = {
            'total_articles': 0,
            'avg_sentiment': 0,
            'sentiment_distribution': {},
            'avg_engagement': 0,
            'top_topics': {},
            'total_comments': 0
        }
        articles_data = []
    
    # ENHANCED: Get topics and stats from config
    config = pipeline_run.config or {}
    topics = config.get('topics', [])
    insufficient_data_msg = config.get('insufficient_data_message')
    stats = config.get('stats', {})
    
    return {
        'job_id': job_id,
        'status': pipeline_run.status,
        'summary': summary,
        'articles': articles_data,
        'config': {
            'topics': topics,
            'insufficient_data_message': insufficient_data_msg
        },
        'stats': stats,
        'created_at': pipeline_run.created_at.isoformat(),
        'completed_at': pipeline_run.completed_at.isoformat() if pipeline_run.completed_at else None
    }


@app.get("/api/jobs")
async def get_recent_jobs(limit: int = 10, db: Session = Depends(get_db)):
    """Get recent pipeline jobs"""
    
    jobs = db.query(PipelineRun).order_by(
        PipelineRun.created_at.desc()
    ).limit(limit).all()
    
    jobs_data = [
        {
            'job_id': job.id,
            'status': job.status,
            'progress': job.progress,
            'urls_count': len(job.urls) if job.urls else 0,
            'created_at': job.created_at.isoformat(),
            'completed_at': job.completed_at.isoformat() if job.completed_at else None
        }
        for job in jobs
    ]
    
    return {'jobs': jobs_data}


# ================== WEBSOCKET ==================

class ConnectionManager:
    def __init__(self):
        self.active_connections: Dict[str, List[WebSocket]] = {}
    
    async def connect(self, job_id: str, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.setdefault(job_id, []).append(websocket)
        logger.info(f"WebSocket connected for job {job_id}")
    
    def disconnect(self, job_id: str, websocket: WebSocket):
        if job_id in self.active_connections:
            self.active_connections[job_id].remove(websocket)
            if not self.active_connections[job_id]:
                del self.active_connections[job_id]
        logger.info(f"WebSocket disconnected for job {job_id}")
    
    async def send_update(self, job_id: str, message: dict):
        if job_id in self.active_connections:
            for connection in self.active_connections[job_id]:
                try:
                    await connection.send_json(message)
                except Exception as e:
                    logger.error(f"WebSocket send error: {e}")

manager = ConnectionManager()

@app.websocket("/ws/pipeline/{job_id}")
async def websocket_endpoint(websocket: WebSocket, job_id: str):
    await manager.connect(job_id, websocket)
    try:
        db = SessionLocal()
        job = db.query(PipelineRun).filter(PipelineRun.id == job_id).first()
        if job:
            await websocket.send_json({
                "type": "status",
                "data": {
                    "job_id": job_id,
                    "status": job.status,
                    "progress": job.progress
                }
            })
        
        while True:
            await asyncio.sleep(2)
            job = db.query(PipelineRun).filter(PipelineRun.id == job_id).first()
            if job:
                await websocket.send_json({
                    "type": "status",
                    "data": {
                        "job_id": job_id,
                        "status": job.status,
                        "progress": job.progress
                    }
                })
                if job.status in [TaskStatus.COMPLETED, TaskStatus.FAILED]:
                    break
        db.close()
    except WebSocketDisconnect:
        manager.disconnect(job_id, websocket)
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        manager.disconnect(job_id, websocket)


# ================== MAIN ==================

if __name__ == "__main__":
    try:
        engine = create_engine(DATABASE_URL)
        with engine.connect() as conn:
            print("Database connection successful")
            Base.metadata.create_all(engine)
            print("Tables created/verified")
    except Exception as e:
        print(f"Database error: {e}")

    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")