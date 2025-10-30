#!/bin/bash
# demo_script.sh - Quick start demo for Agentic Sentiment Intelligence System
# This script sets up and runs the complete system for local testing

set -e  # Exit on error

echo "=========================================="
echo "Agentic Sentiment Intelligence Demo"
echo "=========================================="
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Check if Docker is installed
if ! command -v docker &> /dev/null; then
    echo -e "${RED}❌ Docker is not installed. Please install Docker first.${NC}"
    exit 1
fi

if ! command -v docker-compose &> /dev/null; then
    echo -e "${RED}❌ Docker Compose is not installed. Please install Docker Compose first.${NC}"
    exit 1
fi

echo -e "${GREEN}✓ Docker and Docker Compose found${NC}"
echo ""

# Check if .env file exists
if [ ! -f .env ]; then
    echo -e "${YELLOW}⚠ .env file not found. Creating from template...${NC}"
    
    cat > .env << 'EOF'
# Database Configuration
DATABASE_URL=postgresql://sentiment_user:sentiment_pass@postgres:5432/sentiment_db
POSTGRES_USER=sentiment_user
POSTGRES_PASSWORD=sentiment_pass
POSTGRES_DB=sentiment_db

# Redis Configuration
REDIS_URL=redis://redis:6379

# API Security
SECRET_KEY=demo-secret-key-please-change-in-production
JWT_ALGORITHM=HS256
ACCESS_TOKEN_EXPIRE_MINUTES=30

# LLM API Keys (Optional - add your keys here)
OPENAI_API_KEY=
GOOGLE_API_KEY=
ANTHROPIC_API_KEY=

# Application Settings
ENVIRONMENT=development
LOG_LEVEL=INFO
API_BASE_URL=http://localhost:8000
FRONTEND_URL=http://localhost:8501

# Monitoring
PROMETHEUS_PORT=9090

# Worker Settings
CELERY_WORKER_CONCURRENCY=2
EOF
    
    echo -e "${GREEN}✓ .env file created${NC}"
    echo -e "${YELLOW}📝 Note: Add your API keys to .env for full functionality${NC}"
    echo ""
fi

# Create necessary directories
echo -e "${BLUE}Creating required directories...${NC}"
mkdir -p 2_Data/raw 2_Data/cleaned 2_Data/processed
mkdir -p 7_Results/visualizations
mkdir -p 5_Pipeline
mkdir -p monitoring
echo -e "${GREEN}✓ Directories created${NC}"
echo ""

# Start services
echo -e "${BLUE}Starting Docker services...${NC}"
echo -e "${YELLOW}This may take a few minutes on first run...${NC}"
docker-compose up -d

# Wait for services to be ready
echo ""
echo -e "${BLUE}Waiting for services to start...${NC}"
sleep 10

# Check service health
echo ""
echo -e "${BLUE}Checking service health...${NC}"

check_service() {
    local service_name=$1
    local url=$2
    local max_attempts=30
    local attempt=1
    
    echo -n "Checking $service_name... "
    
    while [ $attempt -le $max_attempts ]; do
        if curl -f -s "$url" > /dev/null 2>&1; then
            echo -e "${GREEN}✓${NC}"
            return 0
        fi
        sleep 2
        attempt=$((attempt + 1))
    done
    
    echo -e "${RED}✗ (timeout)${NC}"
    return 1
}

check_service "PostgreSQL" "http://localhost:5432" || true
check_service "Redis" "http://localhost:6379" || true
check_service "API" "http://localhost:8000/health"
check_service "Dashboard" "http://localhost:8501"

echo ""
echo -e "${GREEN}=========================================="
echo "✓ System Started Successfully!"
echo "==========================================${NC}"
echo ""
echo -e "${BLUE}Access the system:${NC}"
echo ""
echo -e "  📊 ${GREEN}Dashboard:${NC}      http://localhost:8501"
echo -e "  🔧 ${GREEN}API Docs:${NC}       http://localhost:8000/api/docs"
echo -e "  🔄 ${GREEN}Airflow:${NC}        http://localhost:8080 (admin/admin)"
echo -e "  📈 ${GREEN}Prometheus:${NC}     http://localhost:9090"
echo -e "  📉 ${GREEN}Grafana:${NC}        http://localhost:3000 (admin/admin)"
echo ""
echo -e "${BLUE}Quick Start:${NC}"
echo "  1. Open the Dashboard: http://localhost:8501"
echo "  2. Register/Login"
echo "  3. Go to '🚀 New Analysis'"
echo "  4. Enter URLs to analyze"
echo "  5. Monitor progress in '📈 Results'"
echo ""
echo -e "${YELLOW}To stop all services:${NC}"
echo "  docker-compose down"
echo ""
echo -e "${YELLOW}To view logs:${NC}"
echo "  docker-compose logs -f [service-name]"
echo "  Example: docker-compose logs -f api"
echo ""
echo -e "${BLUE}Available services:${NC}"
echo "  - api (FastAPI backend)"
echo "  - worker (Celery workers)"
echo "  - dashboard (Streamlit frontend)"
echo "  - postgres (Database)"
echo "  - redis (Task queue)"
echo "  - airflow-webserver"
echo "  - airflow-scheduler"
echo "  - prometheus"
echo "  - grafana"
echo ""

# Run a simple test
echo -e "${BLUE}Running quick health check...${NC}"
if curl -s http://localhost:8000/health | grep -q "healthy"; then
    echo -e "${GREEN}✓ API is healthy${NC}"
else
    echo -e "${YELLOW}⚠ API health check returned unexpected response${NC}"
fi

echo ""
echo -e "${GREEN}Demo setup complete! 🎉${NC}"
echo ""

# Optional: Open browser
read -p "Open dashboard in browser? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    if command -v xdg-open &> /dev/null; then
        xdg-open http://localhost:8501
    elif command -v open &> /dev/null; then
        open http://localhost:8501
    else
        echo "Please open http://localhost:8501 in your browser"
    fi
fi