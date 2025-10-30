# utils/__init__.py
"""
Utility functions for the Agentic Sentiment Intelligence System
"""

import json
import os
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, List
import logging

logger = logging.getLogger(__name__)


# File I/O utilities
def save_json(data: Any, filepath: str):
    """Save data as JSON"""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2, default=str)
    logger.info(f"Saved JSON to {filepath}")


def load_json(filepath: str) -> Any:
    """Load JSON data"""
    with open(filepath, 'r') as f:
        data = json.load(f)
    logger.info(f"Loaded JSON from {filepath}")
    return data


def save_jsonl(data: List[Dict], filepath: str):
    """Save data as JSONL (one JSON per line)"""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, 'w') as f:
        for item in data:
            f.write(json.dumps(item, default=str) + '\n')
    logger.info(f"Saved {len(data)} items to {filepath}")


def load_jsonl(filepath: str) -> List[Dict]:
    """Load JSONL data"""
    data = []
    with open(filepath, 'r') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    logger.info(f"Loaded {len(data)} items from {filepath}")
    return data


# Timestamp utilities
def get_timestamp() -> str:
    """Get current timestamp as string"""
    return datetime.utcnow().isoformat()


def format_timestamp(dt: datetime, format: str = "%Y-%m-%d %H:%M:%S") -> str:
    """Format datetime as string"""
    return dt.strftime(format)


# Data validation
def validate_article(article: Dict) -> bool:
    """Validate article has required fields"""
    required = ['url', 'title', 'content']
    return all(field in article for field in required)


def validate_articles_batch(articles: List[Dict]) -> List[Dict]:
    """Filter valid articles"""
    valid = [a for a in articles if validate_article(a)]
    logger.info(f"Validated: {len(valid)}/{len(articles)} articles valid")
    return valid


# Environment utilities
def get_env_or_default(key: str, default: Any = None) -> Any:
    """Get environment variable or default"""
    return os.getenv(key, default)


def ensure_directories(*paths: str):
    """Ensure directories exist"""
    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=True)


# String utilities
def truncate_string(s: str, max_length: int = 100, suffix: str = "...") -> str:
    """Truncate string to max length"""
    if len(s) <= max_length:
        return s
    return s[:max_length - len(suffix)] + suffix


def sanitize_filename(filename: str) -> str:
    """Sanitize filename for safe file system operations"""
    import re
    # Remove invalid characters
    filename = re.sub(r'[<>:"/\\|?*]', '_', filename)
    # Limit length
    return filename[:200]


# Progress tracking
class ProgressTracker:
    """Simple progress tracker"""
    
    def __init__(self, total: int, description: str = "Processing"):
        self.total = total
        self.current = 0
        self.description = description
    
    def update(self, increment: int = 1):
        """Update progress"""
        self.current += increment
        percentage = (self.current / self.total) * 100
        logger.info(f"{self.description}: {self.current}/{self.total} ({percentage:.1f}%)")
    
    def complete(self):
        """Mark as complete"""
        self.current = self.total
        logger.info(f"{self.description}: Complete!")


# Export all
__all__ = [
    'save_json',
    'load_json',
    'save_jsonl',
    'load_jsonl',
    'get_timestamp',
    'format_timestamp',
    'validate_article',
    'validate_articles_batch',
    'get_env_or_default',
    'ensure_directories',
    'truncate_string',
    'sanitize_filename',
    'ProgressTracker'
]