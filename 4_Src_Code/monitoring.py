# monitoring.py - Centralized Monitoring & Logging
"""
Comprehensive monitoring, logging, and alerting system
Integrates with Prometheus, Grafana, and logging services
"""

import logging
import logging.handlers
from pythonjsonlogger import jsonlogger
from prometheus_client import Counter, Histogram, Gauge, start_http_server
import time
from functools import wraps
from typing import Callable, Any
import os
from datetime import datetime

# ============= LOGGING CONFIGURATION =============

class CustomJsonFormatter(jsonlogger.JsonFormatter):
    """Custom JSON formatter with additional fields"""
    
    def add_fields(self, log_record, record, message_dict):
        super(CustomJsonFormatter, self).add_fields(log_record, record, message_dict)
        log_record['timestamp'] = datetime.utcnow().isoformat()
        log_record['level'] = record.levelname
        log_record['service'] = 'agentic-sentiment-ai'
        log_record['environment'] = os.getenv('ENVIRONMENT', 'development')


def setup_logging(log_level=logging.INFO, log_file='app.log'):
    """
    Configure centralized logging with file rotation and JSON formatting
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Path to log file
    """
    # Create logger
    logger = logging.getLogger()
    logger.setLevel(log_level)
    
    # Remove existing handlers
    logger.handlers = []
    
    # Console Handler (Human-readable)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(log_level)
    console_format = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)
    
    # File Handler with Rotation (JSON format)
    file_handler = logging.handlers.RotatingFileHandler(
        log_file,
        maxBytes=10*1024*1024,  # 10MB
        backupCount=10
    )
    file_handler.setLevel(log_level)
    json_formatter = CustomJsonFormatter(
        '%(timestamp)s %(level)s %(name)s %(message)s'
    )
    file_handler.setFormatter(json_formatter)
    logger.addHandler(file_handler)
    
    # Syslog Handler (Optional - for centralized logging)
    if os.getenv('SYSLOG_HOST'):
        syslog_handler = logging.handlers.SysLogHandler(
            address=(os.getenv('SYSLOG_HOST'), int(os.getenv('SYSLOG_PORT', 514)))
        )
        syslog_handler.setFormatter(json_formatter)
        logger.addHandler(syslog_handler)
    
    logger.info("Logging configured successfully")
    return logger


# ============= PROMETHEUS METRICS =============

# Request Metrics
http_requests_total = Counter(
    'http_requests_total',
    'Total HTTP requests',
    ['method', 'endpoint', 'status']
)

http_request_duration_seconds = Histogram(
    'http_request_duration_seconds',
    'HTTP request latency',
    ['method', 'endpoint']
)

# Pipeline Metrics
pipeline_runs_total = Counter(
    'pipeline_runs_total',
    'Total pipeline runs',
    ['status']
)

pipeline_duration_seconds = Histogram(
    'pipeline_duration_seconds',
    'Pipeline execution duration',
    ['stage']
)

articles_processed_total = Counter(
    'articles_processed_total',
    'Total articles processed'
)

sentiment_score_distribution = Histogram(
    'sentiment_score_distribution',
    'Distribution of sentiment scores',
    buckets=[-1, -0.5, -0.1, 0, 0.1, 0.5, 1]
)

# Agent Metrics
agent_execution_duration = Histogram(
    'agent_execution_duration_seconds',
    'Agent execution duration',
    ['agent_name']
)

agent_failures_total = Counter(
    'agent_failures_total',
    'Total agent failures',
    ['agent_name', 'error_type']
)

# System Metrics
active_jobs_gauge = Gauge(
    'active_jobs',
    'Number of currently active jobs'
)

queue_size_gauge = Gauge(
    'queue_size',
    'Size of task queue',
    ['queue_name']
)

database_connections_gauge = Gauge(
    'database_connections',
    'Number of active database connections'
)


# ============= DECORATORS FOR AUTOMATIC MONITORING =============

def monitor_execution(metric_name: str = None):
    """
    Decorator to monitor function execution time and failures
    
    Args:
        metric_name: Name for the metric (defaults to function name)
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            name = metric_name or func.__name__
            start_time = time.time()
            
            try:
                result = func(*args, **kwargs)
                duration = time.time() - start_time
                
                # Record successful execution
                agent_execution_duration.labels(agent_name=name).observe(duration)
                logging.info(f"{name} executed successfully in {duration:.2f}s")
                
                return result
                
            except Exception as e:
                duration = time.time() - start_time
                error_type = type(e).__name__
                
                # Record failure
                agent_failures_total.labels(
                    agent_name=name,
                    error_type=error_type
                ).inc()
                
                logging.error(f"{name} failed after {duration:.2f}s: {str(e)}")
                raise
        
        return wrapper
    return decorator


def track_http_request(func: Callable) -> Callable:
    """Decorator to track HTTP request metrics"""
    @wraps(func)
    async def wrapper(*args, **kwargs):
        start_time = time.time()
        method = kwargs.get('method', 'GET')
        endpoint = kwargs.get('endpoint', 'unknown')
        
        try:
            result = await func(*args, **kwargs)
            status = 'success'
            
            # Record metrics
            duration = time.time() - start_time
            http_requests_total.labels(
                method=method,
                endpoint=endpoint,
                status=status
            ).inc()
            
            http_request_duration_seconds.labels(
                method=method,
                endpoint=endpoint
            ).observe(duration)
            
            return result
            
        except Exception as e:
            status = 'error'
            http_requests_total.labels(
                method=method,
                endpoint=endpoint,
                status=status
            ).inc()
            raise
    
    return wrapper


# ============= ALERTING SYSTEM =============

class AlertManager:
    """Manages alerts and notifications"""
    
    def __init__(self):
        self.webhook_url = os.getenv('ALERT_WEBHOOK_URL')
        self.email_enabled = os.getenv('ALERT_EMAIL_ENABLED', 'false').lower() == 'true'
        self.logger = logging.getLogger('AlertManager')
    
    def send_alert(self, severity: str, title: str, message: str, metadata: dict = None):
        """
        Send alert notification
        
        Args:
            severity: Alert severity (info, warning, error, critical)
            title: Alert title
            message: Alert message
            metadata: Additional metadata
        """
        alert_data = {
            'severity': severity,
            'title': title,
            'message': message,
            'timestamp': datetime.utcnow().isoformat(),
            'metadata': metadata or {}
        }
        
        self.logger.log(
            self._get_log_level(severity),
            f"ALERT [{severity.upper()}] {title}: {message}",
            extra=alert_data
        )
        
        # Send to webhook
        if self.webhook_url:
            self._send_webhook(alert_data)
        
        # Send email
        if self.email_enabled:
            self._send_email(alert_data)
    
    def _get_log_level(self, severity: str) -> int:
        """Convert severity to logging level"""
        mapping = {
            'info': logging.INFO,
            'warning': logging.WARNING,
            'error': logging.ERROR,
            'critical': logging.CRITICAL
        }
        return mapping.get(severity.lower(), logging.INFO)
    
    def _send_webhook(self, alert_data: dict):
        """Send alert to webhook"""
        import requests
        
        try:
            response = requests.post(
                self.webhook_url,
                json=alert_data,
                timeout=5
            )
            response.raise_for_status()
        except Exception as e:
            self.logger.error(f"Failed to send webhook alert: {e}")
    
    def _send_email(self, alert_data: dict):
        """Send alert via email"""
        # Implementation depends on email service (SendGrid, AWS SES, etc.)
        pass


# ============= HEALTH CHECK SYSTEM =============

class HealthChecker:
    """System health monitoring"""
    
    def __init__(self):
        self.logger = logging.getLogger('HealthChecker')
    
    def check_database(self) -> dict:
        """Check database connectivity"""
        from sqlalchemy import create_engine
        import os
        
        try:
            database_url = os.getenv('DATABASE_URL')
            engine = create_engine(database_url)
            
            with engine.connect() as conn:
                conn.execute("SELECT 1")
            
            return {'status': 'healthy', 'message': 'Database connection successful'}
        except Exception as e:
            return {'status': 'unhealthy', 'message': str(e)}
    
    def check_redis(self) -> dict:
        """Check Redis connectivity"""
        import redis
        import os
        
        try:
            redis_url = os.getenv('REDIS_URL')
            client = redis.from_url(redis_url)
            client.ping()
            
            return {'status': 'healthy', 'message': 'Redis connection successful'}
        except Exception as e:
            return {'status': 'unhealthy', 'message': str(e)}
    
    def check_disk_space(self) -> dict:
        """Check available disk space"""
        import shutil
        
        try:
            stat = shutil.disk_usage('/')
            free_gb = stat.free / (1024**3)
            total_gb = stat.total / (1024**3)
            percent_used = (stat.used / stat.total) * 100
            
            status = 'healthy' if percent_used < 85 else 'warning'
            
            return {
                'status': status,
                'free_gb': round(free_gb, 2),
                'total_gb': round(total_gb, 2),
                'percent_used': round(percent_used, 2)
            }
        except Exception as e:
            return {'status': 'unhealthy', 'message': str(e)}
    
    def check_memory(self) -> dict:
        """Check memory usage"""
        import psutil
        
        try:
            memory = psutil.virtual_memory()
            
            status = 'healthy' if memory.percent < 85 else 'warning'
            
            return {
                'status': status,
                'percent_used': round(memory.percent, 2),
                'available_gb': round(memory.available / (1024**3), 2),
                'total_gb': round(memory.total / (1024**3), 2)
            }
        except Exception as e:
            return {'status': 'unhealthy', 'message': str(e)}
    
    def check_all(self) -> dict:
        """Run all health checks"""
        checks = {
            'database': self.check_database(),
            'redis': self.check_redis(),
            'disk': self.check_disk_space(),
            'memory': self.check_memory()
        }
        
        # Overall status
        statuses = [check['status'] for check in checks.values()]
        if 'unhealthy' in statuses:
            overall_status = 'unhealthy'
        elif 'warning' in statuses:
            overall_status = 'degraded'
        else:
            overall_status = 'healthy'
        
        return {
            'overall_status': overall_status,
            'timestamp': datetime.utcnow().isoformat(),
            'checks': checks
        }


# ============= PERFORMANCE PROFILER =============

class PerformanceProfiler:
    """Profile code execution and identify bottlenecks"""
    
    def __init__(self):
        self.profiles = {}
        self.logger = logging.getLogger('PerformanceProfiler')
    
    def profile(self, name: str):
        """Context manager for profiling code blocks"""
        import time
        
        class ProfileContext:
            def __init__(self, profiler, name):
                self.profiler = profiler
                self.name = name
                self.start_time = None
            
            def __enter__(self):
                self.start_time = time.time()
                return self
            
            def __exit__(self, exc_type, exc_val, exc_tb):
                duration = time.time() - self.start_time
                self.profiler.record(self.name, duration)
        
        return ProfileContext(self, name)
    
    def record(self, name: str, duration: float):
        """Record execution time"""
        if name not in self.profiles:
            self.profiles[name] = []
        
        self.profiles[name].append(duration)
        
        # Log slow operations
        if duration > 5.0:
            self.logger.warning(f"Slow operation detected: {name} took {duration:.2f}s")
    
    def get_stats(self, name: str = None) -> dict:
        """Get profiling statistics"""
        import statistics
        
        if name:
            if name not in self.profiles:
                return {}
            
            data = self.profiles[name]
            return {
                'count': len(data),
                'avg': statistics.mean(data),
                'median': statistics.median(data),
                'min': min(data),
                'max': max(data),
                'stdev': statistics.stdev(data) if len(data) > 1 else 0
            }
        
        # Return stats for all profiles
        return {
            name: self.get_stats(name)
            for name in self.profiles.keys()
        }


# ============= USAGE TRACKER =============

class UsageTracker:
    """Track API usage and resource consumption"""
    
    def __init__(self):
        self.logger = logging.getLogger('UsageTracker')
    
    def track_api_call(self, user_id: str, endpoint: str, tokens_used: int = 0):
        """Track API call"""
        from sqlalchemy import create_engine
        from sqlalchemy.orm import sessionmaker
        import os
        
        # Log to database
        try:
            database_url = os.getenv('DATABASE_URL')
            engine = create_engine(database_url)
            Session = sessionmaker(bind=engine)
            session = Session()
            
            # In production, create an APIUsage model and save here
            self.logger.info(f"API call tracked: user={user_id}, endpoint={endpoint}, tokens={tokens_used}")
            
            session.close()
            
        except Exception as e:
            self.logger.error(f"Failed to track API usage: {e}")
    
    def get_usage_stats(self, user_id: str, period: str = 'day') -> dict:
        """Get usage statistics for a user"""
        # Implementation would query database
        return {
            'user_id': user_id,
            'period': period,
            'total_requests': 0,
            'total_tokens': 0
        }


# ============= ERROR TRACKING =============

class ErrorTracker:
    """Track and categorize errors"""
    
    def __init__(self):
        self.error_counts = {}
        self.logger = logging.getLogger('ErrorTracker')
    
    def track_error(self, error: Exception, context: dict = None):
        """Track error occurrence"""
        error_type = type(error).__name__
        
        if error_type not in self.error_counts:
            self.error_counts[error_type] = 0
        
        self.error_counts[error_type] += 1
        
        # Log error with context
        self.logger.error(
            f"Error tracked: {error_type}",
            extra={
                'error_type': error_type,
                'error_message': str(error),
                'context': context or {},
                'count': self.error_counts[error_type]
            },
            exc_info=True
        )
        
        # Send alert for critical errors
        if self.error_counts[error_type] > 10:
            alert_manager.send_alert(
                'warning',
                f'High error rate: {error_type}',
                f'{error_type} has occurred {self.error_counts[error_type]} times',
                {'error_type': error_type}
            )
    
    def get_error_stats(self) -> dict:
        """Get error statistics"""
        return {
            'total_errors': sum(self.error_counts.values()),
            'error_breakdown': self.error_counts.copy()
        }


# ============= INITIALIZE GLOBAL INSTANCES =============

alert_manager = AlertManager()
health_checker = HealthChecker()
performance_profiler = PerformanceProfiler()
usage_tracker = UsageTracker()
error_tracker = ErrorTracker()


# ============= PROMETHEUS METRICS SERVER =============

def start_metrics_server(port: int = 9090):
    """
    Start Prometheus metrics HTTP server
    
    Args:
        port: Port to serve metrics on
    """
    start_http_server(port)
    logging.info(f"Metrics server started on port {port}")


# ============= CUSTOM EXCEPTION HANDLER =============

def setup_exception_handler():
    """Setup global exception handler"""
    import sys
    
    def exception_handler(exc_type, exc_value, exc_traceback):
        """Handle uncaught exceptions"""
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_traceback)
            return
        
        logging.critical(
            "Uncaught exception",
            exc_info=(exc_type, exc_value, exc_traceback)
        )
        
        error_tracker.track_error(
            exc_value,
            {'type': 'uncaught_exception'}
        )
        
        alert_manager.send_alert(
            'critical',
            'Uncaught Exception',
            str(exc_value),
            {'type': exc_type.__name__}
        )
    
    sys.excepthook = exception_handler


# ============= STARTUP INITIALIZATION =============

def initialize_monitoring(
    log_level: str = 'INFO',
    metrics_port: int = 9090,
    enable_profiling: bool = True
):
    """
    Initialize complete monitoring system
    
    Args:
        log_level: Logging level
        metrics_port: Port for Prometheus metrics
        enable_profiling: Enable performance profiling
    """
    # Setup logging
    level = getattr(logging, log_level.upper())
    setup_logging(log_level=level)
    
    # Setup exception handler
    setup_exception_handler()
    
    # Start metrics server
    try:
        start_metrics_server(metrics_port)
    except Exception as e:
        logging.warning(f"Failed to start metrics server: {e}")
    
    logging.info("Monitoring system initialized successfully")
    
    return {
        'alert_manager': alert_manager,
        'health_checker': health_checker,
        'performance_profiler': performance_profiler if enable_profiling else None,
        'usage_tracker': usage_tracker,
        'error_tracker': error_tracker
    }


# ============= EXAMPLE USAGE =============

if __name__ == "__main__":
    # Initialize monitoring
    monitoring = initialize_monitoring(
        log_level='INFO',
        metrics_port=9090,
        enable_profiling=True
    )
    
    # Example: Profile a code block
    with performance_profiler.profile('example_operation'):
        time.sleep(0.1)
    
    # Example: Track an error
    try:
        raise ValueError("Example error")
    except Exception as e:
        error_tracker.track_error(e, {'operation': 'example'})
    
    # Example: Send alert
    alert_manager.send_alert(
        'info',
        'System Started',
        'Monitoring system initialized',
        {'version': '1.0.0'}
    )
    
    # Example: Health check
    health_status = health_checker.check_all()
    print(f"System health: {health_status['overall_status']}")
    
    # Example: Get profiling stats
    stats = performance_profiler.get_stats()
    print(f"Performance stats: {stats}")