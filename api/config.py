"""Configuration management for the visualization system."""

import os
import logging
from typing import List, Optional
from pydantic import BaseSettings, Field
import structlog
from opentelemetry import trace, metrics
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.resources import Resource
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.instrumentation.sqlalchemy import SQLAlchemyInstrumentor
from opentelemetry.instrumentation.redis import RedisInstrumentor


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # Superset Configuration
    superset_host: str = Field(default="http://localhost:8088", env="SUPERSET_HOST")
    superset_token: Optional[str] = Field(default=None, env="SUPERSET_TOKEN")
    superset_username: str = Field(default="admin", env="SUPERSET_USERNAME")
    superset_password: str = Field(default="admin", env="SUPERSET_PASSWORD")
    
    # Database Configuration
    warehouse_dsn: str = Field(default="postgresql://user:password@localhost:5432/superset", env="WAREHOUSE_DSN")
    default_dialect: str = Field(default="postgresql", env="DEFAULT_DIALECT")
    default_dataset_id: int = Field(default=1, env="DEFAULT_DATASET_ID")
    
    # LLM Provider Configuration
    llm_provider: str = Field(default="openai", env="LLM_PROVIDER")
    openai_api_key: Optional[str] = Field(default=None, env="OPENAI_API_KEY")
    anthropic_api_key: Optional[str] = Field(default=None, env="ANTHROPIC_API_KEY")
    ollama_base_url: str = Field(default="http://localhost:11434", env="OLLAMA_BASE_URL")
    
    # Cache Configuration
    redis_url: str = Field(default="redis://localhost:6379/0", env="REDIS_URL")
    
    # Security & Limits
    max_rows: int = Field(default=5000, env="MAX_ROWS")
    max_execution_time: int = Field(default=30, env="MAX_EXECUTION_TIME")
    pii_columns: List[str] = Field(default=["email", "ssn", "phone", "credit_card", "social_security"], env="PII_COLUMNS")
    
    # Observability
    log_level: str = Field(default="INFO", env="LOG_LEVEL")
    otel_exporter_otlp_endpoint: Optional[str] = Field(default=None, env="OTEL_EXPORTER_OTLP_ENDPOINT")
    otel_service_name: str = Field(default="viz-system", env="OTEL_SERVICE_NAME")
    
    # Development
    debug: bool = Field(default=False, env="DEBUG")
    cors_origins: List[str] = Field(default=["http://localhost:5173", "http://localhost:3000"], env="CORS_ORIGINS")
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


def setup_logging(settings: Settings) -> None:
    """Configure structured logging."""
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper()),
        format="%(message)s"
    )
    
    structlog.configure(
        processors=[
            structlog.stdlib.filter_by_level,
            structlog.stdlib.add_logger_name,
            structlog.stdlib.add_log_level,
            structlog.stdlib.PositionalArgumentsFormatter(),
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.UnicodeDecoder(),
            structlog.processors.JSONRenderer()
        ],
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )


def setup_telemetry(settings: Settings) -> None:
    """Configure OpenTelemetry tracing and metrics."""
    if not settings.otel_exporter_otlp_endpoint:
        return
    
    # Configure resource
    resource = Resource.create({
        "service.name": settings.otel_service_name,
        "service.version": "1.0.0",
    })
    
    # Configure tracing
    trace_provider = TracerProvider(resource=resource)
    if settings.otel_exporter_otlp_endpoint:
        otlp_exporter = OTLPSpanExporter(endpoint=settings.otel_exporter_otlp_endpoint)
        span_processor = BatchSpanProcessor(otlp_exporter)
        trace_provider.add_span_processor(span_processor)
    
    trace.set_tracer_provider(trace_provider)
    
    # Configure metrics
    metric_reader = PeriodicExportingMetricReader(
        OTLPMetricExporter(endpoint=settings.otel_exporter_otlp_endpoint),
        export_interval_millis=5000,
    )
    metric_provider = MeterProvider(resource=resource, metric_readers=[metric_reader])
    metrics.set_meter_provider(metric_provider)
    
    # Auto-instrument libraries
    FastAPIInstrumentor.instrument()
    SQLAlchemyInstrumentor.instrument()
    RedisInstrumentor.instrument()


# Global settings instance
settings = Settings()

# Initialize logging and telemetry
setup_logging(settings)
setup_telemetry(settings)

# Get logger
logger = structlog.get_logger(__name__)