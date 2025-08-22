"""Pydantic models for API schemas and data structures."""

from typing import Dict, List, Optional, Any, Union
from datetime import datetime
from enum import Enum
from pydantic import BaseModel, Field, validator


class ChartType(str, Enum):
    """Supported chart types."""
    LINE = "line"
    BAR = "bar"
    STACKED_BAR = "stacked_bar"
    GROUPED_BAR = "grouped_bar"
    AREA = "area"
    SCATTER = "scatter"
    PIE = "pie"
    HISTOGRAM = "histogram"
    BOX = "box"
    HEATMAP = "heatmap"
    CHOROPLETH = "choropleth"


class ColumnType(str, Enum):
    """Column semantic types."""
    NUMERIC = "numeric"
    CATEGORICAL = "categorical"
    TEMPORAL = "temporal"
    BOOLEAN = "boolean"
    TEXT = "text"
    GEOGRAPHICAL = "geographical"


class ColumnInfo(BaseModel):
    """Information about a database column."""
    name: str
    type: str
    semantic_type: ColumnType
    nullable: bool = True
    primary_key: bool = False
    foreign_key: Optional[str] = None
    description: Optional[str] = None
    sample_values: List[Any] = Field(default_factory=list)
    unique_count: Optional[int] = None
    min_value: Optional[Union[int, float, str]] = None
    max_value: Optional[Union[int, float, str]] = None


class TableSchema(BaseModel):
    """Schema information for a database table."""
    name: str
    columns: List[ColumnInfo]
    row_count: Optional[int] = None
    description: Optional[str] = None
    tags: List[str] = Field(default_factory=list)
    last_updated: Optional[datetime] = None


class DatasetInfo(BaseModel):
    """Superset dataset information."""
    id: int
    name: str
    table_name: str
    schema_name: Optional[str] = None
    database_id: int
    description: Optional[str] = None
    columns: List[ColumnInfo]
    metrics: List[Dict[str, Any]] = Field(default_factory=list)
    filters: List[Dict[str, Any]] = Field(default_factory=list)


class VegaLiteSpec(BaseModel):
    """Vega-Lite chart specification."""
    schema_: str = Field(alias="$schema", default="https://vega.github.io/schema/vega-lite/v5.json")
    description: Optional[str] = None
    data: Dict[str, Any]
    mark: Union[str, Dict[str, Any]]
    encoding: Dict[str, Any]
    width: Optional[int] = None
    height: Optional[int] = None
    title: Optional[Union[str, Dict[str, Any]]] = None
    config: Optional[Dict[str, Any]] = None


class ChartSuggestion(BaseModel):
    """Chart suggestion with Vega-Lite specification."""
    type: ChartType
    reasoning: str
    confidence: float = Field(ge=0.0, le=1.0)
    vega_lite_spec: VegaLiteSpec
    fields: Dict[str, str] = Field(default_factory=dict)  # x, y, color mappings


class SQLResult(BaseModel):
    """Result of SQL execution."""
    sql: str
    data: List[Dict[str, Any]]
    columns: List[str]
    row_count: int
    execution_time_ms: float
    reasoning: str
    limits_applied: bool = False
    chart_suggestion: Optional[ChartSuggestion] = None


class PromptRequest(BaseModel):
    """Request for natural language to SQL conversion."""
    prompt: str = Field(..., min_length=1, max_length=1000)
    dataset_id: Optional[int] = None
    dataset_name: Optional[str] = None
    context: Optional[Dict[str, Any]] = Field(default_factory=dict)
    chart_preferences: Optional[Dict[str, Any]] = Field(default_factory=dict)


class PromptResponse(BaseModel):
    """Response from natural language to SQL conversion."""
    sql: str
    reasoning: str
    data_preview: List[Dict[str, Any]]
    chart: ChartSuggestion
    execution_time_ms: float
    cached: bool = False
    dataset_info: DatasetInfo


class PublishRequest(BaseModel):
    """Request to publish chart to Superset."""
    sql: str
    chart_spec: VegaLiteSpec
    dataset_id: int
    title: str
    description: Optional[str] = None
    dashboard_id: Optional[int] = None


class PublishResponse(BaseModel):
    """Response from publishing chart to Superset."""
    slice_id: int
    permalink: str
    title: str
    created: bool  # True if new, False if updated


class ValidationError(BaseModel):
    """SQL validation error details."""
    error_type: str
    message: str
    line: Optional[int] = None
    column: Optional[int] = None
    suggestion: Optional[str] = None


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    timestamp: datetime
    version: str = "1.0.0"
    dependencies: Dict[str, str] = Field(default_factory=dict)


class TableListResponse(BaseModel):
    """Response for listing available tables."""
    tables: List[TableSchema]
    total_count: int
    cached: bool = False


class SchemaResponse(BaseModel):
    """Response for dataset schema information."""
    dataset: DatasetInfo
    schema_hash: str
    cached: bool = False


class ErrorResponse(BaseModel):
    """Standard error response."""
    error: str
    error_type: str
    details: Optional[Dict[str, Any]] = None
    request_id: Optional[str] = None


class CacheStats(BaseModel):
    """Cache statistics."""
    hits: int
    misses: int
    hit_rate: float
    total_keys: int
    memory_usage: Optional[str] = None


class LLMUsage(BaseModel):
    """LLM API usage statistics."""
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_estimate: Optional[float] = None


class RequestMetrics(BaseModel):
    """Request execution metrics."""
    request_id: str
    duration_ms: float
    sql_execution_ms: Optional[float] = None
    llm_call_ms: Optional[float] = None
    cache_hit: bool
    llm_usage: Optional[LLMUsage] = None