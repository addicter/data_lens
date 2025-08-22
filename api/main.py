"""Main FastAPI application for the visualization system."""

import asyncio
import hashlib
import time
import uuid
from datetime import datetime
from typing import Dict, List, Any, Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from opentelemetry import trace
import structlog

from .config import settings, logger
from .models import (
    PromptRequest, PromptResponse, PublishRequest, PublishResponse,
    HealthResponse, TableListResponse, SchemaResponse, ErrorResponse,
    ValidationError, ColumnType
)
from .cache import cache_manager
from .schema_index import schema_indexer, get_schema_context, find_dataset_by_name
from .sqlgen import generate_sql
from .validator import validate_and_enhance_sql, is_sql_safe, sql_validator
from .exec import execute_with_preview, execution_manager
from .charts import generate_chart_suggestion, publish_to_superset
from .llm import llm_manager

tracer = trace.get_tracer(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan management."""
    # Startup
    logger.info("Starting visualization system")
    
    # Initialize connections
    await cache_manager.connect()
    await schema_indexer.initialize()
    
    # Test connections
    connection_results = await execution_manager.test_connections()
    logger.info("Connection test results", results=connection_results)
    
    yield
    
    # Shutdown
    logger.info("Shutting down visualization system")
    await cache_manager.disconnect()


app = FastAPI(
    title="Advanced Visualization System",
    description="Prompt-based visualization system with LLM and Apache Superset integration",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_request_id() -> str:
    """Generate unique request ID."""
    return str(uuid.uuid4())


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler."""
    request_id = getattr(request.state, 'request_id', 'unknown')
    logger.error("Unhandled exception", request_id=request_id, error=str(exc), exc_info=exc)
    
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="Internal server error",
            error_type="server_error",
            request_id=request_id
        ).dict()
    )


@app.middleware("http")
async def add_request_id_middleware(request, call_next):
    """Add request ID to all requests."""
    request_id = get_request_id()
    request.state.request_id = request_id
    
    start_time = time.time()
    response = await call_next(request)
    duration_ms = (time.time() - start_time) * 1000
    
    response.headers["X-Request-ID"] = request_id
    logger.info(
        "Request completed",
        request_id=request_id,
        method=request.method,
        path=request.url.path,
        status_code=response.status_code,
        duration_ms=duration_ms
    )
    
    return response


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    
    with tracer.start_as_current_span("health_check"):
        # Test dependencies
        dependencies = {}
        
        # Test cache
        cache_stats = await cache_manager.get_stats()
        dependencies["redis"] = "connected" if cache_stats.get("connected") else "disconnected"
        
        # Test database connections
        connection_results = await execution_manager.test_connections()
        dependencies.update(connection_results)
        
        # Test LLM provider
        try:
            test_response = await llm_manager.generate_with_retry(
                messages=[{"role": "user", "content": "test"}],
                max_tokens=10,
                temperature=0.0
            )
            dependencies["llm"] = f"connected ({settings.llm_provider})"
        except Exception as e:
            dependencies["llm"] = f"error: {str(e)}"
        
        return HealthResponse(
            status="healthy",
            timestamp=datetime.now(),
            dependencies=dependencies
        )


@app.post("/ask", response_model=PromptResponse)
async def ask_question(
    request: PromptRequest,
    background_tasks: BackgroundTasks,
    request_id: str = Depends(get_request_id)
):
    """Convert natural language prompt to SQL and generate chart."""
    
    with tracer.start_as_current_span("ask_question") as span:
        span.set_attribute("request_id", request_id)
        span.set_attribute("prompt", request.prompt)
        span.set_attribute("dataset_id", request.dataset_id)
        
        start_time = time.time()
        
        try:
            # Determine dataset
            if request.dataset_id:
                dataset = await schema_indexer.get_dataset_schema(request.dataset_id)
                if not dataset:
                    raise HTTPException(status_code=404, detail=f"Dataset {request.dataset_id} not found")
            elif request.dataset_name:
                dataset = await find_dataset_by_name(request.dataset_name)
                if not dataset:
                    raise HTTPException(status_code=404, detail=f"Dataset '{request.dataset_name}' not found")
            else:
                # Use default dataset
                dataset = await schema_indexer.get_dataset_schema(settings.default_dataset_id)
                if not dataset:
                    raise HTTPException(status_code=500, detail="No default dataset configured")
            
            # Check cache
            schema_hash = schema_indexer.get_schema_hash(dataset.id)
            cache_key = cache_manager.sql_key(
                prompt=request.prompt,
                dataset_id=dataset.id,
                schema_hash=schema_hash,
                provider=settings.llm_provider
            )
            
            cached_result = await cache_manager.get(cache_key)
            if cached_result:
                logger.info("Returning cached result", request_id=request_id)
                return PromptResponse(**cached_result, cached=True)
            
            # Get schema context
            dataset_info, schema_context = await get_schema_context(
                dataset.id, request.prompt, top_k=10
            )
            
            # Generate SQL
            sql_result = await generate_sql(
                prompt=request.prompt,
                dataset_id=dataset.id,
                schema_context=schema_context,
                dialect=settings.default_dialect
            )
            
            # Validate and enhance SQL
            enhanced_sql, validation_errors, suggestions = validate_and_enhance_sql(
                sql_result["sql"],
                dataset,
                settings.default_dialect
            )
            
            if validation_errors:
                error_details = [error.dict() for error in validation_errors]
                raise HTTPException(
                    status_code=400,
                    detail=f"SQL validation failed: {error_details[0]['message']}",
                    headers={"X-Validation-Errors": str(error_details)}
                )
            
            # Execute SQL
            exec_result, preview_stats = await execute_with_preview(
                enhanced_sql, dataset, preview_rows=50
            )
            
            # Infer column types from data
            column_types = {}
            for col in dataset.columns:
                column_types[col.name] = col.semantic_type
            
            # Generate chart suggestion
            chart_suggestion = await generate_chart_suggestion(
                data=exec_result.data,
                prompt=request.prompt,
                column_types=column_types
            )
            
            # Prepare response
            response_data = {
                "sql": enhanced_sql,
                "reasoning": sql_result["reasoning"],
                "data_preview": exec_result.data[:50],  # First 50 rows for preview
                "chart": chart_suggestion,
                "execution_time_ms": (time.time() - start_time) * 1000,
                "dataset_info": dataset
            }
            
            # Cache the result
            background_tasks.add_task(
                cache_manager.set,
                cache_key,
                response_data,
                ttl=3600  # 1 hour
            )
            
            span.set_attribute("total_duration_ms", response_data["execution_time_ms"])
            span.set_attribute("data_rows", len(exec_result.data))
            
            logger.info(
                "Question processed successfully",
                request_id=request_id,
                duration_ms=response_data["execution_time_ms"],
                rows_returned=len(exec_result.data)
            )
            
            return PromptResponse(**response_data)
            
        except HTTPException:
            raise
        except Exception as e:
            span.record_exception(e)
            logger.error("Failed to process question", request_id=request_id, error=str(e))
            raise HTTPException(status_code=500, detail=str(e))


@app.post("/publish", response_model=PublishResponse)
async def publish_chart(
    request: PublishRequest,
    request_id: str = Depends(get_request_id)
):
    """Publish chart to Superset."""
    
    with tracer.start_as_current_span("publish_chart") as span:
        span.set_attribute("request_id", request_id)
        span.set_attribute("dataset_id", request.dataset_id)
        span.set_attribute("title", request.title)
        
        try:
            # Validate SQL is safe
            if not is_sql_safe(request.sql):
                raise HTTPException(status_code=400, detail="SQL query is not safe for execution")
            
            # Get dataset info
            dataset = await schema_indexer.get_dataset_schema(request.dataset_id)
            if not dataset:
                raise HTTPException(status_code=404, detail=f"Dataset {request.dataset_id} not found")
            
            # Validate SQL against schema
            validation_errors = sql_validator.validate_sql(request.sql, dataset)
            if validation_errors:
                error_msg = "; ".join(error.message for error in validation_errors)
                raise HTTPException(status_code=400, detail=f"SQL validation failed: {error_msg}")
            
            # Publish to Superset
            result = await publish_to_superset(request)
            
            logger.info(
                "Chart published successfully",
                request_id=request_id,
                slice_id=result.slice_id,
                created=result.created
            )
            
            return result
            
        except HTTPException:
            raise
        except Exception as e:
            span.record_exception(e)
            logger.error("Failed to publish chart", request_id=request_id, error=str(e))
            raise HTTPException(status_code=500, detail=str(e))


@app.get("/tables", response_model=TableListResponse)
async def list_tables(request_id: str = Depends(get_request_id)):
    """List all available tables/datasets."""
    
    with tracer.start_as_current_span("list_tables"):
        try:
            # Check cache
            cache_key = cache_manager.superset_datasets_key()
            cached_result = await cache_manager.get(cache_key)
            
            if cached_result:
                return TableListResponse(**cached_result, cached=True)
            
            # Get datasets
            datasets = await schema_indexer.list_datasets()
            
            # Convert to table schemas
            tables = []
            for dataset in datasets:
                table_schema = {
                    "name": dataset.name,
                    "columns": dataset.columns,
                    "description": dataset.description,
                    "row_count": getattr(dataset, 'row_count', None)
                }
                tables.append(table_schema)
            
            response_data = {
                "tables": tables,
                "total_count": len(tables)
            }
            
            # Cache result
            await cache_manager.set(cache_key, response_data, ttl=1800)  # 30 minutes
            
            return TableListResponse(**response_data)
            
        except Exception as e:
            logger.error("Failed to list tables", request_id=request_id, error=str(e))
            raise HTTPException(status_code=500, detail=str(e))


@app.get("/schema/{dataset_id}", response_model=SchemaResponse)
async def get_dataset_schema(
    dataset_id: int,
    request_id: str = Depends(get_request_id)
):
    """Get schema information for a specific dataset."""
    
    with tracer.start_as_current_span("get_dataset_schema") as span:
        span.set_attribute("dataset_id", dataset_id)
        
        try:
            # Get dataset
            dataset = await schema_indexer.get_dataset_schema(dataset_id)
            if not dataset:
                raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found")
            
            # Generate schema hash
            schema_hash = schema_indexer.get_schema_hash(dataset_id)
            
            # Check cache
            cache_key = cache_manager.schema_key(dataset_id, schema_hash)
            cached_result = await cache_manager.get(cache_key)
            
            if cached_result:
                return SchemaResponse(**cached_result, cached=True)
            
            response_data = {
                "dataset": dataset,
                "schema_hash": schema_hash
            }
            
            # Cache result
            await cache_manager.set(cache_key, response_data, ttl=3600)  # 1 hour
            
            return SchemaResponse(**response_data)
            
        except HTTPException:
            raise
        except Exception as e:
            span.record_exception(e)
            logger.error("Failed to get dataset schema", dataset_id=dataset_id, error=str(e))
            raise HTTPException(status_code=500, detail=str(e))


@app.post("/refresh/{dataset_id}")
async def refresh_dataset_schema(
    dataset_id: int,
    request_id: str = Depends(get_request_id)
):
    """Refresh schema for a specific dataset."""
    
    with tracer.start_as_current_span("refresh_dataset_schema") as span:
        span.set_attribute("dataset_id", dataset_id)
        
        try:
            success = await schema_indexer.refresh_dataset(dataset_id)
            
            if success:
                return {"status": "success", "message": f"Dataset {dataset_id} schema refreshed"}
            else:
                raise HTTPException(status_code=500, detail="Failed to refresh dataset schema")
                
        except HTTPException:
            raise
        except Exception as e:
            span.record_exception(e)
            logger.error("Failed to refresh dataset", dataset_id=dataset_id, error=str(e))
            raise HTTPException(status_code=500, detail=str(e))


@app.post("/validate")
async def validate_sql_endpoint(
    sql: str,
    dataset_id: int,
    request_id: str = Depends(get_request_id)
):
    """Validate SQL query against dataset schema."""
    
    with tracer.start_as_current_span("validate_sql_endpoint") as span:
        span.set_attribute("dataset_id", dataset_id)
        span.set_attribute("sql_length", len(sql))
        
        try:
            # Get dataset
            dataset = await schema_indexer.get_dataset_schema(dataset_id)
            if not dataset:
                raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found")
            
            # Validate SQL
            enhanced_sql, validation_errors, suggestions = validate_and_enhance_sql(
                sql, dataset, settings.default_dialect
            )
            
            return {
                "valid": len(validation_errors) == 0,
                "enhanced_sql": enhanced_sql,
                "errors": [error.dict() for error in validation_errors],
                "suggestions": suggestions,
                "is_safe": is_sql_safe(sql)
            }
            
        except HTTPException:
            raise
        except Exception as e:
            span.record_exception(e)
            logger.error("SQL validation failed", error=str(e))
            raise HTTPException(status_code=500, detail=str(e))


@app.get("/datasets")
async def list_datasets(request_id: str = Depends(get_request_id)):
    """List all available datasets."""
    
    try:
        datasets = await schema_indexer.list_datasets()
        return {
            "datasets": [
                {
                    "id": ds.id,
                    "name": ds.name,
                    "table_name": ds.table_name,
                    "description": ds.description,
                    "column_count": len(ds.columns)
                }
                for ds in datasets
            ],
            "total_count": len(datasets)
        }
        
    except Exception as e:
        logger.error("Failed to list datasets", error=str(e))
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats")
async def get_system_stats(request_id: str = Depends(get_request_id)):
    """Get system statistics and metrics."""
    
    try:
        # Cache stats
        cache_stats = await cache_manager.get_stats()
        
        # Connection stats
        connection_stats = await execution_manager.test_connections()
        
        # Schema stats
        datasets = await schema_indexer.list_datasets()
        schema_stats = {
            "datasets_count": len(datasets),
            "total_columns": sum(len(ds.columns) for ds in datasets),
            "indexed": schema_indexer._initialized
        }
        
        return {
            "cache": cache_stats,
            "connections": connection_stats,
            "schema": schema_stats,
            "settings": {
                "llm_provider": settings.llm_provider,
                "default_dialect": settings.default_dialect,
                "max_rows": settings.max_rows,
                "max_execution_time": settings.max_execution_time
            }
        }
        
    except Exception as e:
        logger.error("Failed to get system stats", error=str(e))
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/explain")
async def explain_sql_endpoint(
    sql: str,
    dataset_id: int,
    request_id: str = Depends(get_request_id)
):
    """Generate natural language explanation of SQL query."""
    
    with tracer.start_as_current_span("explain_sql") as span:
        span.set_attribute("dataset_id", dataset_id)
        
        try:
            # Get dataset and schema context
            dataset = await schema_indexer.get_dataset_schema(dataset_id)
            if not dataset:
                raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found")
            
            schema_context = schema_indexer.format_schema_context(dataset)
            
            # Generate explanation
            from .llm import explain_sql
            explanation = await explain_sql(sql, schema_context)
            
            return {
                "sql": sql,
                "explanation": explanation,
                "dataset_name": dataset.name
            }
            
        except HTTPException:
            raise
        except Exception as e:
            span.record_exception(e)
            logger.error("Failed to explain SQL", error=str(e))
            raise HTTPException(status_code=500, detail=str(e))


@app.post("/refine")
async def refine_sql_endpoint(
    original_sql: str,
    refinement: str,
    dataset_id: int,
    request_id: str = Depends(get_request_id)
):
    """Refine existing SQL query based on user feedback."""
    
    with tracer.start_as_current_span("refine_sql") as span:
        span.set_attribute("dataset_id", dataset_id)
        span.set_attribute("refinement", refinement)
        
        try:
            # Get dataset and schema context
            dataset = await schema_indexer.get_dataset_schema(dataset_id)
            if not dataset:
                raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found")
            
            schema_context = schema_indexer.format_schema_context(dataset)
            
            # Refine SQL
            from .sqlgen import refine_sql_query
            refined_result = await refine_sql_query(
                original_sql, refinement, schema_context, settings.default_dialect
            )
            
            # Validate refined SQL
            enhanced_sql, validation_errors, suggestions = validate_and_enhance_sql(
                refined_result["sql"],
                dataset,
                settings.default_dialect
            )
            
            if validation_errors:
                error_details = [error.dict() for error in validation_errors]
                raise HTTPException(
                    status_code=400,
                    detail=f"Refined SQL validation failed: {error_details[0]['message']}"
                )
            
            return {
                "original_sql": original_sql,
                "refined_sql": enhanced_sql,
                "reasoning": refined_result["reasoning"],
                "changes": refined_result["changes"],
                "suggestions": suggestions
            }
            
        except HTTPException:
            raise
        except Exception as e:
            span.record_exception(e)
            logger.error("Failed to refine SQL", error=str(e))
            raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=settings.debug,
        log_config=None  # Use our structured logging
    )