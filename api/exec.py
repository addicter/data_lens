"""SQL execution layer with SQLAlchemy and Superset SQL Lab API support."""

import asyncio
import time
from typing import Dict, List, Any, Optional, Tuple
import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError
import httpx
from opentelemetry import trace
import structlog

from .config import settings
from .models import SQLResult, DatasetInfo

logger = structlog.get_logger(__name__)
tracer = trace.get_tracer(__name__)


class SQLExecutor:
    """Executes SQL queries against the data warehouse."""
    
    def __init__(self):
        self.engine = None
        self._connected = False
    
    async def connect(self) -> None:
        """Connect to the database."""
        if self._connected:
            return
            
        try:
            self.engine = create_engine(
                settings.warehouse_dsn,
                pool_pre_ping=True,
                pool_recycle=3600,
                echo=settings.debug
            )
            
            # Test connection
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            
            self._connected = True
            logger.info("Connected to warehouse", dsn=settings.warehouse_dsn.split('@')[0] + '@***')
            
        except Exception as e:
            logger.error("Failed to connect to warehouse", error=str(e))
            self._connected = False
            raise
    
    async def execute_sql(
        self,
        sql: str,
        dataset: DatasetInfo,
        timeout: int = None
    ) -> SQLResult:
        """Execute SQL query and return results."""
        if timeout is None:
            timeout = settings.max_execution_time
            
        with tracer.start_as_current_span("execute_sql") as span:
            span.set_attribute("sql", sql[:200] + "..." if len(sql) > 200 else sql)
            span.set_attribute("dataset_id", dataset.id)
            span.set_attribute("timeout", timeout)
            
            if not self._connected:
                await self.connect()
            
            start_time = time.time()
            
            try:
                # Execute with timeout
                loop = asyncio.get_event_loop()
                result = await asyncio.wait_for(
                    loop.run_in_executor(None, self._execute_sync, sql),
                    timeout=timeout
                )
                
                execution_time_ms = (time.time() - start_time) * 1000
                
                span.set_attribute("execution_time_ms", execution_time_ms)
                span.set_attribute("row_count", len(result["data"]))
                
                logger.info(
                    "SQL execution successful",
                    execution_time_ms=execution_time_ms,
                    row_count=len(result["data"]),
                    dataset_id=dataset.id
                )
                
                return SQLResult(
                    sql=sql,
                    data=result["data"],
                    columns=result["columns"],
                    row_count=len(result["data"]),
                    execution_time_ms=execution_time_ms,
                    reasoning="Query executed successfully"
                )
                
            except asyncio.TimeoutError:
                error_msg = f"Query execution timed out after {timeout} seconds"
                span.record_exception(Exception(error_msg))
                logger.error("SQL execution timeout", timeout=timeout)
                raise ValueError(error_msg)
                
            except Exception as e:
                span.record_exception(e)
                logger.error("SQL execution failed", error=str(e))
                raise
    
    def _execute_sync(self, sql: str) -> Dict[str, Any]:
        """Synchronous SQL execution (called from executor)."""
        with self.engine.connect() as conn:
            result = conn.execute(text(sql))
            
            # Convert to list of dicts
            columns = list(result.keys())
            data = [dict(zip(columns, row)) for row in result.fetchall()]
            
            return {
                "data": data,
                "columns": columns
            }
    
    async def test_connection(self) -> Dict[str, Any]:
        """Test database connection and return info."""
        try:
            if not self._connected:
                await self.connect()
            
            with self.engine.connect() as conn:
                # Get database info
                result = conn.execute(text("SELECT version()"))
                version = result.fetchone()[0] if result.rowcount > 0 else "unknown"
                
                return {
                    "connected": True,
                    "version": version,
                    "dialect": self.engine.dialect.name
                }
                
        except Exception as e:
            return {
                "connected": False,
                "error": str(e)
            }
    
    async def get_table_info(self, table_name: str) -> Dict[str, Any]:
        """Get information about a specific table."""
        try:
            if not self._connected:
                await self.connect()
            
            with self.engine.connect() as conn:
                # Get row count
                count_result = conn.execute(text(f"SELECT COUNT(*) FROM {table_name}"))
                row_count = count_result.fetchone()[0]
                
                # Get sample data
                sample_result = conn.execute(text(f"SELECT * FROM {table_name} LIMIT 5"))
                sample_data = [dict(zip(sample_result.keys(), row)) for row in sample_result.fetchall()]
                
                return {
                    "table_name": table_name,
                    "row_count": row_count,
                    "sample_data": sample_data
                }
                
        except Exception as e:
            logger.error("Failed to get table info", table=table_name, error=str(e))
            return {
                "table_name": table_name,
                "error": str(e)
            }


class SupersetSQLExecutor:
    """Execute SQL via Superset SQL Lab API (alternative to direct DB access)."""
    
    def __init__(self):
        self.base_url = settings.superset_host.rstrip("/")
        self.headers = {"Authorization": f"Bearer {settings.superset_token}"}
    
    async def execute_sql(
        self,
        sql: str,
        dataset: DatasetInfo,
        timeout: int = None
    ) -> SQLResult:
        """Execute SQL via Superset SQL Lab API."""
        if not settings.superset_token:
            raise ValueError("Superset token not configured")
        
        if timeout is None:
            timeout = settings.max_execution_time
            
        with tracer.start_as_current_span("superset_execute_sql") as span:
            span.set_attribute("sql", sql[:200] + "..." if len(sql) > 200 else sql)
            span.set_attribute("dataset_id", dataset.id)
            
            start_time = time.time()
            
            try:
                async with httpx.AsyncClient(timeout=timeout) as client:
                    # Execute SQL via SQL Lab
                    payload = {
                        "database_id": dataset.database_id,
                        "sql": sql,
                        "runAsync": False,
                        "schema": dataset.schema_name
                    }
                    
                    response = await client.post(
                        f"{self.base_url}/api/v1/sqllab/execute/",
                        json=payload,
                        headers=self.headers
                    )
                    response.raise_for_status()
                    
                    result_data = response.json()
                    
                    if result_data.get("status") != "success":
                        error_msg = result_data.get("error", "Unknown error")
                        raise ValueError(f"Superset execution failed: {error_msg}")
                    
                    execution_time_ms = (time.time() - start_time) * 1000
                    
                    # Parse results
                    query_result = result_data.get("data", {})
                    columns = query_result.get("columns", [])
                    data = query_result.get("data", [])
                    
                    # Convert to list of dicts
                    formatted_data = []
                    for row in data:
                        formatted_data.append(dict(zip([col["name"] for col in columns], row)))
                    
                    span.set_attribute("execution_time_ms", execution_time_ms)
                    span.set_attribute("row_count", len(formatted_data))
                    
                    return SQLResult(
                        sql=sql,
                        data=formatted_data,
                        columns=[col["name"] for col in columns],
                        row_count=len(formatted_data),
                        execution_time_ms=execution_time_ms,
                        reasoning="Query executed via Superset SQL Lab"
                    )
                    
            except Exception as e:
                span.record_exception(e)
                logger.error("Superset SQL execution failed", error=str(e))
                raise


class ExecutionManager:
    """Manages SQL execution with fallback options."""
    
    def __init__(self):
        self.direct_executor = SQLExecutor()
        self.superset_executor = SupersetSQLExecutor()
        self.prefer_direct = True  # Prefer direct DB access for better performance
    
    async def execute_sql(
        self,
        sql: str,
        dataset: DatasetInfo,
        timeout: int = None
    ) -> SQLResult:
        """Execute SQL with fallback between direct and Superset execution."""
        
        with tracer.start_as_current_span("execute_sql_managed") as span:
            span.set_attribute("prefer_direct", self.prefer_direct)
            
            # Try direct execution first if preferred and configured
            if self.prefer_direct and settings.warehouse_dsn:
                try:
                    result = await self.direct_executor.execute_sql(sql, dataset, timeout)
                    span.set_attribute("execution_method", "direct")
                    return result
                except Exception as e:
                    logger.warning("Direct execution failed, trying Superset", error=str(e))
            
            # Fallback to Superset SQL Lab
            if settings.superset_token:
                try:
                    result = await self.superset_executor.execute_sql(sql, dataset, timeout)
                    span.set_attribute("execution_method", "superset")
                    return result
                except Exception as e:
                    logger.error("Superset execution also failed", error=str(e))
                    raise
            
            raise ValueError("No working SQL execution method available")
    
    async def test_connections(self) -> Dict[str, Any]:
        """Test all available connection methods."""
        results = {}
        
        # Test direct connection
        if settings.warehouse_dsn:
            try:
                direct_result = await self.direct_executor.test_connection()
                results["direct"] = direct_result
            except Exception as e:
                results["direct"] = {"connected": False, "error": str(e)}
        
        # Test Superset connection
        if settings.superset_token:
            try:
                async with httpx.AsyncClient() as client:
                    response = await client.get(
                        f"{settings.superset_host}/api/v1/security/csrf_token/",
                        headers={"Authorization": f"Bearer {settings.superset_token}"}
                    )
                    results["superset"] = {
                        "connected": response.status_code == 200,
                        "status_code": response.status_code
                    }
            except Exception as e:
                results["superset"] = {"connected": False, "error": str(e)}
        
        return results
    
    async def dry_run_query(self, sql: str, dataset: DatasetInfo) -> Dict[str, Any]:
        """Perform a dry run to estimate query cost/time without full execution."""
        
        # Create a COUNT(*) version to estimate rows
        count_sql = f"SELECT COUNT(*) as estimated_rows FROM ({sql.rstrip(';')}) as subq"
        
        try:
            start_time = time.time()
            
            if self.prefer_direct and settings.warehouse_dsn:
                if not self.direct_executor._connected:
                    await self.direct_executor.connect()
                
                with self.direct_executor.engine.connect() as conn:
                    result = conn.execute(text(count_sql))
                    estimated_rows = result.fetchone()[0]
            else:
                # Use Superset for dry run
                count_result = await self.superset_executor.execute_sql(count_sql, dataset, timeout=10)
                estimated_rows = count_result.data[0]["estimated_rows"] if count_result.data else 0
            
            dry_run_time_ms = (time.time() - start_time) * 1000
            
            return {
                "estimated_rows": estimated_rows,
                "dry_run_time_ms": dry_run_time_ms,
                "safe_to_execute": estimated_rows <= settings.max_rows * 2
            }
            
        except Exception as e:
            logger.warning("Dry run failed", error=str(e))
            return {
                "estimated_rows": -1,
                "dry_run_time_ms": -1,
                "safe_to_execute": False,
                "error": str(e)
            }


# Global execution manager
execution_manager = ExecutionManager()


async def execute_query(
    sql: str,
    dataset: DatasetInfo,
    timeout: int = None
) -> SQLResult:
    """Execute SQL query with comprehensive error handling."""
    return await execution_manager.execute_sql(sql, dataset, timeout)


async def execute_with_preview(
    sql: str,
    dataset: DatasetInfo,
    preview_rows: int = 50
) -> Tuple[SQLResult, Dict[str, Any]]:
    """Execute query and return both full results and preview statistics."""
    
    # Execute the query
    result = await execute_query(sql, dataset)
    
    # Generate preview statistics
    preview_stats = _generate_preview_stats(result.data, preview_rows)
    
    return result, preview_stats


def _generate_preview_stats(data: List[Dict[str, Any]], preview_rows: int) -> Dict[str, Any]:
    """Generate statistics for data preview."""
    if not data:
        return {"total_rows": 0, "preview_rows": 0}
    
    df = pd.DataFrame(data)
    preview_data = data[:preview_rows]
    
    stats = {
        "total_rows": len(data),
        "preview_rows": len(preview_data),
        "columns": list(df.columns),
        "column_stats": {}
    }
    
    # Generate column-level statistics
    for column in df.columns:
        col_data = df[column].dropna()
        
        if col_data.empty:
            stats["column_stats"][column] = {
                "type": "unknown",
                "null_count": len(df) - len(col_data),
                "null_percentage": 100.0
            }
            continue
        
        col_stats = {
            "type": str(df[column].dtype),
            "null_count": df[column].isnull().sum(),
            "null_percentage": (df[column].isnull().sum() / len(df)) * 100,
            "unique_count": df[column].nunique()
        }
        
        # Type-specific statistics
        if pd.api.types.is_numeric_dtype(col_data):
            col_stats.update({
                "min": float(col_data.min()),
                "max": float(col_data.max()),
                "mean": float(col_data.mean()),
                "median": float(col_data.median()),
                "std": float(col_data.std())
            })
        elif pd.api.types.is_datetime64_any_dtype(col_data):
            col_stats.update({
                "min_date": str(col_data.min()),
                "max_date": str(col_data.max())
            })
        else:
            # Categorical/text
            value_counts = col_data.value_counts().head(5)
            col_stats.update({
                "top_values": value_counts.to_dict(),
                "avg_length": float(col_data.astype(str).str.len().mean()) if len(col_data) > 0 else 0
            })
        
        stats["column_stats"][column] = col_stats
    
    return stats


async def validate_query_performance(sql: str, dataset: DatasetInfo) -> Dict[str, Any]:
    """Validate query performance characteristics."""
    
    try:
        # Perform dry run
        dry_run_result = await execution_manager.dry_run_query(sql, dataset)
        
        performance_info = {
            "estimated_rows": dry_run_result.get("estimated_rows", -1),
            "dry_run_time_ms": dry_run_result.get("dry_run_time_ms", -1),
            "safe_to_execute": dry_run_result.get("safe_to_execute", False),
            "warnings": []
        }
        
        # Add warnings based on estimates
        estimated_rows = dry_run_result.get("estimated_rows", 0)
        
        if estimated_rows > settings.max_rows:
            performance_info["warnings"].append(
                f"Query may return {estimated_rows} rows, exceeding limit of {settings.max_rows}"
            )
        
        if dry_run_result.get("dry_run_time_ms", 0) > 5000:  # 5 seconds
            performance_info["warnings"].append(
                "Query may be slow based on dry run timing"
            )
        
        return performance_info
        
    except Exception as e:
        logger.warning("Performance validation failed", error=str(e))
        return {
            "estimated_rows": -1,
            "safe_to_execute": True,  # Allow execution if we can't estimate
            "warnings": [f"Performance validation failed: {str(e)}"]
        }