"""Schema indexer with FAISS embeddings for table/column metadata."""

import asyncio
import hashlib
import json
from typing import Dict, List, Optional, Any, Tuple
import numpy as np
import pandas as pd
import faiss
import httpx
from sentence_transformers import SentenceTransformer
from sqlalchemy import create_engine, text, inspect
from sqlalchemy.exc import SQLAlchemyError
from opentelemetry import trace
import structlog

from .config import settings
from .models import DatasetInfo, ColumnInfo, ColumnType, TableSchema
from .cache import cache_manager

logger = structlog.get_logger(__name__)
tracer = trace.get_tracer(__name__)


class SchemaIndexer:
    """Indexes database schema and creates embeddings for semantic search."""
    
    def __init__(self):
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.index: Optional[faiss.IndexFlatIP] = None
        self.schema_chunks: List[Dict[str, Any]] = []
        self.datasets: Dict[int, DatasetInfo] = {}
        self._initialized = False
    
    async def initialize(self) -> None:
        """Initialize the schema index."""
        if self._initialized:
            return
            
        with tracer.start_as_current_span("schema_index_initialize"):
            try:
                # Load datasets from Superset or direct DB
                await self._load_datasets()
                
                # Create embeddings and FAISS index
                await self._build_embeddings()
                
                self._initialized = True
                logger.info("Schema index initialized", datasets_count=len(self.datasets))
                
            except Exception as e:
                logger.error("Failed to initialize schema index", error=str(e))
                raise
    
    async def _load_datasets(self) -> None:
        """Load dataset metadata from Superset API or direct database inspection."""
        # Try Superset API first
        datasets = await self._load_from_superset()
        
        if not datasets:
            # Fallback to direct database inspection
            datasets = await self._load_from_database()
        
        self.datasets = {ds.id: ds for ds in datasets}
        logger.info("Loaded datasets", count=len(datasets))
    
    async def _load_from_superset(self) -> List[DatasetInfo]:
        """Load datasets from Superset REST API."""
        if not settings.superset_token:
            logger.warning("No Superset token configured, skipping API load")
            return []
        
        with tracer.start_as_current_span("load_superset_datasets"):
            try:
                async with httpx.AsyncClient() as client:
                    headers = {"Authorization": f"Bearer {settings.superset_token}"}
                    
                    # Get datasets
                    response = await client.get(
                        f"{settings.superset_host}/api/v1/dataset/",
                        headers=headers,
                        params={"q": json.dumps({"page_size": 1000})}
                    )
                    response.raise_for_status()
                    
                    datasets_data = response.json()
                    datasets = []
                    
                    for item in datasets_data.get("result", []):
                        # Get detailed dataset info
                        dataset_response = await client.get(
                            f"{settings.superset_host}/api/v1/dataset/{item['id']}",
                            headers=headers
                        )
                        
                        if dataset_response.status_code == 200:
                            dataset_detail = dataset_response.json()["result"]
                            dataset = self._parse_superset_dataset(dataset_detail)
                            datasets.append(dataset)
                    
                    return datasets
                    
            except Exception as e:
                logger.warning("Failed to load from Superset API", error=str(e))
                return []
    
    async def _load_from_database(self) -> List[DatasetInfo]:
        """Load schema directly from database using SQLAlchemy."""
        with tracer.start_as_current_span("load_database_schema"):
            try:
                engine = create_engine(settings.warehouse_dsn)
                inspector = inspect(engine)
                
                datasets = []
                dataset_id = 1
                
                for table_name in inspector.get_table_names():
                    columns = []
                    
                    for col_info in inspector.get_columns(table_name):
                        column = ColumnInfo(
                            name=col_info["name"],
                            type=str(col_info["type"]),
                            semantic_type=self._infer_column_type(col_info),
                            nullable=col_info.get("nullable", True),
                            primary_key=col_info.get("primary_key", False)
                        )
                        columns.append(column)
                    
                    # Get sample data for better context
                    try:
                        with engine.connect() as conn:
                            sample_result = conn.execute(text(f"SELECT * FROM {table_name} LIMIT 5"))
                            sample_data = sample_result.fetchall()
                            
                            # Add sample values to columns
                            if sample_data:
                                for i, column in enumerate(columns):
                                    if i < len(sample_data[0]):
                                        column.sample_values = [row[i] for row in sample_data if row[i] is not None][:3]
                    except Exception as e:
                        logger.warning("Failed to get sample data", table=table_name, error=str(e))
                    
                    dataset = DatasetInfo(
                        id=dataset_id,
                        name=table_name,
                        table_name=table_name,
                        database_id=1,
                        columns=columns
                    )
                    datasets.append(dataset)
                    dataset_id += 1
                
                return datasets
                
            except Exception as e:
                logger.error("Failed to load from database", error=str(e))
                return []
    
    def _parse_superset_dataset(self, dataset_data: Dict[str, Any]) -> DatasetInfo:
        """Parse Superset dataset JSON into DatasetInfo model."""
        columns = []
        
        for col_data in dataset_data.get("columns", []):
            column = ColumnInfo(
                name=col_data["column_name"],
                type=col_data.get("type", "unknown"),
                semantic_type=self._map_superset_type(col_data.get("type", "")),
                nullable=col_data.get("is_dttm", False) is False,
                description=col_data.get("description")
            )
            columns.append(column)
        
        return DatasetInfo(
            id=dataset_data["id"],
            name=dataset_data["table_name"],
            table_name=dataset_data["table_name"],
            schema_name=dataset_data.get("schema"),
            database_id=dataset_data["database"]["id"],
            description=dataset_data.get("description"),
            columns=columns,
            metrics=dataset_data.get("metrics", []),
            filters=dataset_data.get("filters", [])
        )
    
    def _infer_column_type(self, col_info: Dict[str, Any]) -> ColumnType:
        """Infer semantic column type from SQLAlchemy column info."""
        type_str = str(col_info["type"]).lower()
        name = col_info["name"].lower()
        
        # Temporal patterns
        if any(keyword in type_str for keyword in ["timestamp", "datetime", "date", "time"]):
            return ColumnType.TEMPORAL
        if any(keyword in name for keyword in ["date", "time", "created", "updated", "timestamp"]):
            return ColumnType.TEMPORAL
        
        # Numeric patterns
        if any(keyword in type_str for keyword in ["int", "float", "decimal", "numeric", "real", "double"]):
            return ColumnType.NUMERIC
        
        # Boolean patterns
        if "boolean" in type_str or "bool" in type_str:
            return ColumnType.BOOLEAN
        
        # Geographic patterns
        if any(keyword in name for keyword in ["lat", "lng", "longitude", "latitude", "geo", "location"]):
            return ColumnType.GEOGRAPHICAL
        
        # Text patterns
        if any(keyword in type_str for keyword in ["text", "varchar", "char", "string"]):
            if any(keyword in name for keyword in ["id", "code", "category", "type", "status", "region"]):
                return ColumnType.CATEGORICAL
            return ColumnType.TEXT
        
        return ColumnType.CATEGORICAL
    
    def _map_superset_type(self, superset_type: str) -> ColumnType:
        """Map Superset column type to our semantic type."""
        type_lower = superset_type.lower()
        
        if "timestamp" in type_lower or "datetime" in type_lower:
            return ColumnType.TEMPORAL
        elif "int" in type_lower or "float" in type_lower or "decimal" in type_lower:
            return ColumnType.NUMERIC
        elif "bool" in type_lower:
            return ColumnType.BOOLEAN
        else:
            return ColumnType.CATEGORICAL
    
    async def _build_embeddings(self) -> None:
        """Build FAISS embeddings for schema chunks."""
        with tracer.start_as_current_span("build_embeddings"):
            # Create text chunks for each dataset and column
            chunks = []
            
            for dataset in self.datasets.values():
                # Dataset-level chunk
                dataset_text = self._create_dataset_text(dataset)
                chunks.append({
                    "text": dataset_text,
                    "type": "dataset",
                    "dataset_id": dataset.id,
                    "dataset_name": dataset.name
                })
                
                # Column-level chunks
                for column in dataset.columns:
                    column_text = self._create_column_text(dataset, column)
                    chunks.append({
                        "text": column_text,
                        "type": "column",
                        "dataset_id": dataset.id,
                        "dataset_name": dataset.name,
                        "column_name": column.name,
                        "column_type": column.semantic_type.value
                    })
            
            if not chunks:
                logger.warning("No schema chunks to embed")
                return
            
            # Generate embeddings
            texts = [chunk["text"] for chunk in chunks]
            embeddings = self.embedding_model.encode(texts, convert_to_numpy=True)
            
            # Create FAISS index
            dimension = embeddings.shape[1]
            self.index = faiss.IndexFlatIP(dimension)
            
            # Normalize embeddings for cosine similarity
            faiss.normalize_L2(embeddings)
            self.index.add(embeddings.astype(np.float32))
            
            self.schema_chunks = chunks
            
            logger.info(
                "Built schema embeddings",
                chunks_count=len(chunks),
                dimension=dimension
            )
    
    def _create_dataset_text(self, dataset: DatasetInfo) -> str:
        """Create searchable text representation of a dataset."""
        parts = [
            f"Table: {dataset.name}",
            f"Description: {dataset.description or 'No description'}",
        ]
        
        # Add column summary
        column_names = [col.name for col in dataset.columns]
        parts.append(f"Columns: {', '.join(column_names)}")
        
        # Add column types summary
        type_counts = {}
        for col in dataset.columns:
            type_counts[col.semantic_type.value] = type_counts.get(col.semantic_type.value, 0) + 1
        
        type_summary = ", ".join(f"{count} {type_name}" for type_name, count in type_counts.items())
        parts.append(f"Column types: {type_summary}")
        
        return "\n".join(parts)
    
    def _create_column_text(self, dataset: DatasetInfo, column: ColumnInfo) -> str:
        """Create searchable text representation of a column."""
        parts = [
            f"Column: {column.name} in table {dataset.name}",
            f"Type: {column.type} ({column.semantic_type.value})",
            f"Description: {column.description or 'No description'}",
        ]
        
        if column.sample_values:
            sample_str = ", ".join(str(v) for v in column.sample_values[:3])
            parts.append(f"Sample values: {sample_str}")
        
        if column.min_value is not None and column.max_value is not None:
            parts.append(f"Range: {column.min_value} to {column.max_value}")
        
        return "\n".join(parts)
    
    async def search_schema(
        self,
        query: str,
        top_k: int = 5,
        dataset_filter: Optional[List[int]] = None
    ) -> List[Dict[str, Any]]:
        """Search schema using semantic similarity."""
        if not self._initialized or not self.index:
            await self.initialize()
        
        with tracer.start_as_current_span("schema_search") as span:
            span.set_attribute("query", query)
            span.set_attribute("top_k", top_k)
            
            # Generate query embedding
            query_embedding = self.embedding_model.encode([query], convert_to_numpy=True)
            faiss.normalize_L2(query_embedding)
            
            # Search FAISS index
            scores, indices = self.index.search(query_embedding.astype(np.float32), top_k * 2)
            
            # Filter and format results
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx >= len(self.schema_chunks):
                    continue
                    
                chunk = self.schema_chunks[idx]
                
                # Apply dataset filter if specified
                if dataset_filter and chunk["dataset_id"] not in dataset_filter:
                    continue
                
                results.append({
                    **chunk,
                    "similarity_score": float(score)
                })
                
                if len(results) >= top_k:
                    break
            
            span.set_attribute("results_count", len(results))
            return results
    
    async def get_dataset_schema(self, dataset_id: int) -> Optional[DatasetInfo]:
        """Get complete schema for a specific dataset."""
        if not self._initialized:
            await self.initialize()
        
        return self.datasets.get(dataset_id)
    
    async def get_dataset_by_name(self, name: str) -> Optional[DatasetInfo]:
        """Get dataset by name (fuzzy matching)."""
        if not self._initialized:
            await self.initialize()
        
        # Exact match first
        for dataset in self.datasets.values():
            if dataset.name.lower() == name.lower():
                return dataset
        
        # Fuzzy match using search
        results = await self.search_schema(f"table {name}", top_k=1)
        if results and results[0]["type"] == "dataset":
            return self.datasets.get(results[0]["dataset_id"])
        
        return None
    
    async def list_datasets(self) -> List[DatasetInfo]:
        """List all available datasets."""
        if not self._initialized:
            await self.initialize()
        
        return list(self.datasets.values())
    
    def get_schema_hash(self, dataset_id: int) -> str:
        """Generate hash for dataset schema (for cache invalidation)."""
        dataset = self.datasets.get(dataset_id)
        if not dataset:
            return ""
        
        # Create hash from dataset structure
        schema_dict = {
            "name": dataset.name,
            "columns": [
                {
                    "name": col.name,
                    "type": col.type,
                    "semantic_type": col.semantic_type.value
                }
                for col in dataset.columns
            ]
        }
        
        schema_str = json.dumps(schema_dict, sort_keys=True)
        return hashlib.md5(schema_str.encode()).hexdigest()
    
    def format_schema_context(
        self,
        dataset: DatasetInfo,
        relevant_columns: Optional[List[str]] = None
    ) -> str:
        """Format dataset schema for LLM context."""
        lines = [
            f"Table: {dataset.name}",
            f"Description: {dataset.description or 'No description available'}",
            "",
            "Columns:"
        ]
        
        for column in dataset.columns:
            if relevant_columns and column.name not in relevant_columns:
                continue
                
            col_line = f"  - {column.name} ({column.type})"
            
            if column.description:
                col_line += f" - {column.description}"
            
            if column.sample_values:
                sample_str = ", ".join(str(v) for v in column.sample_values[:3])
                col_line += f" [samples: {sample_str}]"
            
            lines.append(col_line)
        
        # Add metrics if available
        if dataset.metrics:
            lines.extend(["", "Available Metrics:"])
            for metric in dataset.metrics:
                metric_name = metric.get("metric_name", "unknown")
                expression = metric.get("expression", "")
                lines.append(f"  - {metric_name}: {expression}")
        
        return "\n".join(lines)
    
    async def refresh_dataset(self, dataset_id: int) -> bool:
        """Refresh a specific dataset's schema."""
        try:
            # Clear from cache
            old_hash = self.get_schema_hash(dataset_id)
            if old_hash:
                cache_key = cache_manager.schema_key(dataset_id, old_hash)
                await cache_manager.delete(cache_key)
            
            # Reload datasets
            await self._load_datasets()
            await self._build_embeddings()
            
            logger.info("Refreshed dataset schema", dataset_id=dataset_id)
            return True
            
        except Exception as e:
            logger.error("Failed to refresh dataset", dataset_id=dataset_id, error=str(e))
            return False


# Global schema indexer instance
schema_indexer = SchemaIndexer()


async def get_schema_context(
    dataset_id: int,
    query: str,
    top_k: int = 10
) -> Tuple[DatasetInfo, str]:
    """Get schema context for a specific dataset and query."""
    with tracer.start_as_current_span("get_schema_context") as span:
        span.set_attribute("dataset_id", dataset_id)
        span.set_attribute("query", query)
        
        # Get dataset info
        dataset = await schema_indexer.get_dataset_schema(dataset_id)
        if not dataset:
            raise ValueError(f"Dataset {dataset_id} not found")
        
        # Search for relevant schema elements
        relevant_chunks = await schema_indexer.search_schema(
            query,
            top_k=top_k,
            dataset_filter=[dataset_id]
        )
        
        # Extract relevant column names
        relevant_columns = set()
        for chunk in relevant_chunks:
            if chunk["type"] == "column":
                relevant_columns.add(chunk["column_name"])
        
        # Format context
        context = schema_indexer.format_schema_context(
            dataset,
            relevant_columns=list(relevant_columns) if relevant_columns else None
        )
        
        span.set_attribute("relevant_columns_count", len(relevant_columns))
        return dataset, context


async def find_dataset_by_name(name: str) -> Optional[DatasetInfo]:
    """Find dataset by name with fuzzy matching."""
    return await schema_indexer.get_dataset_by_name(name)