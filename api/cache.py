"""Redis caching layer for the visualization system."""

import asyncio
import hashlib
import json
import pickle
from typing import Any, Optional, Dict
import redis.asyncio as redis
from opentelemetry import trace
import structlog

from .config import settings

logger = structlog.get_logger(__name__)
tracer = trace.get_tracer(__name__)


class CacheManager:
    """Redis cache manager with normalized keys and TTL management."""
    
    def __init__(self):
        self.redis_client: Optional[redis.Redis] = None
        self._connected = False
    
    async def connect(self) -> None:
        """Connect to Redis."""
        if self._connected:
            return
            
        try:
            self.redis_client = redis.from_url(
                settings.redis_url,
                encoding="utf-8",
                decode_responses=False  # We'll handle encoding ourselves
            )
            
            # Test connection
            await self.redis_client.ping()
            self._connected = True
            logger.info("Connected to Redis", url=settings.redis_url)
            
        except Exception as e:
            logger.error("Failed to connect to Redis", error=str(e))
            self.redis_client = None
            self._connected = False
    
    async def disconnect(self) -> None:
        """Disconnect from Redis."""
        if self.redis_client:
            await self.redis_client.close()
            self._connected = False
    
    def _make_key(self, prefix: str, **kwargs) -> str:
        """Create a normalized cache key."""
        # Sort kwargs for consistent hashing
        sorted_items = sorted(kwargs.items())
        key_data = f"{prefix}:" + ":".join(f"{k}={v}" for k, v in sorted_items)
        
        # Hash if too long
        if len(key_data) > 200:
            hash_suffix = hashlib.md5(key_data.encode()).hexdigest()[:12]
            key_data = f"{prefix}:hash:{hash_suffix}"
        
        return key_data
    
    async def get(self, key: str, default: Any = None) -> Any:
        """Get value from cache."""
        if not self._connected or not self.redis_client:
            return default
            
        with tracer.start_as_current_span("cache_get") as span:
            span.set_attribute("cache_key", key)
            
            try:
                value = await self.redis_client.get(key)
                if value is None:
                    span.set_attribute("cache_hit", False)
                    return default
                
                span.set_attribute("cache_hit", True)
                return pickle.loads(value)
                
            except Exception as e:
                logger.warning("Cache get error", key=key, error=str(e))
                span.record_exception(e)
                return default
    
    async def set(
        self,
        key: str,
        value: Any,
        ttl: int = 3600
    ) -> bool:
        """Set value in cache with TTL."""
        if not self._connected or not self.redis_client:
            return False
            
        with tracer.start_as_current_span("cache_set") as span:
            span.set_attribute("cache_key", key)
            span.set_attribute("ttl", ttl)
            
            try:
                serialized = pickle.dumps(value)
                await self.redis_client.setex(key, ttl, serialized)
                span.set_attribute("success", True)
                return True
                
            except Exception as e:
                logger.warning("Cache set error", key=key, error=str(e))
                span.record_exception(e)
                span.set_attribute("success", False)
                return False
    
    async def delete(self, key: str) -> bool:
        """Delete key from cache."""
        if not self._connected or not self.redis_client:
            return False
            
        try:
            result = await self.redis_client.delete(key)
            return result > 0
        except Exception as e:
            logger.warning("Cache delete error", key=key, error=str(e))
            return False
    
    async def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        if not self._connected or not self.redis_client:
            return {"connected": False}
            
        try:
            info = await self.redis_client.info("stats")
            return {
                "connected": True,
                "hits": info.get("keyspace_hits", 0),
                "misses": info.get("keyspace_misses", 0),
                "hit_rate": info.get("keyspace_hits", 0) / max(info.get("keyspace_hits", 0) + info.get("keyspace_misses", 0), 1),
                "total_keys": await self.redis_client.dbsize(),
                "memory_usage": info.get("used_memory_human", "unknown")
            }
        except Exception as e:
            logger.warning("Failed to get cache stats", error=str(e))
            return {"connected": False, "error": str(e)}
    
    # Specific cache key generators
    def schema_key(self, dataset_id: int, schema_hash: str) -> str:
        """Generate cache key for schema data."""
        return self._make_key("schema", dataset_id=dataset_id, hash=schema_hash)
    
    def sql_key(
        self,
        prompt: str,
        dataset_id: int,
        schema_hash: str,
        provider: str
    ) -> str:
        """Generate cache key for SQL generation."""
        prompt_hash = hashlib.md5(prompt.encode()).hexdigest()[:12]
        return self._make_key(
            "sql",
            prompt_hash=prompt_hash,
            dataset_id=dataset_id,
            schema_hash=schema_hash,
            provider=provider
        )
    
    def chart_key(self, sql_hash: str, data_shape_hash: str) -> str:
        """Generate cache key for chart suggestions."""
        return self._make_key("chart", sql_hash=sql_hash, data_shape_hash=data_shape_hash)
    
    def superset_datasets_key(self) -> str:
        """Generate cache key for Superset datasets list."""
        return "superset:datasets:list"


# Global cache manager instance
cache_manager = CacheManager()


async def get_or_set_cache(
    key: str,
    factory_func,
    ttl: int = 3600,
    *args,
    **kwargs
) -> tuple[Any, bool]:
    """Get from cache or compute and set if not found."""
    
    # Try to get from cache first
    cached_value = await cache_manager.get(key)
    if cached_value is not None:
        return cached_value, True
    
    # Compute value
    with tracer.start_as_current_span("cache_factory_compute"):
        value = await factory_func(*args, **kwargs) if asyncio.iscoroutinefunction(factory_func) else factory_func(*args, **kwargs)
    
    # Set in cache
    await cache_manager.set(key, value, ttl)
    
    return value, False