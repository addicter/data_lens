"""LLM provider abstraction with support for multiple providers."""

import asyncio
import json
import time
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List
import httpx
import openai
import anthropic
from opentelemetry import trace
import structlog

from .config import settings
from .models import LLMUsage

logger = structlog.get_logger(__name__)
tracer = trace.get_tracer(__name__)


class LLMProvider(ABC):
    """Abstract base class for LLM providers."""
    
    @abstractmethod
    async def generate(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = 2000,
        temperature: float = 0.1,
        tools: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """Generate a response from the LLM."""
        pass
    
    @abstractmethod
    def get_usage_stats(self, response: Dict[str, Any]) -> Optional[LLMUsage]:
        """Extract usage statistics from the response."""
        pass


class OpenAIProvider(LLMProvider):
    """OpenAI GPT provider."""
    
    def __init__(self, api_key: str, model: str = "gpt-4-turbo-preview"):
        self.client = openai.AsyncOpenAI(api_key=api_key)
        self.model = model
    
    async def generate(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = 2000,
        temperature: float = 0.1,
        tools: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """Generate a response using OpenAI API."""
        with tracer.start_as_current_span("openai_generate") as span:
            span.set_attribute("model", self.model)
            span.set_attribute("max_tokens", max_tokens)
            
            try:
                kwargs = {
                    "model": self.model,
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                }
                
                if tools:
                    kwargs["tools"] = tools
                    kwargs["tool_choice"] = "auto"
                
                response = await self.client.chat.completions.create(**kwargs)
                
                result = {
                    "content": response.choices[0].message.content,
                    "tool_calls": getattr(response.choices[0].message, 'tool_calls', None),
                    "usage": response.usage.model_dump() if response.usage else None,
                    "model": response.model,
                    "finish_reason": response.choices[0].finish_reason
                }
                
                span.set_attribute("finish_reason", result["finish_reason"])
                if result["usage"]:
                    span.set_attribute("prompt_tokens", result["usage"]["prompt_tokens"])
                    span.set_attribute("completion_tokens", result["usage"]["completion_tokens"])
                
                return result
                
            except Exception as e:
                span.record_exception(e)
                logger.error("OpenAI API error", error=str(e))
                raise
    
    def get_usage_stats(self, response: Dict[str, Any]) -> Optional[LLMUsage]:
        """Extract usage statistics from OpenAI response."""
        usage = response.get("usage")
        if not usage:
            return None
            
        return LLMUsage(
            provider="openai",
            model=response.get("model", self.model),
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            total_tokens=usage.get("total_tokens", 0),
            cost_estimate=self._estimate_cost(usage)
        )
    
    def _estimate_cost(self, usage: Dict[str, Any]) -> float:
        """Estimate cost based on token usage (rough estimates)."""
        prompt_tokens = usage.get("prompt_tokens", 0)
        completion_tokens = usage.get("completion_tokens", 0)
        
        # GPT-4 Turbo pricing (as of 2024)
        prompt_cost = prompt_tokens * 0.01 / 1000
        completion_cost = completion_tokens * 0.03 / 1000
        
        return prompt_cost + completion_cost


class AnthropicProvider(LLMProvider):
    """Anthropic Claude provider."""
    
    def __init__(self, api_key: str, model: str = "claude-3-sonnet-20240229"):
        self.client = anthropic.AsyncAnthropic(api_key=api_key)
        self.model = model
    
    async def generate(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = 2000,
        temperature: float = 0.1,
        tools: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """Generate a response using Anthropic API."""
        with tracer.start_as_current_span("anthropic_generate") as span:
            span.set_attribute("model", self.model)
            span.set_attribute("max_tokens", max_tokens)
            
            try:
                # Convert messages format for Anthropic
                system_message = None
                anthropic_messages = []
                
                for msg in messages:
                    if msg["role"] == "system":
                        system_message = msg["content"]
                    else:
                        anthropic_messages.append(msg)
                
                kwargs = {
                    "model": self.model,
                    "messages": anthropic_messages,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                }
                
                if system_message:
                    kwargs["system"] = system_message
                
                if tools:
                    kwargs["tools"] = tools
                
                response = await self.client.messages.create(**kwargs)
                
                result = {
                    "content": response.content[0].text if response.content else "",
                    "tool_calls": getattr(response.content[0], 'tool_calls', None) if response.content else None,
                    "usage": response.usage.model_dump() if response.usage else None,
                    "model": response.model,
                    "finish_reason": response.stop_reason
                }
                
                span.set_attribute("finish_reason", result["finish_reason"])
                if result["usage"]:
                    span.set_attribute("input_tokens", result["usage"]["input_tokens"])
                    span.set_attribute("output_tokens", result["usage"]["output_tokens"])
                
                return result
                
            except Exception as e:
                span.record_exception(e)
                logger.error("Anthropic API error", error=str(e))
                raise
    
    def get_usage_stats(self, response: Dict[str, Any]) -> Optional[LLMUsage]:
        """Extract usage statistics from Anthropic response."""
        usage = response.get("usage")
        if not usage:
            return None
            
        return LLMUsage(
            provider="anthropic",
            model=response.get("model", self.model),
            prompt_tokens=usage.get("input_tokens", 0),
            completion_tokens=usage.get("output_tokens", 0),
            total_tokens=usage.get("input_tokens", 0) + usage.get("output_tokens", 0),
            cost_estimate=self._estimate_cost(usage)
        )
    
    def _estimate_cost(self, usage: Dict[str, Any]) -> float:
        """Estimate cost based on token usage."""
        input_tokens = usage.get("input_tokens", 0)
        output_tokens = usage.get("output_tokens", 0)
        
        # Claude 3 Sonnet pricing
        input_cost = input_tokens * 0.003 / 1000
        output_cost = output_tokens * 0.015 / 1000
        
        return input_cost + output_cost


class OllamaProvider(LLMProvider):
    """Local Ollama provider."""
    
    def __init__(self, base_url: str, model: str = "llama2"):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.client = httpx.AsyncClient(timeout=30.0)
    
    async def generate(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = 2000,
        temperature: float = 0.1,
        tools: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """Generate a response using Ollama API."""
        with tracer.start_as_current_span("ollama_generate") as span:
            span.set_attribute("model", self.model)
            span.set_attribute("max_tokens", max_tokens)
            
            try:
                # Convert to Ollama format
                prompt = self._convert_messages_to_prompt(messages)
                
                payload = {
                    "model": self.model,
                    "prompt": prompt,
                    "options": {
                        "num_predict": max_tokens,
                        "temperature": temperature,
                    },
                    "stream": False
                }
                
                response = await self.client.post(
                    f"{self.base_url}/api/generate",
                    json=payload
                )
                response.raise_for_status()
                
                data = response.json()
                
                result = {
                    "content": data.get("response", ""),
                    "tool_calls": None,  # Ollama doesn't support tool calls in this simple format
                    "usage": None,
                    "model": self.model,
                    "finish_reason": "stop" if data.get("done") else "length"
                }
                
                span.set_attribute("finish_reason", result["finish_reason"])
                return result
                
            except Exception as e:
                span.record_exception(e)
                logger.error("Ollama API error", error=str(e))
                raise
    
    def get_usage_stats(self, response: Dict[str, Any]) -> Optional[LLMUsage]:
        """Ollama doesn't provide detailed usage stats."""
        return LLMUsage(
            provider="ollama",
            model=self.model,
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            cost_estimate=0.0
        )
    
    def _convert_messages_to_prompt(self, messages: List[Dict[str, str]]) -> str:
        """Convert OpenAI-style messages to a single prompt."""
        prompt_parts = []
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            
            if role == "system":
                prompt_parts.append(f"System: {content}")
            elif role == "user":
                prompt_parts.append(f"Human: {content}")
            elif role == "assistant":
                prompt_parts.append(f"Assistant: {content}")
        
        prompt_parts.append("Assistant:")
        return "\n\n".join(prompt_parts)


class LLMManager:
    """Manager for LLM providers with retry logic."""
    
    def __init__(self):
        self.provider = self._create_provider()
    
    def _create_provider(self) -> LLMProvider:
        """Create the appropriate LLM provider based on configuration."""
        provider_name = settings.llm_provider.lower()
        
        if provider_name == "openai":
            if not settings.openai_api_key:
                raise ValueError("OpenAI API key not configured")
            return OpenAIProvider(settings.openai_api_key)
        
        elif provider_name == "anthropic":
            if not settings.anthropic_api_key:
                raise ValueError("Anthropic API key not configured")
            return AnthropicProvider(settings.anthropic_api_key)
        
        elif provider_name == "ollama":
            return OllamaProvider(settings.ollama_base_url)
        
        else:
            raise ValueError(f"Unsupported LLM provider: {provider_name}")
    
    async def generate_with_retry(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = 2000,
        temperature: float = 0.1,
        tools: Optional[List[Dict[str, Any]]] = None,
        max_retries: int = 3,
        base_delay: float = 1.0
    ) -> Dict[str, Any]:
        """Generate response with exponential backoff retry logic."""
        with tracer.start_as_current_span("llm_generate_with_retry") as span:
            span.set_attribute("provider", settings.llm_provider)
            span.set_attribute("max_retries", max_retries)
            
            last_exception = None
            
            for attempt in range(max_retries + 1):
                try:
                    start_time = time.time()
                    response = await self.provider.generate(
                        messages=messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        tools=tools
                    )
                    
                    duration_ms = (time.time() - start_time) * 1000
                    span.set_attribute("duration_ms", duration_ms)
                    span.set_attribute("attempt", attempt + 1)
                    
                    logger.info(
                        "LLM generation successful",
                        provider=settings.llm_provider,
                        attempt=attempt + 1,
                        duration_ms=duration_ms
                    )
                    
                    return response
                    
                except Exception as e:
                    last_exception = e
                    
                    if attempt < max_retries:
                        delay = base_delay * (2 ** attempt)
                        logger.warning(
                            "LLM generation failed, retrying",
                            provider=settings.llm_provider,
                            attempt=attempt + 1,
                            error=str(e),
                            retry_delay=delay
                        )
                        await asyncio.sleep(delay)
                    else:
                        logger.error(
                            "LLM generation failed after all retries",
                            provider=settings.llm_provider,
                            attempts=max_retries + 1,
                            error=str(e)
                        )
            
            span.record_exception(last_exception)
            raise last_exception
    
    def get_usage_stats(self, response: Dict[str, Any]) -> Optional[LLMUsage]:
        """Get usage statistics from the last response."""
        return self.provider.get_usage_stats(response)


# Global LLM manager instance
llm_manager = LLMManager()


async def generate_sql_with_llm(
    prompt: str,
    schema_context: str,
    few_shot_examples: str,
    dialect: str = "postgresql"
) -> Dict[str, Any]:
    """Generate SQL using the configured LLM provider."""
    
    system_prompt = f"""You are an expert SQL analyst. Generate safe, efficient SQL queries for {dialect} dialect.

CRITICAL RULES:
1. Use ONLY the provided schema - never guess table/column names
2. Always include LIMIT clause (max {settings.max_rows}) unless using aggregation
3. READ-ONLY queries only - no INSERT/UPDATE/DELETE/CREATE/DROP/ALTER
4. Return valid JSON with exact structure shown in examples
5. Prefer aggregations at source when possible
6. Apply appropriate time filters and date granularities
7. Use proper timezone handling (default Asia/Kolkata)

SCHEMA CONTEXT:
{schema_context}

FEW-SHOT EXAMPLES:
{few_shot_examples}

Return JSON in this exact format:
{{
    "sql": "SELECT ... FROM ... WHERE ... LIMIT {settings.max_rows}",
    "reasoning": "Explanation of the query logic and choices made",
    "limits_applied": true,
    "chart": {{
        "type": "bar|line|pie|scatter|etc",
        "fields": {{"x": "column_name", "y": "column_name", "color": "optional_column"}},
        "vegaLiteSpec": {{...}}
    }}
}}"""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Generate SQL for: {prompt}"}
    ]
    
    response = await llm_manager.generate_with_retry(
        messages=messages,
        max_tokens=2000,
        temperature=0.1
    )
    
    return response


async def explain_sql(sql: str, schema_context: str) -> str:
    """Generate natural language explanation of SQL query."""
    
    system_prompt = """You are a SQL expert. Explain the given SQL query in clear, non-technical language.
Focus on what data is being retrieved, how it's filtered, grouped, and sorted.
Be concise but complete."""
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Explain this SQL query:\n\n{sql}\n\nSchema context:\n{schema_context}"}
    ]
    
    response = await llm_manager.generate_with_retry(
        messages=messages,
        max_tokens=500,
        temperature=0.2
    )
    
    return response.get("content", "Unable to generate explanation.")


async def refine_sql(
    original_sql: str,
    refinement_request: str,
    schema_context: str
) -> Dict[str, Any]:
    """Refine existing SQL based on user feedback."""
    
    system_prompt = f"""You are a SQL expert. Modify the given SQL query based on the user's refinement request.
Only modify WHERE, GROUP BY, ORDER BY, or HAVING clauses unless explicitly asked to change SELECT.
Maintain all safety constraints and limits.

SCHEMA CONTEXT:
{schema_context}

Return JSON in this exact format:
{{
    "sql": "modified SQL query",
    "reasoning": "explanation of changes made",
    "changes": ["list of specific changes made"]
}}"""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Original SQL:\n{original_sql}\n\nRefinement request: {refinement_request}"}
    ]
    
    response = await llm_manager.generate_with_retry(
        messages=messages,
        max_tokens=1500,
        temperature=0.1
    )
    
    return response