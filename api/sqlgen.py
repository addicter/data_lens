"""SQL generation with prompt templates, few-shot examples, and guardrails."""

import json
import re
from typing import Dict, List, Optional, Any
from opentelemetry import trace
import structlog

from .config import settings
from .llm import generate_sql_with_llm
from .models import ChartType, ColumnType

logger = structlog.get_logger(__name__)
tracer = trace.get_tracer(__name__)


# Few-shot examples for different query patterns
FEW_SHOT_EXAMPLES = {
    "postgresql": """
EXAMPLE 1 - Time series with aggregation:
User: "Monthly revenue for the last 12 months"
Schema: orders table with order_date (timestamp), total_amount (decimal)
Response:
{
    "sql": "SELECT DATE_TRUNC('month', order_date) as month, SUM(total_amount) as revenue FROM orders WHERE order_date >= CURRENT_DATE - INTERVAL '12 months' GROUP BY DATE_TRUNC('month', order_date) ORDER BY month",
    "reasoning": "Aggregated monthly revenue using DATE_TRUNC for grouping, filtered to last 12 months, ordered chronologically",
    "limits_applied": false,
    "chart": {
        "type": "line",
        "fields": {"x": "month", "y": "revenue"},
        "vegaLiteSpec": {
            "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
            "mark": "line",
            "encoding": {
                "x": {"field": "month", "type": "temporal", "title": "Month"},
                "y": {"field": "revenue", "type": "quantitative", "title": "Revenue"}
            }
        }
    }
}

EXAMPLE 2 - Top-N categorical with limit:
User: "Top 10 customers by total orders"
Schema: customers table with customer_name (varchar), orders table with customer_id (int), total_amount (decimal)
Response:
{
    "sql": "SELECT c.customer_name, COUNT(o.id) as order_count, SUM(o.total_amount) as total_spent FROM customers c JOIN orders o ON c.id = o.customer_id GROUP BY c.customer_name ORDER BY order_count DESC LIMIT 10",
    "reasoning": "Joined customers and orders, grouped by customer name, ordered by order count descending, limited to top 10",
    "limits_applied": true,
    "chart": {
        "type": "bar",
        "fields": {"x": "customer_name", "y": "order_count"},
        "vegaLiteSpec": {
            "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
            "mark": "bar",
            "encoding": {
                "x": {"field": "customer_name", "type": "nominal", "title": "Customer"},
                "y": {"field": "order_count", "type": "quantitative", "title": "Order Count"}
            }
        }
    }
}

EXAMPLE 3 - Stacked bar with grouping:
User: "Monthly GMV by region, last 6 months, stacked bar"
Schema: orders table with order_date (timestamp), region (varchar), total_amount (decimal)
Response:
{
    "sql": "SELECT DATE_TRUNC('month', order_date) as month, region, SUM(total_amount) as gmv FROM orders WHERE order_date >= CURRENT_DATE - INTERVAL '6 months' GROUP BY DATE_TRUNC('month', order_date), region ORDER BY month, region",
    "reasoning": "Monthly GMV grouped by region, filtered to last 6 months, ordered by month and region for stacked visualization",
    "limits_applied": false,
    "chart": {
        "type": "stacked_bar",
        "fields": {"x": "month", "y": "gmv", "color": "region"},
        "vegaLiteSpec": {
            "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
            "mark": "bar",
            "encoding": {
                "x": {"field": "month", "type": "temporal", "title": "Month"},
                "y": {"field": "gmv", "type": "quantitative", "title": "GMV"},
                "color": {"field": "region", "type": "nominal", "title": "Region"}
            }
        }
    }
}

EXAMPLE 4 - Window function with moving average:
User: "Weekly active users with 4-week moving average"
Schema: user_activity table with activity_date (date), user_id (int)
Response:
{
    "sql": "SELECT week, active_users, AVG(active_users) OVER (ORDER BY week ROWS BETWEEN 3 PRECEDING AND CURRENT ROW) as moving_avg FROM (SELECT DATE_TRUNC('week', activity_date) as week, COUNT(DISTINCT user_id) as active_users FROM user_activity WHERE activity_date >= CURRENT_DATE - INTERVAL '16 weeks' GROUP BY DATE_TRUNC('week', activity_date)) subq ORDER BY week",
    "reasoning": "Calculated weekly active users with 4-week moving average using window function, filtered to sufficient history for moving average",
    "limits_applied": false,
    "chart": {
        "type": "line",
        "fields": {"x": "week", "y": "active_users"},
        "vegaLiteSpec": {
            "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
            "layer": [
                {
                    "mark": "line",
                    "encoding": {
                        "x": {"field": "week", "type": "temporal", "title": "Week"},
                        "y": {"field": "active_users", "type": "quantitative", "title": "Active Users"}
                    }
                },
                {
                    "mark": {"type": "line", "strokeDash": [5, 5]},
                    "encoding": {
                        "x": {"field": "week", "type": "temporal"},
                        "y": {"field": "moving_avg", "type": "quantitative"}
                    }
                }
            ]
        }
    }
}""",

    "mysql": """
EXAMPLE 1 - Time series (MySQL syntax):
User: "Daily sales for the last 30 days"
Schema: sales table with sale_date (datetime), amount (decimal)
Response:
{
    "sql": "SELECT DATE(sale_date) as day, SUM(amount) as daily_sales FROM sales WHERE sale_date >= DATE_SUB(CURDATE(), INTERVAL 30 DAY) GROUP BY DATE(sale_date) ORDER BY day",
    "reasoning": "Daily sales aggregation using DATE() for grouping, filtered to last 30 days with DATE_SUB",
    "limits_applied": false,
    "chart": {
        "type": "line",
        "fields": {"x": "day", "y": "daily_sales"},
        "vegaLiteSpec": {
            "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
            "mark": "line",
            "encoding": {
                "x": {"field": "day", "type": "temporal", "title": "Day"},
                "y": {"field": "daily_sales", "type": "quantitative", "title": "Daily Sales"}
            }
        }
    }
}""",

    "bigquery": """
EXAMPLE 1 - Time series (BigQuery syntax):
User: "Weekly user signups for the last quarter"
Schema: users table with created_at (timestamp), id (int64)
Response:
{
    "sql": "SELECT DATE_TRUNC(DATE(created_at), WEEK) as week, COUNT(*) as signups FROM users WHERE created_at >= DATE_SUB(CURRENT_DATE(), INTERVAL 3 MONTH) GROUP BY DATE_TRUNC(DATE(created_at), WEEK) ORDER BY week",
    "reasoning": "Weekly signup counts using DATE_TRUNC with WEEK, filtered to last quarter",
    "limits_applied": false,
    "chart": {
        "type": "bar",
        "fields": {"x": "week", "y": "signups"},
        "vegaLiteSpec": {
            "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
            "mark": "bar",
            "encoding": {
                "x": {"field": "week", "type": "temporal", "title": "Week"},
                "y": {"field": "signups", "type": "quantitative", "title": "Signups"}
            }
        }
    }
}"""
}


def get_system_prompt(dialect: str, schema_context: str) -> str:
    """Generate system prompt for SQL generation."""
    
    examples = FEW_SHOT_EXAMPLES.get(dialect, FEW_SHOT_EXAMPLES["postgresql"])
    
    return f"""You are an expert SQL analyst. Generate safe, efficient SQL queries for {dialect} dialect.

CRITICAL RULES:
1. Use ONLY the provided schema - never guess table/column names
2. Always include LIMIT clause (max {settings.max_rows}) unless using aggregation that reduces rows
3. READ-ONLY queries only - absolutely no INSERT/UPDATE/DELETE/CREATE/DROP/ALTER/TRUNCATE
4. Return valid JSON with exact structure shown in examples
5. Prefer aggregations at source when possible
6. Apply appropriate time filters and date granularities
7. Use proper timezone handling (default Asia/Kolkata)
8. When user mentions "last X months/days/weeks", use appropriate date functions
9. For "top N" requests, always use LIMIT N
10. For percentage calculations, use appropriate CASE/SUM patterns
11. For moving averages, use window functions
12. Always order results logically (time series by date, top-N by metric DESC)

SCHEMA CONTEXT:
{schema_context}

DIALECT-SPECIFIC PATTERNS:
{_get_dialect_patterns(dialect)}

FEW-SHOT EXAMPLES:
{examples}

RESPONSE FORMAT:
Return JSON in this exact format:
{{
    "sql": "SELECT ... FROM ... WHERE ... [LIMIT {settings.max_rows}]",
    "reasoning": "Detailed explanation of the query logic and choices made",
    "limits_applied": true/false,
    "chart": {{
        "type": "line|bar|stacked_bar|grouped_bar|pie|scatter|area|histogram",
        "fields": {{"x": "column_name", "y": "column_name", "color": "optional_column"}},
        "vegaLiteSpec": {{
            "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
            "mark": "...",
            "encoding": {{...}}
        }}
    }}
}}"""


def _get_dialect_patterns(dialect: str) -> str:
    """Get dialect-specific SQL patterns and functions."""
    patterns = {
        "postgresql": """
- Date functions: DATE_TRUNC('month', date_col), CURRENT_DATE, INTERVAL '30 days'
- String functions: LOWER(), UPPER(), CONCAT()
- Window functions: ROW_NUMBER() OVER, LAG(), LEAD()
- Aggregations: COUNT(DISTINCT col), PERCENTILE_CONT(0.5)""",
        
        "mysql": """
- Date functions: DATE(datetime_col), DATE_SUB(CURDATE(), INTERVAL 30 DAY)
- String functions: LOWER(), UPPER(), CONCAT()
- Window functions: ROW_NUMBER() OVER, LAG(), LEAD()
- Aggregations: COUNT(DISTINCT col)""",
        
        "bigquery": """
- Date functions: DATE_TRUNC(DATE(timestamp_col), WEEK), DATE_SUB(CURRENT_DATE(), INTERVAL 3 MONTH)
- String functions: LOWER(), UPPER(), CONCAT()
- Window functions: ROW_NUMBER() OVER, LAG(), LEAD()
- Aggregations: COUNT(DISTINCT col), APPROX_QUANTILES(col, 100)[OFFSET(50)]""",
        
        "snowflake": """
- Date functions: DATE_TRUNC('month', date_col), CURRENT_DATE(), DATEADD(day, -30, CURRENT_DATE())
- String functions: LOWER(), UPPER(), CONCAT()
- Window functions: ROW_NUMBER() OVER, LAG(), LEAD()
- Aggregations: COUNT(DISTINCT col), MEDIAN()"""
    }
    
    return patterns.get(dialect, patterns["postgresql"])


async def generate_sql(
    prompt: str,
    dataset_id: int,
    schema_context: str,
    dialect: str = None
) -> Dict[str, Any]:
    """Generate SQL from natural language prompt."""
    
    if dialect is None:
        dialect = settings.default_dialect
    
    with tracer.start_as_current_span("generate_sql") as span:
        span.set_attribute("prompt", prompt)
        span.set_attribute("dataset_id", dataset_id)
        span.set_attribute("dialect", dialect)
        
        try:
            # Get few-shot examples for the dialect
            few_shot_examples = FEW_SHOT_EXAMPLES.get(dialect, FEW_SHOT_EXAMPLES["postgresql"])
            
            # Generate SQL using LLM
            response = await generate_sql_with_llm(
                prompt=prompt,
                schema_context=schema_context,
                few_shot_examples=few_shot_examples,
                dialect=dialect
            )
            
            # Parse the response
            content = response.get("content", "")
            
            try:
                # Extract JSON from response
                json_match = re.search(r'\{.*\}', content, re.DOTALL)
                if json_match:
                    result = json.loads(json_match.group())
                else:
                    raise ValueError("No JSON found in response")
                
                # Validate required fields
                required_fields = ["sql", "reasoning", "limits_applied", "chart"]
                for field in required_fields:
                    if field not in result:
                        raise ValueError(f"Missing required field: {field}")
                
                span.set_attribute("sql_generated", True)
                span.set_attribute("chart_type", result["chart"].get("type", "unknown"))
                
                return result
                
            except (json.JSONDecodeError, ValueError) as e:
                logger.error("Failed to parse LLM response", error=str(e), content=content)
                
                # Fallback: try to extract SQL from response
                sql_match = re.search(r'SELECT.*?(?:LIMIT \d+)?', content, re.DOTALL | re.IGNORECASE)
                if sql_match:
                    fallback_sql = sql_match.group().strip()
                    return {
                        "sql": fallback_sql,
                        "reasoning": "Extracted SQL from partial response",
                        "limits_applied": "LIMIT" in fallback_sql.upper(),
                        "chart": {
                            "type": "bar",
                            "fields": {},
                            "vegaLiteSpec": _create_fallback_chart_spec()
                        }
                    }
                
                raise ValueError(f"Unable to parse LLM response: {e}")
                
        except Exception as e:
            span.record_exception(e)
            logger.error("SQL generation failed", error=str(e))
            raise


def _create_fallback_chart_spec() -> Dict[str, Any]:
    """Create a basic fallback chart specification."""
    return {
        "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
        "mark": "bar",
        "encoding": {
            "x": {"field": "x", "type": "nominal"},
            "y": {"field": "y", "type": "quantitative"}
        }
    }


def infer_chart_type_from_prompt(prompt: str, columns: List[str]) -> ChartType:
    """Infer chart type from user prompt and available columns."""
    prompt_lower = prompt.lower()
    
    # Explicit chart type mentions
    if any(word in prompt_lower for word in ["line", "trend", "over time", "time series"]):
        return ChartType.LINE
    elif any(word in prompt_lower for word in ["stacked bar", "stacked"]):
        return ChartType.STACKED_BAR
    elif any(word in prompt_lower for word in ["grouped bar", "grouped"]):
        return ChartType.GROUPED_BAR
    elif any(word in prompt_lower for word in ["pie", "proportion", "percentage breakdown"]):
        return ChartType.PIE
    elif any(word in prompt_lower for word in ["scatter", "correlation", "relationship"]):
        return ChartType.SCATTER
    elif any(word in prompt_lower for word in ["area", "filled"]):
        return ChartType.AREA
    elif any(word in prompt_lower for word in ["histogram", "distribution"]):
        return ChartType.HISTOGRAM
    elif any(word in prompt_lower for word in ["box", "quartile", "outlier"]):
        return ChartType.BOX
    elif any(word in prompt_lower for word in ["heatmap", "correlation matrix"]):
        return ChartType.HEATMAP
    elif any(word in prompt_lower for word in ["map", "geographic", "choropleth"]):
        return ChartType.CHOROPLETH
    
    # Infer from data patterns
    has_time_column = any("date" in col.lower() or "time" in col.lower() for col in columns)
    if has_time_column and any(word in prompt_lower for word in ["monthly", "daily", "weekly", "quarterly"]):
        return ChartType.LINE
    
    # Default patterns
    if any(word in prompt_lower for word in ["top", "bottom", "highest", "lowest", "rank"]):
        return ChartType.BAR
    elif len(columns) >= 3:
        return ChartType.STACKED_BAR
    else:
        return ChartType.BAR


def add_safety_limits(sql: str, max_rows: int = None) -> tuple[str, bool]:
    """Add LIMIT clause to SQL if not present and not using aggregation."""
    if max_rows is None:
        max_rows = settings.max_rows
    
    sql_upper = sql.upper().strip()
    
    # Check if already has LIMIT
    if "LIMIT" in sql_upper:
        return sql, True
    
    # Check if using aggregation (likely reduces rows significantly)
    aggregation_functions = [
        "COUNT(", "SUM(", "AVG(", "MIN(", "MAX(", "STDDEV(",
        "GROUP BY", "HAVING"
    ]
    
    has_aggregation = any(func in sql_upper for func in aggregation_functions)
    
    if has_aggregation:
        # Aggregation likely reduces rows, but add a conservative limit
        return f"{sql.rstrip(';')} LIMIT {max_rows * 2}", True
    else:
        # No aggregation, definitely need limit
        return f"{sql.rstrip(';')} LIMIT {max_rows}", True


def extract_time_filters(prompt: str) -> Dict[str, Any]:
    """Extract time-related filters from the prompt."""
    filters = {}
    prompt_lower = prompt.lower()
    
    # Time periods
    if "last" in prompt_lower:
        if "month" in prompt_lower:
            if "12 months" in prompt_lower or "year" in prompt_lower:
                filters["period"] = "12 months"
            elif "6 months" in prompt_lower:
                filters["period"] = "6 months"
            elif "3 months" in prompt_lower or "quarter" in prompt_lower:
                filters["period"] = "3 months"
            else:
                filters["period"] = "1 month"
        elif "week" in prompt_lower:
            if "4 weeks" in prompt_lower:
                filters["period"] = "4 weeks"
            else:
                filters["period"] = "1 week"
        elif "day" in prompt_lower:
            if "30 days" in prompt_lower:
                filters["period"] = "30 days"
            elif "7 days" in prompt_lower:
                filters["period"] = "7 days"
            else:
                filters["period"] = "1 day"
    
    # Granularity
    if any(word in prompt_lower for word in ["daily", "day by day"]):
        filters["granularity"] = "day"
    elif any(word in prompt_lower for word in ["weekly", "week by week"]):
        filters["granularity"] = "week"
    elif any(word in prompt_lower for word in ["monthly", "month by month"]):
        filters["granularity"] = "month"
    elif any(word in prompt_lower for word in ["quarterly", "quarter by quarter"]):
        filters["granularity"] = "quarter"
    elif any(word in prompt_lower for word in ["yearly", "year by year"]):
        filters["granularity"] = "year"
    
    return filters


def suggest_column_mappings(
    prompt: str,
    columns: List[str],
    column_types: Dict[str, ColumnType]
) -> Dict[str, str]:
    """Suggest appropriate column mappings for chart fields."""
    mappings = {}
    
    # Find time column for x-axis
    time_columns = [col for col, type_ in column_types.items() if type_ == ColumnType.TEMPORAL]
    if time_columns:
        mappings["x"] = time_columns[0]
    
    # Find numeric columns for y-axis
    numeric_columns = [col for col, type_ in column_types.items() if type_ == ColumnType.NUMERIC]
    if numeric_columns:
        # Prefer columns mentioned in prompt
        prompt_lower = prompt.lower()
        for col in numeric_columns:
            if col.lower() in prompt_lower:
                mappings["y"] = col
                break
        else:
            mappings["y"] = numeric_columns[0]
    
    # Find categorical columns for color/grouping
    categorical_columns = [col for col, type_ in column_types.items() if type_ == ColumnType.CATEGORICAL]
    if categorical_columns and len(categorical_columns) <= 10:  # Avoid too many categories
        mappings["color"] = categorical_columns[0]
    
    return mappings


async def refine_sql_query(
    original_sql: str,
    refinement: str,
    schema_context: str,
    dialect: str = None
) -> Dict[str, Any]:
    """Refine an existing SQL query based on user feedback."""
    if dialect is None:
        dialect = settings.default_dialect
    
    with tracer.start_as_current_span("refine_sql") as span:
        span.set_attribute("refinement", refinement)
        span.set_attribute("dialect", dialect)
        
        system_prompt = f"""You are a SQL expert. Modify the given SQL query based on the user's refinement request.

RULES:
1. Only modify WHERE, GROUP BY, ORDER BY, HAVING, or LIMIT clauses unless explicitly asked to change SELECT
2. Maintain all safety constraints (READ-ONLY, proper limits)
3. Use {dialect} dialect syntax
4. Keep the core logic intact unless specifically asked to change it

SCHEMA CONTEXT:
{schema_context}

Return JSON in this exact format:
{{
    "sql": "modified SQL query",
    "reasoning": "explanation of changes made",
    "changes": ["list of specific changes made"],
    "limits_applied": true/false
}}"""

        from .llm import llm_manager
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Original SQL:\n{original_sql}\n\nRefinement request: {refinement}"}
        ]
        
        response = await llm_manager.generate_with_retry(
            messages=messages,
            max_tokens=1500,
            temperature=0.1
        )
        
        content = response.get("content", "")
        
        try:
            json_match = re.search(r'\{.*\}', content, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                span.set_attribute("refinement_successful", True)
                return result
            else:
                raise ValueError("No JSON found in refinement response")
                
        except (json.JSONDecodeError, ValueError) as e:
            logger.error("Failed to parse refinement response", error=str(e))
            span.record_exception(e)
            raise


def extract_query_intent(prompt: str) -> Dict[str, Any]:
    """Extract intent and requirements from natural language prompt."""
    intent = {
        "aggregation_type": None,
        "time_dimension": None,
        "grouping_dimensions": [],
        "filters": [],
        "ordering": None,
        "chart_preference": None
    }
    
    prompt_lower = prompt.lower()
    
    # Aggregation patterns
    if any(word in prompt_lower for word in ["sum", "total", "revenue", "sales", "amount"]):
        intent["aggregation_type"] = "sum"
    elif any(word in prompt_lower for word in ["count", "number of", "how many"]):
        intent["aggregation_type"] = "count"
    elif any(word in prompt_lower for word in ["average", "avg", "mean"]):
        intent["aggregation_type"] = "avg"
    elif any(word in prompt_lower for word in ["max", "maximum", "highest", "peak"]):
        intent["aggregation_type"] = "max"
    elif any(word in prompt_lower for word in ["min", "minimum", "lowest"]):
        intent["aggregation_type"] = "min"
    
    # Time dimensions
    if any(word in prompt_lower for word in ["daily", "day by day", "per day"]):
        intent["time_dimension"] = "day"
    elif any(word in prompt_lower for word in ["weekly", "week by week", "per week"]):
        intent["time_dimension"] = "week"
    elif any(word in prompt_lower for word in ["monthly", "month by month", "per month"]):
        intent["time_dimension"] = "month"
    elif any(word in prompt_lower for word in ["quarterly", "quarter by quarter", "per quarter"]):
        intent["time_dimension"] = "quarter"
    elif any(word in prompt_lower for word in ["yearly", "year by year", "per year"]):
        intent["time_dimension"] = "year"
    
    # Grouping dimensions
    if "by region" in prompt_lower:
        intent["grouping_dimensions"].append("region")
    if "by category" in prompt_lower:
        intent["grouping_dimensions"].append("category")
    if "by type" in prompt_lower:
        intent["grouping_dimensions"].append("type")
    if "by status" in prompt_lower:
        intent["grouping_dimensions"].append("status")
    
    # Ordering
    if any(word in prompt_lower for word in ["top", "highest", "largest"]):
        intent["ordering"] = "desc"
    elif any(word in prompt_lower for word in ["bottom", "lowest", "smallest"]):
        intent["ordering"] = "asc"
    
    # Chart preferences
    if "bar" in prompt_lower:
        if "stacked" in prompt_lower:
            intent["chart_preference"] = "stacked_bar"
        elif "grouped" in prompt_lower:
            intent["chart_preference"] = "grouped_bar"
        else:
            intent["chart_preference"] = "bar"
    elif "line" in prompt_lower:
        intent["chart_preference"] = "line"
    elif "pie" in prompt_lower:
        intent["chart_preference"] = "pie"
    elif "scatter" in prompt_lower:
        intent["chart_preference"] = "scatter"
    
    return intent