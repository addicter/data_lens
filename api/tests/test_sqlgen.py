"""Tests for SQL generation functionality."""

import pytest
from unittest.mock import Mock, patch, AsyncMock

from api.sqlgen import (
    generate_sql, extract_query_intent, extract_time_filters,
    suggest_column_mappings, infer_chart_type_from_prompt,
    add_safety_limits, FEW_SHOT_EXAMPLES
)
from api.models import ChartType, ColumnType


class TestQueryIntentExtraction:
    """Test query intent extraction from prompts."""
    
    def test_aggregation_intent(self):
        """Test aggregation type detection."""
        test_cases = [
            ("total revenue", "sum"),
            ("count of orders", "count"),
            ("average order value", "avg"),
            ("maximum sales", "max"),
            ("minimum price", "min"),
        ]
        
        for prompt, expected_agg in test_cases:
            intent = extract_query_intent(prompt)
            assert intent["aggregation_type"] == expected_agg
    
    def test_time_dimension_intent(self):
        """Test time dimension detection."""
        test_cases = [
            ("daily sales", "day"),
            ("weekly revenue", "week"),
            ("monthly trends", "month"),
            ("quarterly growth", "quarter"),
            ("yearly summary", "year"),
        ]
        
        for prompt, expected_dim in test_cases:
            intent = extract_query_intent(prompt)
            assert intent["time_dimension"] == expected_dim
    
    def test_grouping_dimensions(self):
        """Test grouping dimension detection."""
        prompt = "sales by region and category"
        intent = extract_query_intent(prompt)
        
        assert "region" in intent["grouping_dimensions"]
        # Note: "category" detection would need more sophisticated NLP
    
    def test_ordering_intent(self):
        """Test ordering detection."""
        test_cases = [
            ("top 10 customers", "desc"),
            ("highest revenue", "desc"),
            ("bottom performers", "asc"),
            ("lowest sales", "asc"),
        ]
        
        for prompt, expected_order in test_cases:
            intent = extract_query_intent(prompt)
            assert intent["ordering"] == expected_order
    
    def test_chart_preference_intent(self):
        """Test chart type preference detection."""
        test_cases = [
            ("show as bar chart", "bar"),
            ("stacked bar visualization", "stacked_bar"),
            ("line chart over time", "line"),
            ("pie chart breakdown", "pie"),
            ("scatter plot analysis", "scatter"),
        ]
        
        for prompt, expected_chart in test_cases:
            intent = extract_query_intent(prompt)
            assert intent["chart_preference"] == expected_chart


class TestTimeFilterExtraction:
    """Test time filter extraction from prompts."""
    
    def test_period_extraction(self):
        """Test time period extraction."""
        test_cases = [
            ("last 12 months", "12 months"),
            ("last 6 months", "6 months"),
            ("last quarter", "3 months"),
            ("last 30 days", "30 days"),
            ("last 4 weeks", "4 weeks"),
        ]
        
        for prompt, expected_period in test_cases:
            filters = extract_time_filters(prompt)
            assert filters.get("period") == expected_period
    
    def test_granularity_extraction(self):
        """Test time granularity extraction."""
        test_cases = [
            ("daily sales", "day"),
            ("weekly trends", "week"),
            ("monthly revenue", "month"),
            ("quarterly growth", "quarter"),
            ("yearly summary", "year"),
        ]
        
        for prompt, expected_granularity in test_cases:
            filters = extract_time_filters(prompt)
            assert filters.get("granularity") == expected_granularity


class TestColumnMappings:
    """Test column mapping suggestions."""
    
    def test_time_series_mappings(self):
        """Test mappings for time series data."""
        columns = ["order_date", "revenue", "region"]
        column_types = {
            "order_date": ColumnType.TEMPORAL,
            "revenue": ColumnType.NUMERIC,
            "region": ColumnType.CATEGORICAL
        }
        prompt = "revenue by date"
        
        mappings = suggest_column_mappings(prompt, columns, column_types)
        
        assert mappings["x"] == "order_date"
        assert mappings["y"] == "revenue"
    
    def test_categorical_mappings(self):
        """Test mappings for categorical data."""
        columns = ["category", "sales", "region"]
        column_types = {
            "category": ColumnType.CATEGORICAL,
            "sales": ColumnType.NUMERIC,
            "region": ColumnType.CATEGORICAL
        }
        prompt = "sales by category"
        
        mappings = suggest_column_mappings(prompt, columns, column_types)
        
        assert mappings["y"] == "sales"
        assert mappings.get("color") in ["category", "region"]


class TestChartTypeInference:
    """Test chart type inference from prompts."""
    
    def test_explicit_chart_types(self):
        """Test explicit chart type mentions."""
        test_cases = [
            ("show as line chart", ChartType.LINE),
            ("create a bar chart", ChartType.BAR),
            ("stacked bar visualization", ChartType.STACKED_BAR),
            ("pie chart breakdown", ChartType.PIE),
            ("scatter plot analysis", ChartType.SCATTER),
            ("area chart filled", ChartType.AREA),
            ("histogram distribution", ChartType.HISTOGRAM),
        ]
        
        for prompt, expected_type in test_cases:
            chart_type = infer_chart_type_from_prompt(prompt, [])
            assert chart_type == expected_type
    
    def test_time_series_inference(self):
        """Test time series chart inference."""
        columns = ["order_date", "revenue"]
        prompt = "monthly revenue trends"
        
        chart_type = infer_chart_type_from_prompt(prompt, columns)
        assert chart_type == ChartType.LINE
    
    def test_top_n_inference(self):
        """Test top-N chart inference."""
        columns = ["customer", "orders"]
        prompt = "top 10 customers by orders"
        
        chart_type = infer_chart_type_from_prompt(prompt, columns)
        assert chart_type == ChartType.BAR


class TestSafetyLimits:
    """Test safety limit injection."""
    
    def test_add_limit_to_unlimited_query(self):
        """Test adding LIMIT to queries without limits."""
        sql = "SELECT * FROM orders"
        enhanced_sql, limits_applied = add_safety_limits(sql, max_rows=1000)
        
        assert "LIMIT 1000" in enhanced_sql.upper()
        assert limits_applied is True
    
    def test_preserve_existing_limit(self):
        """Test preserving existing LIMIT clauses."""
        sql = "SELECT * FROM orders LIMIT 500"
        enhanced_sql, limits_applied = add_safety_limits(sql, max_rows=1000)
        
        assert "LIMIT 500" in enhanced_sql.upper()
        assert limits_applied is True
    
    def test_aggregation_handling(self):
        """Test handling of aggregated queries."""
        sql = "SELECT region, COUNT(*) FROM orders GROUP BY region"
        enhanced_sql, limits_applied = add_safety_limits(sql, max_rows=1000)
        
        # Should add a conservative limit even for aggregation
        assert "LIMIT" in enhanced_sql.upper()
        assert limits_applied is True


class TestDialectSupport:
    """Test SQL dialect support."""
    
    def test_postgresql_examples(self):
        """Test PostgreSQL examples are available."""
        assert "postgresql" in FEW_SHOT_EXAMPLES
        assert "DATE_TRUNC" in FEW_SHOT_EXAMPLES["postgresql"]
        assert "INTERVAL" in FEW_SHOT_EXAMPLES["postgresql"]
    
    def test_mysql_examples(self):
        """Test MySQL examples are available."""
        assert "mysql" in FEW_SHOT_EXAMPLES
        assert "DATE_SUB" in FEW_SHOT_EXAMPLES["mysql"]
        assert "CURDATE" in FEW_SHOT_EXAMPLES["mysql"]
    
    def test_bigquery_examples(self):
        """Test BigQuery examples are available."""
        assert "bigquery" in FEW_SHOT_EXAMPLES
        assert "DATE_TRUNC" in FEW_SHOT_EXAMPLES["bigquery"]


@pytest.mark.asyncio
class TestSQLGeneration:
    """Test the main SQL generation function."""
    
    @patch('api.sqlgen.generate_sql_with_llm')
    async def test_successful_sql_generation(self, mock_llm):
        """Test successful SQL generation."""
        # Mock LLM response
        mock_llm.return_value = {
            "content": """{
                "sql": "SELECT customer_name, COUNT(*) FROM orders GROUP BY customer_name LIMIT 10",
                "reasoning": "Generated query to count orders by customer",
                "limits_applied": true,
                "chart": {
                    "type": "bar",
                    "fields": {"x": "customer_name", "y": "count"},
                    "vegaLiteSpec": {"$schema": "https://vega.github.io/schema/vega-lite/v5.json", "mark": "bar", "encoding": {}}
                }
            }"""
        }
        
        result = await generate_sql(
            prompt="top customers by order count",
            dataset_id=1,
            schema_context="orders table with customer_name, order_date",
            dialect="postgresql"
        )
        
        assert "sql" in result
        assert "reasoning" in result
        assert "chart" in result
        assert result["limits_applied"] is True
    
    @patch('api.sqlgen.generate_sql_with_llm')
    async def test_malformed_llm_response_fallback(self, mock_llm):
        """Test fallback handling for malformed LLM responses."""
        # Mock malformed response
        mock_llm.return_value = {
            "content": "This is not valid JSON SELECT * FROM orders LIMIT 100"
        }
        
        result = await generate_sql(
            prompt="show me orders",
            dataset_id=1,
            schema_context="orders table",
            dialect="postgresql"
        )
        
        # Should extract SQL from response
        assert "SELECT" in result["sql"]
        assert "LIMIT" in result["sql"]
        assert result["reasoning"] == "Extracted SQL from partial response"
    
    @patch('api.sqlgen.generate_sql_with_llm')
    async def test_llm_error_propagation(self, mock_llm):
        """Test that LLM errors are properly propagated."""
        mock_llm.side_effect = Exception("LLM API error")
        
        with pytest.raises(Exception) as exc_info:
            await generate_sql(
                prompt="test query",
                dataset_id=1,
                schema_context="test schema",
                dialect="postgresql"
            )
        
        assert "LLM API error" in str(exc_info.value)


class TestPromptTemplates:
    """Test prompt template generation."""
    
    def test_system_prompt_includes_dialect(self):
        """Test that system prompt includes dialect-specific patterns."""
        from api.sqlgen import get_system_prompt
        
        schema_context = "orders table with id, date, amount"
        prompt = get_system_prompt("postgresql", schema_context)
        
        assert "postgresql" in prompt.lower()
        assert "DATE_TRUNC" in prompt
        assert schema_context in prompt
        assert "CRITICAL RULES" in prompt
    
    def test_few_shot_examples_included(self):
        """Test that few-shot examples are included in prompts."""
        from api.sqlgen import get_system_prompt
        
        schema_context = "test schema"
        prompt = get_system_prompt("postgresql", schema_context)
        
        assert "EXAMPLE 1" in prompt
        assert "Monthly revenue" in prompt
        assert "GROUP BY" in prompt


@pytest.mark.asyncio  
class TestSQLRefinement:
    """Test SQL query refinement functionality."""
    
    @patch('api.llm.llm_manager.generate_with_retry')
    async def test_successful_refinement(self, mock_llm):
        """Test successful SQL refinement."""
        from api.sqlgen import refine_sql_query
        
        # Mock LLM response
        mock_llm.return_value = {
            "content": """{
                "sql": "SELECT customer_name, COUNT(*) FROM orders WHERE order_date >= '2023-01-01' GROUP BY customer_name ORDER BY COUNT(*) DESC LIMIT 5",
                "reasoning": "Added date filter and changed limit to 5",
                "changes": ["Added WHERE clause for date filter", "Changed LIMIT from 10 to 5"]
            }"""
        }
        
        result = await refine_sql_query(
            original_sql="SELECT customer_name, COUNT(*) FROM orders GROUP BY customer_name LIMIT 10",
            refinement="only show data from 2023 and limit to top 5",
            schema_context="orders table",
            dialect="postgresql"
        )
        
        assert "sql" in result
        assert "reasoning" in result
        assert "changes" in result
        assert len(result["changes"]) > 0