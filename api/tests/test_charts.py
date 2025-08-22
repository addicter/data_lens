"""Tests for chart generation functionality."""

import pytest
import pandas as pd
from unittest.mock import Mock, patch

from api.charts import ChartGenerator, generate_chart_suggestion
from api.models import ChartType, ColumnType, ChartSuggestion


@pytest.fixture
def chart_generator():
    """Create chart generator instance."""
    return ChartGenerator()


@pytest.fixture
def sample_time_series_data():
    """Create sample time series data."""
    return [
        {"month": "2023-01", "revenue": 10000, "region": "North"},
        {"month": "2023-02", "revenue": 12000, "region": "North"},
        {"month": "2023-03", "revenue": 11000, "region": "North"},
        {"month": "2023-01", "revenue": 8000, "region": "South"},
        {"month": "2023-02", "revenue": 9000, "region": "South"},
        {"month": "2023-03", "revenue": 9500, "region": "South"},
    ]


@pytest.fixture
def sample_categorical_data():
    """Create sample categorical data."""
    return [
        {"category": "Electronics", "sales": 50000},
        {"category": "Clothing", "sales": 30000},
        {"category": "Books", "sales": 15000},
        {"category": "Sports", "sales": 25000},
    ]


@pytest.fixture
def sample_column_types():
    """Create sample column type mappings."""
    return {
        "month": ColumnType.TEMPORAL,
        "revenue": ColumnType.NUMERIC,
        "region": ColumnType.CATEGORICAL,
        "category": ColumnType.CATEGORICAL,
        "sales": ColumnType.NUMERIC,
    }


class TestChartTypeInference:
    """Test chart type inference logic."""
    
    def test_explicit_line_chart_request(self, chart_generator, sample_time_series_data, sample_column_types):
        """Test explicit line chart request."""
        prompt = "Show me revenue trends over time as a line chart"
        
        df = pd.DataFrame(sample_time_series_data)
        analysis = chart_generator._analyze_data_shape(df, sample_column_types)
        
        chart_type = chart_generator._infer_chart_type(prompt, analysis, sample_column_types)
        assert chart_type == ChartType.LINE
    
    def test_explicit_stacked_bar_request(self, chart_generator, sample_time_series_data, sample_column_types):
        """Test explicit stacked bar chart request."""
        prompt = "Monthly revenue by region as stacked bar chart"
        
        df = pd.DataFrame(sample_time_series_data)
        analysis = chart_generator._analyze_data_shape(df, sample_column_types)
        
        chart_type = chart_generator._infer_chart_type(prompt, analysis, sample_column_types)
        assert chart_type == ChartType.STACKED_BAR
    
    def test_time_series_inference(self, chart_generator, sample_time_series_data, sample_column_types):
        """Test automatic time series chart inference."""
        prompt = "Revenue over time"
        
        df = pd.DataFrame(sample_time_series_data)
        analysis = chart_generator._analyze_data_shape(df, sample_column_types)
        
        chart_type = chart_generator._infer_chart_type(prompt, analysis, sample_column_types)
        assert chart_type == ChartType.LINE
    
    def test_categorical_bar_inference(self, chart_generator, sample_categorical_data, sample_column_types):
        """Test categorical data bar chart inference."""
        prompt = "Sales by category"
        
        df = pd.DataFrame(sample_categorical_data)
        analysis = chart_generator._analyze_data_shape(df, sample_column_types)
        
        chart_type = chart_generator._infer_chart_type(prompt, analysis, sample_column_types)
        assert chart_type == ChartType.BAR
    
    def test_pie_chart_inference(self, chart_generator, sample_categorical_data, sample_column_types):
        """Test pie chart inference for proportional data."""
        prompt = "Sales breakdown by category as pie chart"
        
        df = pd.DataFrame(sample_categorical_data)
        analysis = chart_generator._analyze_data_shape(df, sample_column_types)
        
        chart_type = chart_generator._infer_chart_type(prompt, analysis, sample_column_types)
        assert chart_type == ChartType.PIE


class TestDataShapeAnalysis:
    """Test data shape analysis functionality."""
    
    def test_time_series_detection(self, chart_generator, sample_time_series_data, sample_column_types):
        """Test time series pattern detection."""
        df = pd.DataFrame(sample_time_series_data)
        analysis = chart_generator._analyze_data_shape(df, sample_column_types)
        
        assert analysis["is_time_series"] is True
        assert analysis["time_column"] == "month"
        assert "month" in analysis["temporal_columns"]
        assert "revenue" in analysis["numeric_columns"]
        assert "region" in analysis["categorical_columns"]
    
    def test_categorical_analysis(self, chart_generator, sample_categorical_data, sample_column_types):
        """Test categorical data analysis."""
        df = pd.DataFrame(sample_categorical_data)
        analysis = chart_generator._analyze_data_shape(df, sample_column_types)
        
        assert analysis["is_time_series"] is False
        assert "category" in analysis["categorical_columns"]
        assert "sales" in analysis["numeric_columns"]
        assert len(analysis["temporal_columns"]) == 0


class TestFieldMappings:
    """Test field mapping generation."""
    
    def test_time_series_mappings(self, chart_generator, sample_time_series_data, sample_column_types):
        """Test field mappings for time series data."""
        df = pd.DataFrame(sample_time_series_data)
        analysis = chart_generator._analyze_data_shape(df, sample_column_types)
        
        mappings = chart_generator._generate_field_mappings(analysis, ChartType.LINE)
        
        assert mappings["x"] == "month"
        assert mappings["y"] == "revenue"
    
    def test_stacked_bar_mappings(self, chart_generator, sample_time_series_data, sample_column_types):
        """Test field mappings for stacked bar chart."""
        df = pd.DataFrame(sample_time_series_data)
        analysis = chart_generator._analyze_data_shape(df, sample_column_types)
        
        mappings = chart_generator._generate_field_mappings(analysis, ChartType.STACKED_BAR)
        
        assert mappings["x"] == "month"
        assert mappings["y"] == "revenue"
        assert mappings["color"] == "region"
    
    def test_categorical_mappings(self, chart_generator, sample_categorical_data, sample_column_types):
        """Test field mappings for categorical data."""
        df = pd.DataFrame(sample_categorical_data)
        analysis = chart_generator._analyze_data_shape(df, sample_column_types)
        
        mappings = chart_generator._generate_field_mappings(analysis, ChartType.BAR)
        
        assert mappings["x"] == "category"
        assert mappings["y"] == "sales"


class TestVegaLiteSpecGeneration:
    """Test Vega-Lite specification generation."""
    
    def test_line_chart_spec(self, chart_generator, sample_time_series_data):
        """Test line chart Vega-Lite spec generation."""
        field_mappings = {"x": "month", "y": "revenue"}
        analysis = {"row_count": len(sample_time_series_data), "column_count": 3}
        
        spec = chart_generator._create_vega_lite_spec(
            sample_time_series_data, ChartType.LINE, field_mappings, analysis
        )
        
        assert spec["$schema"] == "https://vega.github.io/schema/vega-lite/v5.json"
        assert spec["mark"]["type"] == "line"
        assert spec["encoding"]["x"]["field"] == "month"
        assert spec["encoding"]["y"]["field"] == "revenue"
    
    def test_bar_chart_spec(self, chart_generator, sample_categorical_data):
        """Test bar chart Vega-Lite spec generation."""
        field_mappings = {"x": "category", "y": "sales"}
        analysis = {"row_count": len(sample_categorical_data), "column_count": 2}
        
        spec = chart_generator._create_vega_lite_spec(
            sample_categorical_data, ChartType.BAR, field_mappings, analysis
        )
        
        assert spec["$schema"] == "https://vega.github.io/schema/vega-lite/v5.json"
        assert spec["mark"]["type"] == "bar"
        assert spec["encoding"]["x"]["field"] == "category"
        assert spec["encoding"]["y"]["field"] == "sales"
    
    def test_stacked_bar_spec(self, chart_generator, sample_time_series_data):
        """Test stacked bar chart Vega-Lite spec generation."""
        field_mappings = {"x": "month", "y": "revenue", "color": "region"}
        analysis = {"row_count": len(sample_time_series_data), "column_count": 3}
        
        spec = chart_generator._create_vega_lite_spec(
            sample_time_series_data, ChartType.STACKED_BAR, field_mappings, analysis
        )
        
        assert spec["$schema"] == "https://vega.github.io/schema/vega-lite/v5.json"
        assert spec["mark"]["type"] == "bar"
        assert spec["encoding"]["x"]["field"] == "month"
        assert spec["encoding"]["y"]["field"] == "revenue"
        assert spec["encoding"]["color"]["field"] == "region"
    
    def test_pie_chart_spec(self, chart_generator, sample_categorical_data):
        """Test pie chart Vega-Lite spec generation."""
        field_mappings = {"x": "category", "y": "sales"}
        analysis = {"row_count": len(sample_categorical_data), "column_count": 2}
        
        spec = chart_generator._create_vega_lite_spec(
            sample_categorical_data, ChartType.PIE, field_mappings, analysis
        )
        
        assert spec["$schema"] == "https://vega.github.io/schema/vega-lite/v5.json"
        assert spec["mark"]["type"] == "arc"
        assert spec["encoding"]["theta"]["field"] == "sales"
        assert spec["encoding"]["color"]["field"] == "category"


class TestConfidenceCalculation:
    """Test confidence score calculation."""
    
    def test_high_confidence_explicit_request(self, chart_generator):
        """Test high confidence for explicit chart type requests."""
        analysis = {"is_time_series": True, "high_cardinality_columns": []}
        prompt = "Show me a line chart of revenue over time"
        
        confidence = chart_generator._calculate_confidence(ChartType.LINE, analysis, prompt)
        
        assert confidence > 0.7  # Should be high confidence
    
    def test_good_data_fit_confidence(self, chart_generator):
        """Test confidence boost for good data fit."""
        analysis = {"is_time_series": True, "high_cardinality_columns": []}
        prompt = "Revenue trends"
        
        confidence = chart_generator._calculate_confidence(ChartType.LINE, analysis, prompt)
        
        assert confidence > 0.5  # Should be above base confidence
    
    def test_high_cardinality_penalty(self, chart_generator):
        """Test confidence penalty for high cardinality data."""
        analysis = {"is_time_series": False, "high_cardinality_columns": ["category"]}
        prompt = "Sales by category"
        
        confidence = chart_generator._calculate_confidence(ChartType.BAR, analysis, prompt)
        
        assert confidence < 0.6  # Should be penalized


class TestReasoningGeneration:
    """Test reasoning text generation."""
    
    def test_explicit_request_reasoning(self, chart_generator):
        """Test reasoning for explicit chart type requests."""
        analysis = {"is_time_series": True}
        prompt = "Show me a line chart"
        
        reasoning = chart_generator._generate_reasoning(ChartType.LINE, analysis, prompt)
        
        assert "explicitly requested" in reasoning.lower()
        assert "line chart" in reasoning.lower()
    
    def test_time_series_reasoning(self, chart_generator):
        """Test reasoning for time series data."""
        analysis = {"is_time_series": True}
        prompt = "Revenue over time"
        
        reasoning = chart_generator._generate_reasoning(ChartType.LINE, analysis, prompt)
        
        assert "time series" in reasoning.lower()


@pytest.mark.asyncio
class TestChartSuggestionIntegration:
    """Test the main chart suggestion function."""
    
    async def test_suggest_chart_time_series(self, sample_time_series_data, sample_column_types):
        """Test chart suggestion for time series data."""
        prompt = "Monthly revenue trends"
        
        suggestion = await generate_chart_suggestion(
            sample_time_series_data, prompt, sample_column_types
        )
        
        assert isinstance(suggestion, ChartSuggestion)
        assert suggestion.type in [ChartType.LINE, ChartType.BAR]
        assert suggestion.confidence > 0.0
        assert suggestion.vega_lite_spec is not None
        assert len(suggestion.fields) > 0
    
    async def test_suggest_chart_categorical(self, sample_categorical_data, sample_column_types):
        """Test chart suggestion for categorical data."""
        prompt = "Sales by category"
        
        suggestion = await generate_chart_suggestion(
            sample_categorical_data, prompt, sample_column_types
        )
        
        assert isinstance(suggestion, ChartSuggestion)
        assert suggestion.type in [ChartType.BAR, ChartType.PIE]
        assert suggestion.confidence > 0.0
        assert suggestion.vega_lite_spec is not None
    
    async def test_empty_data_handling(self, sample_column_types):
        """Test handling of empty data."""
        empty_data = []
        prompt = "Show me the data"
        
        suggestion = await generate_chart_suggestion(
            empty_data, prompt, sample_column_types
        )
        
        assert isinstance(suggestion, ChartSuggestion)
        assert suggestion.confidence == 0.0
        assert suggestion.reasoning == "No data available for visualization"


class TestVegaLiteSpecValidation:
    """Test Vega-Lite specification validation."""
    
    def test_required_fields_present(self, chart_generator, sample_time_series_data):
        """Test that required Vega-Lite fields are present."""
        field_mappings = {"x": "month", "y": "revenue"}
        analysis = {"row_count": len(sample_time_series_data), "column_count": 3}
        
        spec = chart_generator._create_vega_lite_spec(
            sample_time_series_data, ChartType.LINE, field_mappings, analysis
        )
        
        # Required fields
        assert "$schema" in spec
        assert "data" in spec
        assert "mark" in spec
        assert "encoding" in spec
        
        # Data should be limited for performance
        assert len(spec["data"]["values"]) <= 1000
    
    def test_proper_encoding_types(self, chart_generator, sample_time_series_data):
        """Test that encoding types are set correctly."""
        field_mappings = {"x": "month", "y": "revenue"}
        analysis = {"row_count": len(sample_time_series_data), "column_count": 3}
        
        spec = chart_generator._create_vega_lite_spec(
            sample_time_series_data, ChartType.LINE, field_mappings, analysis
        )
        
        # Check encoding types
        if "x" in spec["encoding"]:
            assert spec["encoding"]["x"]["type"] in ["temporal", "ordinal", "nominal"]
        if "y" in spec["encoding"]:
            assert spec["encoding"]["y"]["type"] == "quantitative"
    
    def test_chart_configuration(self, chart_generator, sample_time_series_data):
        """Test that chart configuration is applied."""
        field_mappings = {"x": "month", "y": "revenue"}
        analysis = {"row_count": len(sample_time_series_data), "column_count": 3}
        
        spec = chart_generator._create_vega_lite_spec(
            sample_time_series_data, ChartType.LINE, field_mappings, analysis
        )
        
        assert "config" in spec
        assert "axis" in spec["config"]
        assert "legend" in spec["config"]


class TestChartTypeSpecificSpecs:
    """Test chart type specific specifications."""
    
    def test_line_chart_has_points(self, chart_generator):
        """Test that line charts include point markers."""
        mappings = {"x": "month", "y": "revenue"}
        spec = chart_generator._create_line_chart(mappings)
        
        assert spec["mark"]["type"] == "line"
        assert spec["mark"]["point"] is True
        assert spec["mark"]["tooltip"] is True
    
    def test_bar_chart_tooltip(self, chart_generator):
        """Test that bar charts include tooltips."""
        mappings = {"x": "category", "y": "sales"}
        spec = chart_generator._create_bar_chart(mappings)
        
        assert spec["mark"]["type"] == "bar"
        assert spec["mark"]["tooltip"] is True
    
    def test_scatter_chart_sizing(self, chart_generator):
        """Test scatter chart point sizing."""
        mappings = {"x": "value1", "y": "value2"}
        spec = chart_generator._create_scatter_chart(mappings)
        
        assert spec["mark"]["type"] == "circle"
        assert spec["mark"]["size"] == 60
        assert spec["mark"]["tooltip"] is True
    
    def test_pie_chart_theta_encoding(self, chart_generator):
        """Test pie chart theta encoding."""
        mappings = {"x": "category", "y": "sales"}
        spec = chart_generator._create_pie_chart(mappings)
        
        assert spec["mark"]["type"] == "arc"
        assert "theta" in spec["encoding"]
        assert spec["encoding"]["theta"]["field"] == "sales"
        assert spec["encoding"]["color"]["field"] == "category"
    
    def test_histogram_binning(self, chart_generator):
        """Test histogram binning configuration."""
        mappings = {"x": "value"}
        spec = chart_generator._create_histogram_chart(mappings)
        
        assert spec["mark"]["type"] == "bar"
        assert spec["encoding"]["x"]["bin"] is True
        assert spec["encoding"]["y"]["aggregate"] == "count"


class TestEmptyDataHandling:
    """Test handling of edge cases."""
    
    def test_empty_data_chart(self, chart_generator):
        """Test chart creation with empty data."""
        empty_chart = chart_generator._create_empty_chart()
        
        assert empty_chart.type == ChartType.BAR
        assert empty_chart.confidence == 0.0
        assert empty_chart.reasoning == "No data available for visualization"
        assert empty_chart.vega_lite_spec.data == {"values": []}
    
    def test_single_column_data(self, chart_generator):
        """Test chart creation with single column data."""
        single_col_data = [{"value": 1}, {"value": 2}, {"value": 3}]
        column_types = {"value": ColumnType.NUMERIC}
        
        df = pd.DataFrame(single_col_data)
        analysis = chart_generator._analyze_data_shape(df, column_types)
        
        # Should handle gracefully
        assert analysis["column_count"] == 1
        assert analysis["numeric_columns"] == ["value"]


@pytest.mark.asyncio
class TestChartSuggestionCaching:
    """Test caching behavior for chart suggestions."""
    
    @patch('api.charts.cache_manager')
    async def test_chart_suggestion_uses_cache(self, mock_cache, sample_time_series_data, sample_column_types):
        """Test that chart suggestions use caching."""
        mock_cache.get.return_value = None  # Cache miss
        mock_cache.set.return_value = True
        
        prompt = "Revenue trends"
        suggestion = await generate_chart_suggestion(
            sample_time_series_data, prompt, sample_column_types
        )
        
        # Verify cache was checked and set
        assert mock_cache.get.called
        # Note: Current implementation doesn't cache chart suggestions directly,
        # but this test shows how it could be implemented