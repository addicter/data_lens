"""Chart generation and Superset integration for visualization."""

import json
import hashlib
from typing import Dict, List, Any, Optional, Tuple
import pandas as pd
import httpx
from opentelemetry import trace
import structlog

from .config import settings
from .models import ChartType, ChartSuggestion, VegaLiteSpec, PublishRequest, PublishResponse, ColumnType

logger = structlog.get_logger(__name__)
tracer = trace.get_tracer(__name__)


class ChartGenerator:
    """Generates chart specifications and suggestions based on data."""
    
    def suggest_chart(
        self,
        data: List[Dict[str, Any]],
        prompt: str,
        column_types: Dict[str, ColumnType]
    ) -> ChartSuggestion:
        """Suggest appropriate chart type and generate Vega-Lite spec."""
        
        with tracer.start_as_current_span("suggest_chart") as span:
            span.set_attribute("data_rows", len(data))
            span.set_attribute("data_columns", len(data[0]) if data else 0)
            
            if not data:
                return self._create_empty_chart()
            
            df = pd.DataFrame(data)
            
            # Analyze data shape and types
            analysis = self._analyze_data_shape(df, column_types)
            
            # Infer chart type
            chart_type = self._infer_chart_type(prompt, analysis, column_types)
            
            # Generate field mappings
            field_mappings = self._generate_field_mappings(analysis, chart_type)
            
            # Create Vega-Lite spec
            vega_spec = self._create_vega_lite_spec(
                data, chart_type, field_mappings, analysis
            )
            
            # Calculate confidence
            confidence = self._calculate_confidence(chart_type, analysis, prompt)
            
            span.set_attribute("chart_type", chart_type.value)
            span.set_attribute("confidence", confidence)
            
            return ChartSuggestion(
                type=chart_type,
                reasoning=self._generate_reasoning(chart_type, analysis, prompt),
                confidence=confidence,
                vega_lite_spec=VegaLiteSpec(**vega_spec),
                fields=field_mappings
            )
    
    def _analyze_data_shape(
        self,
        df: pd.DataFrame,
        column_types: Dict[str, ColumnType]
    ) -> Dict[str, Any]:
        """Analyze data shape and characteristics."""
        analysis = {
            "row_count": len(df),
            "column_count": len(df.columns),
            "columns": list(df.columns),
            "column_types": column_types,
            "temporal_columns": [],
            "numeric_columns": [],
            "categorical_columns": [],
            "high_cardinality_columns": [],
            "has_nulls": df.isnull().any().any()
        }
        
        for col in df.columns:
            col_type = column_types.get(col, ColumnType.TEXT)
            unique_count = df[col].nunique()
            
            if col_type == ColumnType.TEMPORAL:
                analysis["temporal_columns"].append(col)
            elif col_type == ColumnType.NUMERIC:
                analysis["numeric_columns"].append(col)
            elif col_type == ColumnType.CATEGORICAL:
                analysis["categorical_columns"].append(col)
                if unique_count > 20:
                    analysis["high_cardinality_columns"].append(col)
        
        # Detect time series pattern
        if analysis["temporal_columns"] and analysis["numeric_columns"]:
            analysis["is_time_series"] = True
            analysis["time_column"] = analysis["temporal_columns"][0]
        else:
            analysis["is_time_series"] = False
        
        return analysis
    
    def _infer_chart_type(
        self,
        prompt: str,
        analysis: Dict[str, Any],
        column_types: Dict[str, ColumnType]
    ) -> ChartType:
        """Infer the most appropriate chart type."""
        prompt_lower = prompt.lower()
        
        # Explicit chart type in prompt
        if "stacked bar" in prompt_lower or "stacked" in prompt_lower:
            return ChartType.STACKED_BAR
        elif "grouped bar" in prompt_lower or "grouped" in prompt_lower:
            return ChartType.GROUPED_BAR
        elif "line" in prompt_lower or "trend" in prompt_lower:
            return ChartType.LINE
        elif "area" in prompt_lower:
            return ChartType.AREA
        elif "pie" in prompt_lower or "donut" in prompt_lower:
            return ChartType.PIE
        elif "scatter" in prompt_lower or "correlation" in prompt_lower:
            return ChartType.SCATTER
        elif "histogram" in prompt_lower or "distribution" in prompt_lower:
            return ChartType.HISTOGRAM
        elif "box" in prompt_lower or "boxplot" in prompt_lower:
            return ChartType.BOX
        elif "heatmap" in prompt_lower:
            return ChartType.HEATMAP
        elif "map" in prompt_lower or "geographic" in prompt_lower:
            return ChartType.CHOROPLETH
        
        # Infer from data characteristics
        if analysis["is_time_series"]:
            # Time series data
            if len(analysis["categorical_columns"]) > 0:
                if "stack" in prompt_lower:
                    return ChartType.STACKED_BAR
                elif analysis["row_count"] > 50:
                    return ChartType.LINE
                else:
                    return ChartType.BAR
            else:
                return ChartType.LINE
        
        elif len(analysis["numeric_columns"]) >= 2:
            # Multiple numeric columns - scatter plot
            return ChartType.SCATTER
        
        elif len(analysis["categorical_columns"]) == 1 and len(analysis["numeric_columns"]) == 1:
            # Single categorical vs numeric
            cat_col = analysis["categorical_columns"][0]
            unique_count = len(set(row[cat_col] for row in analysis.get("sample_data", [])))
            
            if unique_count <= 10:
                return ChartType.PIE if unique_count <= 5 else ChartType.BAR
            else:
                return ChartType.BAR
        
        elif len(analysis["categorical_columns"]) >= 2 and len(analysis["numeric_columns"]) >= 1:
            # Multiple categories - stacked or grouped
            return ChartType.STACKED_BAR
        
        # Default fallback
        return ChartType.BAR
    
    def _generate_field_mappings(
        self,
        analysis: Dict[str, Any],
        chart_type: ChartType
    ) -> Dict[str, str]:
        """Generate field mappings for chart encodings."""
        mappings = {}
        
        # Time series mappings
        if analysis["is_time_series"]:
            mappings["x"] = analysis["time_column"]
            if analysis["numeric_columns"]:
                mappings["y"] = analysis["numeric_columns"][0]
            if len(analysis["categorical_columns"]) > 0 and chart_type in [ChartType.STACKED_BAR, ChartType.GROUPED_BAR]:
                mappings["color"] = analysis["categorical_columns"][0]
        
        # Categorical vs numeric
        elif analysis["categorical_columns"] and analysis["numeric_columns"]:
            mappings["x"] = analysis["categorical_columns"][0]
            mappings["y"] = analysis["numeric_columns"][0]
            
            if len(analysis["categorical_columns"]) > 1:
                mappings["color"] = analysis["categorical_columns"][1]
        
        # Multiple numeric columns (scatter)
        elif len(analysis["numeric_columns"]) >= 2:
            mappings["x"] = analysis["numeric_columns"][0]
            mappings["y"] = analysis["numeric_columns"][1]
            
            if analysis["categorical_columns"]:
                mappings["color"] = analysis["categorical_columns"][0]
        
        # Single numeric (histogram)
        elif len(analysis["numeric_columns"]) == 1:
            mappings["x"] = analysis["numeric_columns"][0]
        
        return mappings
    
    def _create_vega_lite_spec(
        self,
        data: List[Dict[str, Any]],
        chart_type: ChartType,
        field_mappings: Dict[str, str],
        analysis: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Create Vega-Lite specification for the chart."""
        
        # Base spec
        spec = {
            "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
            "description": f"Generated {chart_type.value} chart",
            "data": {"values": data[:1000]},  # Limit data for performance
            "width": 600,
            "height": 400
        }
        
        # Chart-specific configurations
        if chart_type == ChartType.LINE:
            spec.update(self._create_line_chart(field_mappings))
        elif chart_type == ChartType.BAR:
            spec.update(self._create_bar_chart(field_mappings))
        elif chart_type == ChartType.STACKED_BAR:
            spec.update(self._create_stacked_bar_chart(field_mappings))
        elif chart_type == ChartType.GROUPED_BAR:
            spec.update(self._create_grouped_bar_chart(field_mappings))
        elif chart_type == ChartType.AREA:
            spec.update(self._create_area_chart(field_mappings))
        elif chart_type == ChartType.SCATTER:
            spec.update(self._create_scatter_chart(field_mappings))
        elif chart_type == ChartType.PIE:
            spec.update(self._create_pie_chart(field_mappings))
        elif chart_type == ChartType.HISTOGRAM:
            spec.update(self._create_histogram_chart(field_mappings))
        else:
            # Fallback to bar chart
            spec.update(self._create_bar_chart(field_mappings))
        
        # Add common configurations
        spec["config"] = {
            "axis": {"labelFontSize": 12, "titleFontSize": 14},
            "legend": {"labelFontSize": 12, "titleFontSize": 14},
            "title": {"fontSize": 16}
        }
        
        return spec
    
    def _create_line_chart(self, mappings: Dict[str, str]) -> Dict[str, Any]:
        """Create line chart specification."""
        encoding = {}
        
        if "x" in mappings:
            encoding["x"] = {
                "field": mappings["x"],
                "type": "temporal" if "date" in mappings["x"].lower() or "time" in mappings["x"].lower() else "ordinal",
                "title": mappings["x"].replace("_", " ").title()
            }
        
        if "y" in mappings:
            encoding["y"] = {
                "field": mappings["y"],
                "type": "quantitative",
                "title": mappings["y"].replace("_", " ").title()
            }
        
        if "color" in mappings:
            encoding["color"] = {
                "field": mappings["color"],
                "type": "nominal",
                "title": mappings["color"].replace("_", " ").title()
            }
        
        return {
            "mark": {"type": "line", "point": True, "tooltip": True},
            "encoding": encoding
        }
    
    def _create_bar_chart(self, mappings: Dict[str, str]) -> Dict[str, Any]:
        """Create bar chart specification."""
        encoding = {}
        
        if "x" in mappings:
            encoding["x"] = {
                "field": mappings["x"],
                "type": "nominal",
                "title": mappings["x"].replace("_", " ").title()
            }
        
        if "y" in mappings:
            encoding["y"] = {
                "field": mappings["y"],
                "type": "quantitative",
                "title": mappings["y"].replace("_", " ").title()
            }
        
        return {
            "mark": {"type": "bar", "tooltip": True},
            "encoding": encoding
        }
    
    def _create_stacked_bar_chart(self, mappings: Dict[str, str]) -> Dict[str, Any]:
        """Create stacked bar chart specification."""
        encoding = {}
        
        if "x" in mappings:
            encoding["x"] = {
                "field": mappings["x"],
                "type": "temporal" if "date" in mappings["x"].lower() else "nominal",
                "title": mappings["x"].replace("_", " ").title()
            }
        
        if "y" in mappings:
            encoding["y"] = {
                "field": mappings["y"],
                "type": "quantitative",
                "title": mappings["y"].replace("_", " ").title()
            }
        
        if "color" in mappings:
            encoding["color"] = {
                "field": mappings["color"],
                "type": "nominal",
                "title": mappings["color"].replace("_", " ").title()
            }
        
        return {
            "mark": {"type": "bar", "tooltip": True},
            "encoding": encoding
        }
    
    def _create_grouped_bar_chart(self, mappings: Dict[str, str]) -> Dict[str, Any]:
        """Create grouped bar chart specification."""
        spec = self._create_stacked_bar_chart(mappings)
        if "color" in mappings:
            spec["encoding"]["xOffset"] = {"field": mappings["color"]}
        return spec
    
    def _create_area_chart(self, mappings: Dict[str, str]) -> Dict[str, Any]:
        """Create area chart specification."""
        spec = self._create_line_chart(mappings)
        spec["mark"] = {"type": "area", "tooltip": True}
        return spec
    
    def _create_scatter_chart(self, mappings: Dict[str, str]) -> Dict[str, Any]:
        """Create scatter plot specification."""
        encoding = {}
        
        if "x" in mappings:
            encoding["x"] = {
                "field": mappings["x"],
                "type": "quantitative",
                "title": mappings["x"].replace("_", " ").title()
            }
        
        if "y" in mappings:
            encoding["y"] = {
                "field": mappings["y"],
                "type": "quantitative",
                "title": mappings["y"].replace("_", " ").title()
            }
        
        if "color" in mappings:
            encoding["color"] = {
                "field": mappings["color"],
                "type": "nominal",
                "title": mappings["color"].replace("_", " ").title()
            }
        
        return {
            "mark": {"type": "circle", "size": 60, "tooltip": True},
            "encoding": encoding
        }
    
    def _create_pie_chart(self, mappings: Dict[str, str]) -> Dict[str, Any]:
        """Create pie chart specification."""
        encoding = {}
        
        if "x" in mappings:
            encoding["theta"] = {
                "field": mappings.get("y", mappings["x"]),
                "type": "quantitative"
            }
            encoding["color"] = {
                "field": mappings["x"],
                "type": "nominal",
                "title": mappings["x"].replace("_", " ").title()
            }
        
        return {
            "mark": {"type": "arc", "tooltip": True},
            "encoding": encoding
        }
    
    def _create_histogram_chart(self, mappings: Dict[str, str]) -> Dict[str, Any]:
        """Create histogram specification."""
        encoding = {}
        
        if "x" in mappings:
            encoding["x"] = {
                "field": mappings["x"],
                "type": "quantitative",
                "bin": True,
                "title": mappings["x"].replace("_", " ").title()
            }
            encoding["y"] = {
                "aggregate": "count",
                "type": "quantitative",
                "title": "Count"
            }
        
        return {
            "mark": {"type": "bar", "tooltip": True},
            "encoding": encoding
        }
    
    def _calculate_confidence(
        self,
        chart_type: ChartType,
        analysis: Dict[str, Any],
        prompt: str
    ) -> float:
        """Calculate confidence score for chart suggestion."""
        confidence = 0.5  # Base confidence
        
        # Boost confidence for explicit chart type mentions
        if chart_type.value in prompt.lower():
            confidence += 0.3
        
        # Boost for good data fit
        if chart_type == ChartType.LINE and analysis["is_time_series"]:
            confidence += 0.3
        elif chart_type == ChartType.BAR and analysis["categorical_columns"]:
            confidence += 0.2
        elif chart_type == ChartType.SCATTER and len(analysis["numeric_columns"]) >= 2:
            confidence += 0.3
        
        # Reduce confidence for high cardinality
        if analysis["high_cardinality_columns"]:
            confidence -= 0.1
        
        return min(max(confidence, 0.0), 1.0)
    
    def _generate_reasoning(
        self,
        chart_type: ChartType,
        analysis: Dict[str, Any],
        prompt: str
    ) -> str:
        """Generate reasoning for chart type selection."""
        reasons = []
        
        if chart_type.value in prompt.lower():
            reasons.append(f"User explicitly requested {chart_type.value} chart")
        
        if chart_type == ChartType.LINE and analysis["is_time_series"]:
            reasons.append("Time series data is best visualized with line charts")
        elif chart_type == ChartType.BAR and analysis["categorical_columns"]:
            reasons.append("Categorical data with numeric values works well with bar charts")
        elif chart_type == ChartType.SCATTER and len(analysis["numeric_columns"]) >= 2:
            reasons.append("Multiple numeric columns suggest correlation analysis with scatter plot")
        elif chart_type == ChartType.PIE and len(analysis["categorical_columns"]) == 1:
            reasons.append("Single categorical variable with proportions suits pie chart")
        
        if not reasons:
            reasons.append(f"Selected {chart_type.value} chart as default for this data shape")
        
        return "; ".join(reasons)
    
    def _create_empty_chart(self) -> ChartSuggestion:
        """Create empty chart for when no data is available."""
        return ChartSuggestion(
            type=ChartType.BAR,
            reasoning="No data available for visualization",
            confidence=0.0,
            vega_lite_spec=VegaLiteSpec(
                data={"values": []},
                mark="bar",
                encoding={}
            ),
            fields={}
        )


class SupersetChartClient:
    """Client for Superset Chart REST API."""
    
    def __init__(self):
        self.base_url = settings.superset_host.rstrip("/")
        self.headers = {"Authorization": f"Bearer {settings.superset_token}"}
    
    async def create_chart(
        self,
        dataset_id: int,
        sql: str,
        chart_spec: VegaLiteSpec,
        title: str,
        description: Optional[str] = None
    ) -> PublishResponse:
        """Create a new chart in Superset."""
        
        with tracer.start_as_current_span("create_superset_chart") as span:
            span.set_attribute("dataset_id", dataset_id)
            span.set_attribute("title", title)
            
            try:
                # Check if chart already exists
                existing_chart = await self._find_existing_chart(title, dataset_id)
                if existing_chart:
                    return await self._update_chart(existing_chart["id"], sql, chart_spec, title, description)
                
                # Create new chart
                chart_payload = self._build_chart_payload(dataset_id, sql, chart_spec, title, description)
                
                async with httpx.AsyncClient() as client:
                    response = await client.post(
                        f"{self.base_url}/api/v1/chart/",
                        json=chart_payload,
                        headers=self.headers
                    )
                    response.raise_for_status()
                    
                    result = response.json()
                    chart_id = result["id"]
                    
                    # Generate permalink
                    permalink = f"{self.base_url}/explore/?slice_id={chart_id}"
                    
                    span.set_attribute("chart_id", chart_id)
                    
                    logger.info("Created Superset chart", chart_id=chart_id, title=title)
                    
                    return PublishResponse(
                        slice_id=chart_id,
                        permalink=permalink,
                        title=title,
                        created=True
                    )
                    
            except Exception as e:
                span.record_exception(e)
                logger.error("Failed to create Superset chart", error=str(e))
                raise
    
    async def _find_existing_chart(self, title: str, dataset_id: int) -> Optional[Dict[str, Any]]:
        """Find existing chart with same title and dataset."""
        try:
            async with httpx.AsyncClient() as client:
                # Search for charts with matching title
                params = {
                    "q": json.dumps({
                        "filters": [
                            {"col": "slice_name", "opr": "eq", "value": title},
                            {"col": "datasource_id", "opr": "eq", "value": dataset_id}
                        ]
                    })
                }
                
                response = await client.get(
                    f"{self.base_url}/api/v1/chart/",
                    params=params,
                    headers=self.headers
                )
                
                if response.status_code == 200:
                    charts = response.json().get("result", [])
                    return charts[0] if charts else None
                    
        except Exception as e:
            logger.warning("Failed to search for existing charts", error=str(e))
        
        return None
    
    async def _update_chart(
        self,
        chart_id: int,
        sql: str,
        chart_spec: VegaLiteSpec,
        title: str,
        description: Optional[str] = None
    ) -> PublishResponse:
        """Update existing chart."""
        
        chart_payload = self._build_chart_payload(None, sql, chart_spec, title, description)
        
        async with httpx.AsyncClient() as client:
            response = await client.put(
                f"{self.base_url}/api/v1/chart/{chart_id}",
                json=chart_payload,
                headers=self.headers
            )
            response.raise_for_status()
            
            permalink = f"{self.base_url}/explore/?slice_id={chart_id}"
            
            logger.info("Updated Superset chart", chart_id=chart_id, title=title)
            
            return PublishResponse(
                slice_id=chart_id,
                permalink=permalink,
                title=title,
                created=False
            )
    
    def _build_chart_payload(
        self,
        dataset_id: Optional[int],
        sql: str,
        chart_spec: VegaLiteSpec,
        title: str,
        description: Optional[str] = None
    ) -> Dict[str, Any]:
        """Build Superset chart creation/update payload."""
        
        # Convert Vega-Lite to Superset form_data
        form_data = self._convert_vega_to_superset_form(chart_spec)
        
        payload = {
            "slice_name": title,
            "description": description or "",
            "viz_type": form_data.get("viz_type", "table"),
            "params": json.dumps(form_data),
            "query_context": json.dumps({
                "datasource": {"id": dataset_id, "type": "table"} if dataset_id else None,
                "queries": [{
                    "columns": [],
                    "metrics": [],
                    "custom_params": {},
                    "annotation_layers": [],
                    "row_limit": settings.max_rows,
                    "order_desc": True,
                    "extras": {
                        "having": "",
                        "where": ""
                    }
                }]
            })
        }
        
        if dataset_id:
            payload["datasource_id"] = dataset_id
            payload["datasource_type"] = "table"
        
        return payload
    
    def _convert_vega_to_superset_form(self, vega_spec: VegaLiteSpec) -> Dict[str, Any]:
        """Convert Vega-Lite spec to Superset form_data (simplified)."""
        
        # This is a simplified conversion - in practice, you'd need more sophisticated mapping
        form_data = {
            "viz_type": "table",  # Default fallback
            "granularity_sqla": None,
            "time_grain_sqla": None,
            "time_range": "No filter",
            "metrics": [],
            "groupby": [],
            "columns": [],
            "row_limit": settings.max_rows,
            "order_desc": True,
            "show_legend": True,
            "show_labels": True
        }
        
        # Map based on mark type
        mark_type = vega_spec.mark if isinstance(vega_spec.mark, str) else vega_spec.mark.get("type", "bar")
        
        if mark_type == "line":
            form_data["viz_type"] = "line"
        elif mark_type == "bar":
            form_data["viz_type"] = "dist_bar"
        elif mark_type == "area":
            form_data["viz_type"] = "area"
        elif mark_type == "circle":
            form_data["viz_type"] = "scatter"
        elif mark_type == "arc":
            form_data["viz_type"] = "pie"
        
        # Extract field mappings from encoding
        encoding = vega_spec.encoding
        
        if "x" in encoding:
            x_field = encoding["x"].get("field")
            if x_field:
                if encoding["x"].get("type") == "temporal":
                    form_data["granularity_sqla"] = x_field
                else:
                    form_data["groupby"].append(x_field)
        
        if "y" in encoding:
            y_field = encoding["y"].get("field")
            if y_field:
                form_data["metrics"].append(y_field)
        
        if "color" in encoding:
            color_field = encoding["color"].get("field")
            if color_field:
                form_data["groupby"].append(color_field)
        
        return form_data


# Global instances
chart_generator = ChartGenerator()
superset_client = SupersetChartClient()


async def generate_chart_suggestion(
    data: List[Dict[str, Any]],
    prompt: str,
    column_types: Dict[str, ColumnType]
) -> ChartSuggestion:
    """Generate chart suggestion from query results."""
    return chart_generator.suggest_chart(data, prompt, column_types)


async def publish_to_superset(
    request: PublishRequest
) -> PublishResponse:
    """Publish chart to Superset."""
    
    if not settings.superset_token:
        raise ValueError("Superset token not configured")
    
    return await superset_client.create_chart(
        dataset_id=request.dataset_id,
        sql=request.sql,
        chart_spec=request.chart_spec,
        title=request.title,
        description=request.description
    )


def create_vega_lite_spec(
    data: List[Dict[str, Any]],
    chart_type: ChartType,
    field_mappings: Dict[str, str],
    title: Optional[str] = None
) -> VegaLiteSpec:
    """Create a Vega-Lite specification manually."""
    
    spec_dict = chart_generator._create_vega_lite_spec(
        data=data,
        chart_type=chart_type,
        field_mappings=field_mappings,
        analysis={"row_count": len(data), "column_count": len(data[0]) if data else 0}
    )
    
    if title:
        spec_dict["title"] = title
    
    return VegaLiteSpec(**spec_dict)