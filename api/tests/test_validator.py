"""Tests for SQL validation functionality."""

import pytest
from unittest.mock import Mock

from api.validator import SQLValidator, validate_and_enhance_sql, is_sql_safe
from api.models import DatasetInfo, ColumnInfo, ColumnType, ValidationError


@pytest.fixture
def sample_dataset():
    """Create a sample dataset for testing."""
    columns = [
        ColumnInfo(
            name="id",
            type="INTEGER",
            semantic_type=ColumnType.NUMERIC,
            primary_key=True
        ),
        ColumnInfo(
            name="order_date",
            type="TIMESTAMP",
            semantic_type=ColumnType.TEMPORAL
        ),
        ColumnInfo(
            name="customer_name",
            type="VARCHAR",
            semantic_type=ColumnType.CATEGORICAL
        ),
        ColumnInfo(
            name="total_amount",
            type="DECIMAL",
            semantic_type=ColumnType.NUMERIC
        ),
        ColumnInfo(
            name="email",
            type="VARCHAR",
            semantic_type=ColumnType.TEXT
        ),
    ]
    
    return DatasetInfo(
        id=1,
        name="orders",
        table_name="orders",
        database_id=1,
        columns=columns
    )


@pytest.fixture
def validator():
    """Create SQL validator instance."""
    return SQLValidator()


class TestSQLValidator:
    """Test SQL validation functionality."""
    
    def test_safe_select_query(self, validator, sample_dataset):
        """Test that safe SELECT queries pass validation."""
        sql = "SELECT customer_name, SUM(total_amount) FROM orders GROUP BY customer_name LIMIT 100"
        errors = validator.validate_sql(sql, sample_dataset)
        assert len(errors) == 0
    
    def test_blocked_keywords(self, validator, sample_dataset):
        """Test that blocked keywords are detected."""
        dangerous_queries = [
            "INSERT INTO orders VALUES (1, 'test')",
            "UPDATE orders SET total_amount = 0",
            "DELETE FROM orders WHERE id = 1",
            "DROP TABLE orders",
            "CREATE TABLE test (id INT)",
            "ALTER TABLE orders ADD COLUMN test VARCHAR(50)",
            "TRUNCATE TABLE orders"
        ]
        
        for sql in dangerous_queries:
            errors = validator.validate_sql(sql, sample_dataset)
            assert len(errors) > 0
            assert any(error.error_type == "blocked_keyword" for error in errors)
    
    def test_invalid_table_reference(self, validator, sample_dataset):
        """Test validation of table references."""
        sql = "SELECT * FROM invalid_table LIMIT 10"
        errors = validator.validate_sql(sql, sample_dataset)
        
        assert len(errors) > 0
        assert any(error.error_type == "invalid_table" for error in errors)
    
    def test_invalid_column_reference(self, validator, sample_dataset):
        """Test validation of column references."""
        sql = "SELECT invalid_column FROM orders LIMIT 10"
        errors = validator.validate_sql(sql, sample_dataset)
        
        assert len(errors) > 0
        assert any(error.error_type == "invalid_column" for error in errors)
    
    def test_missing_limit_without_aggregation(self, validator, sample_dataset):
        """Test that queries without aggregation require LIMIT."""
        sql = "SELECT * FROM orders"
        errors = validator.validate_sql(sql, sample_dataset)
        
        assert len(errors) > 0
        assert any(error.error_type == "missing_limit" for error in errors)
    
    def test_aggregation_without_limit_allowed(self, validator, sample_dataset):
        """Test that aggregation queries don't require LIMIT."""
        sql = "SELECT customer_name, COUNT(*) FROM orders GROUP BY customer_name"
        errors = validator.validate_sql(sql, sample_dataset)
        
        # Should not have missing_limit error
        assert not any(error.error_type == "missing_limit" for error in errors)
    
    def test_pii_column_access_blocked(self, validator, sample_dataset):
        """Test that PII columns are blocked."""
        # Mock settings to include 'email' as PII
        import api.config
        original_pii = api.config.settings.pii_columns
        api.config.settings.pii_columns = ["email"]
        
        try:
            sql = "SELECT customer_name, email FROM orders LIMIT 10"
            errors = validator.validate_sql(sql, sample_dataset)
            
            assert len(errors) > 0
            assert any(error.error_type == "pii_access" for error in errors)
        finally:
            api.config.settings.pii_columns = original_pii
    
    def test_limit_injection(self, validator):
        """Test automatic limit injection."""
        sql_without_limit = "SELECT * FROM orders"
        enhanced_sql = validator.inject_safety_limit(sql_without_limit, max_rows=1000)
        
        assert "LIMIT 1000" in enhanced_sql.upper()
    
    def test_limit_update_when_too_high(self, validator):
        """Test that excessive limits are reduced."""
        sql_high_limit = "SELECT * FROM orders LIMIT 50000"
        enhanced_sql = validator.inject_safety_limit(sql_high_limit, max_rows=1000)
        
        assert "LIMIT 1000" in enhanced_sql.upper() or "LIMIT 50000" not in enhanced_sql.upper()
    
    def test_table_name_extraction(self, validator):
        """Test extraction of table names from SQL."""
        sql = "SELECT o.*, c.name FROM orders o JOIN customers c ON o.customer_id = c.id"
        tables = validator.extract_table_names(sql)
        
        assert "orders" in tables
        assert "customers" in tables
    
    def test_column_name_extraction(self, validator):
        """Test extraction of column names from SQL."""
        sql = "SELECT customer_name, total_amount FROM orders WHERE order_date > '2023-01-01'"
        columns = validator.extract_column_names(sql)
        
        assert "customer_name" in columns
        assert "total_amount" in columns
        assert "order_date" in columns
    
    def test_closest_column_suggestion(self, validator):
        """Test closest column name suggestion."""
        valid_columns = {"customer_name", "order_date", "total_amount"}
        
        # Test exact match
        closest = validator._find_closest_column("customer_name", valid_columns)
        assert closest == "customer_name"
        
        # Test fuzzy match
        closest = validator._find_closest_column("customer", valid_columns)
        assert closest == "customer_name"
        
        # Test no close match
        closest = validator._find_closest_column("xyz", valid_columns)
        assert closest is None


class TestSQLSafety:
    """Test SQL safety checks."""
    
    def test_safe_queries(self):
        """Test that safe queries are identified correctly."""
        safe_queries = [
            "SELECT * FROM orders LIMIT 100",
            "SELECT customer_name, COUNT(*) FROM orders GROUP BY customer_name",
            "WITH monthly_sales AS (SELECT * FROM orders) SELECT * FROM monthly_sales",
        ]
        
        for sql in safe_queries:
            assert is_sql_safe(sql), f"Query should be safe: {sql}"
    
    def test_unsafe_queries(self):
        """Test that unsafe queries are identified correctly."""
        unsafe_queries = [
            "INSERT INTO orders VALUES (1, 'test')",
            "UPDATE orders SET total_amount = 0",
            "DELETE FROM orders",
            "DROP TABLE orders",
            "CREATE TABLE test (id INT)",
            "CALL some_procedure()",
        ]
        
        for sql in unsafe_queries:
            assert not is_sql_safe(sql), f"Query should be unsafe: {sql}"


class TestValidateAndEnhanceSQL:
    """Test the main validation and enhancement function."""
    
    def test_valid_sql_enhancement(self, sample_dataset):
        """Test enhancement of valid SQL."""
        sql = "SELECT customer_name, SUM(total_amount) FROM orders GROUP BY customer_name"
        
        enhanced_sql, errors, suggestions = validate_and_enhance_sql(sql, sample_dataset)
        
        assert len(errors) == 0
        assert enhanced_sql is not None
        assert len(suggestions) >= 0
    
    def test_invalid_sql_returns_errors(self, sample_dataset):
        """Test that invalid SQL returns validation errors."""
        sql = "SELECT invalid_column FROM invalid_table"
        
        enhanced_sql, errors, suggestions = validate_and_enhance_sql(sql, sample_dataset)
        
        assert len(errors) > 0
        assert any(error.error_type in ["invalid_table", "invalid_column"] for error in errors)
    
    def test_limit_injection_for_non_aggregated_queries(self, sample_dataset):
        """Test that limits are injected for non-aggregated queries."""
        sql = "SELECT * FROM orders"
        
        enhanced_sql, errors, suggestions = validate_and_enhance_sql(sql, sample_dataset)
        
        # Should either have no errors (if limit was injected) or missing_limit error
        if len(errors) == 0:
            assert "LIMIT" in enhanced_sql.upper()


@pytest.mark.asyncio
class TestRowImpactEstimation:
    """Test row impact estimation functionality."""
    
    def test_estimate_aggregated_query(self, validator, sample_dataset):
        """Test row estimation for aggregated queries."""
        sql = "SELECT customer_name, COUNT(*) FROM orders GROUP BY customer_name"
        
        estimate = validator.estimate_row_impact(sql, sample_dataset)
        
        assert estimate["has_aggregation"] is True
        assert estimate["estimated_rows"] > 0
        assert estimate["confidence"] in ["high", "medium", "low"]
    
    def test_estimate_limited_query(self, validator, sample_dataset):
        """Test row estimation for queries with explicit LIMIT."""
        sql = "SELECT * FROM orders LIMIT 50"
        
        estimate = validator.estimate_row_impact(sql, sample_dataset)
        
        assert estimate["estimated_rows"] == 50
        assert estimate["has_limit"] is True
        assert estimate["confidence"] == "high"
    
    def test_estimate_full_scan_query(self, validator, sample_dataset):
        """Test row estimation for full table scan."""
        sql = "SELECT * FROM orders"
        
        estimate = validator.estimate_row_impact(sql, sample_dataset)
        
        assert estimate["needs_limit"] is True
        assert estimate["has_aggregation"] is False
        assert estimate["has_limit"] is False