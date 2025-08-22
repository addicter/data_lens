"""SQL validation with sqlglot parsing, keyword blocking, and safety checks."""

import re
from typing import List, Optional, Dict, Any, Set
import sqlglot
from sqlglot import expressions as exp
from opentelemetry import trace
import structlog

from .config import settings
from .models import ValidationError, DatasetInfo, ColumnInfo

logger = structlog.get_logger(__name__)
tracer = trace.get_tracer(__name__)


# Blocked SQL keywords and patterns
BLOCKED_KEYWORDS = {
    "INSERT", "UPDATE", "DELETE", "DROP", "CREATE", "ALTER", "TRUNCATE",
    "MERGE", "REPLACE", "UPSERT", "CALL", "EXEC", "EXECUTE",
    "GRANT", "REVOKE", "COMMIT", "ROLLBACK", "SAVEPOINT",
    "LOCK", "UNLOCK", "SET", "SHOW", "DESCRIBE", "EXPLAIN"
}

# Allowed read-only operations
ALLOWED_STATEMENTS = {
    "SELECT", "WITH", "VALUES"
}

# Dangerous functions to block
BLOCKED_FUNCTIONS = {
    "LOAD_FILE", "INTO_OUTFILE", "DUMPFILE", "LOAD_DATA",
    "SYSTEM", "SHELL", "EVAL", "EXECUTE"
}


class SQLValidator:
    """Validates SQL queries for safety and correctness."""
    
    def __init__(self):
        self.dialect_map = {
            "postgresql": "postgres",
            "mysql": "mysql", 
            "bigquery": "bigquery",
            "snowflake": "snowflake",
            "sqlite": "sqlite"
        }
    
    def validate_sql(
        self,
        sql: str,
        dataset: DatasetInfo,
        dialect: str = None
    ) -> List[ValidationError]:
        """Comprehensive SQL validation."""
        if dialect is None:
            dialect = settings.default_dialect
            
        with tracer.start_as_current_span("validate_sql") as span:
            span.set_attribute("dialect", dialect)
            span.set_attribute("sql_length", len(sql))
            
            errors = []
            
            # Basic keyword validation
            errors.extend(self._validate_keywords(sql))
            
            # Parse with sqlglot
            try:
                parsed = self._parse_sql(sql, dialect)
                if parsed:
                    # AST-based validations
                    errors.extend(self._validate_ast(parsed))
                    errors.extend(self._validate_schema_references(parsed, dataset))
                    errors.extend(self._validate_limits(parsed))
                    errors.extend(self._validate_pii_access(parsed, dataset))
                else:
                    errors.append(ValidationError(
                        error_type="parse_error",
                        message="Unable to parse SQL query"
                    ))
            except Exception as e:
                errors.append(ValidationError(
                    error_type="parse_error",
                    message=f"SQL parsing failed: {str(e)}"
                ))
            
            span.set_attribute("validation_errors", len(errors))
            
            if errors:
                logger.warning("SQL validation failed", errors=[e.dict() for e in errors])
            else:
                logger.info("SQL validation passed")
            
            return errors
    
    def _validate_keywords(self, sql: str) -> List[ValidationError]:
        """Validate that SQL doesn't contain blocked keywords."""
        errors = []
        sql_upper = sql.upper()
        
        # Check for blocked keywords
        for keyword in BLOCKED_KEYWORDS:
            if re.search(rf'\b{keyword}\b', sql_upper):
                errors.append(ValidationError(
                    error_type="blocked_keyword",
                    message=f"Blocked keyword '{keyword}' found in query",
                    suggestion="Use only SELECT statements for data retrieval"
                ))
        
        # Check for blocked functions
        for func in BLOCKED_FUNCTIONS:
            if re.search(rf'\b{func}\s*\(', sql_upper):
                errors.append(ValidationError(
                    error_type="blocked_function",
                    message=f"Blocked function '{func}' found in query",
                    suggestion="Use only standard SQL functions for data analysis"
                ))
        
        return errors
    
    def _parse_sql(self, sql: str, dialect: str) -> Optional[exp.Expression]:
        """Parse SQL using sqlglot."""
        try:
            sqlglot_dialect = self.dialect_map.get(dialect, "postgres")
            return sqlglot.parse_one(sql, dialect=sqlglot_dialect)
        except Exception as e:
            logger.warning("sqlglot parsing failed", error=str(e))
            return None
    
    def _validate_ast(self, parsed: exp.Expression) -> List[ValidationError]:
        """Validate SQL AST for dangerous operations."""
        errors = []
        
        # Check statement type
        if not isinstance(parsed, (exp.Select, exp.With)):
            errors.append(ValidationError(
                error_type="invalid_statement",
                message=f"Only SELECT and WITH statements allowed, found: {type(parsed).__name__}",
                suggestion="Use SELECT statements to retrieve data"
            ))
        
        # Check for subqueries with modifications
        for node in parsed.walk():
            if isinstance(node, (exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter)):
                errors.append(ValidationError(
                    error_type="modification_statement",
                    message=f"Data modification statement found: {type(node).__name__}",
                    suggestion="Use only SELECT statements"
                ))
        
        return errors
    
    def _validate_schema_references(
        self,
        parsed: exp.Expression,
        dataset: DatasetInfo
    ) -> List[ValidationError]:
        """Validate that all table and column references exist in schema."""
        errors = []
        
        # Get all column names from dataset
        valid_columns = {col.name.lower() for col in dataset.columns}
        valid_tables = {dataset.table_name.lower(), dataset.name.lower()}
        
        # Extract table references
        for table in parsed.find_all(exp.Table):
            table_name = table.name.lower()
            if table_name not in valid_tables:
                errors.append(ValidationError(
                    error_type="invalid_table",
                    message=f"Table '{table.name}' not found in dataset",
                    suggestion=f"Use table '{dataset.table_name}' instead"
                ))
        
        # Extract column references
        for column in parsed.find_all(exp.Column):
            col_name = column.name.lower()
            if col_name not in valid_columns and col_name not in ["*"]:
                # Find closest match
                closest = self._find_closest_column(col_name, valid_columns)
                suggestion = f"Did you mean '{closest}'?" if closest else "Check available columns in schema"
                
                errors.append(ValidationError(
                    error_type="invalid_column",
                    message=f"Column '{column.name}' not found in dataset",
                    suggestion=suggestion
                ))
        
        return errors
    
    def _validate_limits(self, parsed: exp.Expression) -> List[ValidationError]:
        """Validate that appropriate limits are applied."""
        errors = []
        
        # Check if query has LIMIT
        has_limit = bool(parsed.find(exp.Limit))
        
        # Check if query has aggregation
        has_aggregation = bool(
            parsed.find(exp.Group) or
            any(parsed.find_all(exp.AggFunc)) or
            any(parsed.find_all(exp.Window))
        )
        
        if not has_limit and not has_aggregation:
            errors.append(ValidationError(
                error_type="missing_limit",
                message="Query must include LIMIT clause when not using aggregation",
                suggestion=f"Add 'LIMIT {settings.max_rows}' to your query"
            ))
        
        # Check limit value if present
        limit_node = parsed.find(exp.Limit)
        if limit_node and limit_node.expression:
            try:
                limit_value = int(limit_node.expression.this)
                if limit_value > settings.max_rows:
                    errors.append(ValidationError(
                        error_type="limit_too_high",
                        message=f"LIMIT {limit_value} exceeds maximum allowed {settings.max_rows}",
                        suggestion=f"Use LIMIT {settings.max_rows} or add aggregation to reduce rows"
                    ))
            except (ValueError, AttributeError):
                pass  # Couldn't parse limit value
        
        return errors
    
    def _validate_pii_access(
        self,
        parsed: exp.Expression,
        dataset: DatasetInfo
    ) -> List[ValidationError]:
        """Validate that PII columns are not accessed."""
        errors = []
        
        if not settings.pii_columns:
            return errors
        
        pii_columns_lower = {col.lower() for col in settings.pii_columns}
        
        # Check column references
        for column in parsed.find_all(exp.Column):
            col_name = column.name.lower()
            if col_name in pii_columns_lower:
                errors.append(ValidationError(
                    error_type="pii_access",
                    message=f"Access to PII column '{column.name}' is not allowed",
                    suggestion="Remove PII columns from your query"
                ))
        
        return errors
    
    def _find_closest_column(self, target: str, valid_columns: Set[str]) -> Optional[str]:
        """Find the closest matching column name."""
        target_lower = target.lower()
        
        # Exact match
        if target_lower in valid_columns:
            return target_lower
        
        # Substring matches
        candidates = []
        for col in valid_columns:
            if target_lower in col or col in target_lower:
                candidates.append(col)
        
        if candidates:
            # Return shortest match (likely most relevant)
            return min(candidates, key=len)
        
        # Fuzzy matching (simple Levenshtein-like)
        best_match = None
        best_score = float('inf')
        
        for col in valid_columns:
            score = self._simple_edit_distance(target_lower, col)
            if score < best_score and score <= 3:  # Only suggest if reasonably close
                best_score = score
                best_match = col
        
        return best_match
    
    def _simple_edit_distance(self, s1: str, s2: str) -> int:
        """Simple edit distance calculation."""
        if len(s1) < len(s2):
            return self._simple_edit_distance(s2, s1)
        
        if len(s2) == 0:
            return len(s1)
        
        previous_row = list(range(len(s2) + 1))
        for i, c1 in enumerate(s1):
            current_row = [i + 1]
            for j, c2 in enumerate(s2):
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (c1 != c2)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row
        
        return previous_row[-1]
    
    def inject_safety_limit(self, sql: str, max_rows: int = None) -> str:
        """Inject or modify LIMIT clause for safety."""
        if max_rows is None:
            max_rows = settings.max_rows
        
        try:
            parsed = sqlglot.parse_one(sql, dialect=self.dialect_map.get(settings.default_dialect, "postgres"))
            
            # Check if already has limit
            limit_node = parsed.find(exp.Limit)
            if limit_node:
                # Update existing limit if too high
                try:
                    current_limit = int(limit_node.expression.this)
                    if current_limit > max_rows:
                        limit_node.expression.this = str(max_rows)
                        return parsed.sql(dialect=settings.default_dialect)
                except (ValueError, AttributeError):
                    pass
                
                return sql  # Keep existing limit
            
            # Add limit if no aggregation
            has_aggregation = bool(
                parsed.find(exp.Group) or
                any(parsed.find_all(exp.AggFunc)) or
                any(parsed.find_all(exp.Window))
            )
            
            if not has_aggregation:
                # Add LIMIT clause
                parsed = parsed.limit(max_rows)
                return parsed.sql(dialect=settings.default_dialect)
            
            return sql
            
        except Exception as e:
            logger.warning("Failed to inject safety limit", error=str(e))
            # Fallback: simple string append
            if "LIMIT" not in sql.upper():
                return f"{sql.rstrip(';')} LIMIT {max_rows}"
            return sql
    
    def normalize_sql(self, sql: str, dialect: str = None) -> str:
        """Normalize SQL formatting and dialect."""
        if dialect is None:
            dialect = settings.default_dialect
            
        try:
            sqlglot_dialect = self.dialect_map.get(dialect, "postgres")
            parsed = sqlglot.parse_one(sql, dialect=sqlglot_dialect)
            return parsed.sql(dialect=sqlglot_dialect, pretty=True)
        except Exception as e:
            logger.warning("SQL normalization failed", error=str(e))
            return sql.strip()
    
    def extract_table_names(self, sql: str) -> List[str]:
        """Extract all table names referenced in the SQL."""
        try:
            parsed = sqlglot.parse_one(sql)
            tables = []
            for table in parsed.find_all(exp.Table):
                tables.append(table.name)
            return tables
        except Exception:
            # Fallback regex
            pattern = r'\bFROM\s+(\w+)|\bJOIN\s+(\w+)'
            matches = re.findall(pattern, sql, re.IGNORECASE)
            return [match[0] or match[1] for match in matches if match[0] or match[1]]
    
    def extract_column_names(self, sql: str) -> List[str]:
        """Extract all column names referenced in the SQL."""
        try:
            parsed = sqlglot.parse_one(sql)
            columns = []
            for column in parsed.find_all(exp.Column):
                if column.name != "*":
                    columns.append(column.name)
            return list(set(columns))  # Remove duplicates
        except Exception:
            # Fallback: simple regex (less accurate)
            pattern = r'\b(\w+)\s*[=<>!]|\bSELECT\s+([^FROM]+)'
            matches = re.findall(pattern, sql, re.IGNORECASE)
            columns = []
            for match in matches:
                if match[0]:
                    columns.append(match[0])
                elif match[1]:
                    # Parse SELECT clause
                    select_part = match[1].strip()
                    col_matches = re.findall(r'\b(\w+)\b', select_part)
                    columns.extend(col_matches)
            return list(set(columns))
    
    def estimate_row_impact(self, sql: str, dataset: DatasetInfo) -> Dict[str, Any]:
        """Estimate the number of rows the query might return."""
        try:
            parsed = sqlglot.parse_one(sql)
            
            # Check for aggregation
            has_group_by = bool(parsed.find(exp.Group))
            has_agg_func = bool(any(parsed.find_all(exp.AggFunc)))
            has_window = bool(any(parsed.find_all(exp.Window)))
            
            # Check for LIMIT
            limit_node = parsed.find(exp.Limit)
            explicit_limit = None
            if limit_node and limit_node.expression:
                try:
                    explicit_limit = int(limit_node.expression.this)
                except (ValueError, AttributeError):
                    pass
            
            # Estimate based on query structure
            if explicit_limit:
                estimated_rows = explicit_limit
                confidence = "high"
            elif has_group_by:
                # Estimate based on GROUP BY cardinality
                group_columns = self._extract_group_by_columns(parsed)
                estimated_rows = self._estimate_group_cardinality(group_columns, dataset)
                confidence = "medium"
            elif has_agg_func and not has_group_by:
                # Single aggregation row
                estimated_rows = 1
                confidence = "high"
            else:
                # Full table scan
                estimated_rows = dataset.row_count or settings.max_rows
                confidence = "low"
            
            return {
                "estimated_rows": estimated_rows,
                "confidence": confidence,
                "has_aggregation": has_group_by or has_agg_func,
                "has_limit": explicit_limit is not None,
                "needs_limit": not (has_group_by or has_agg_func) and explicit_limit is None
            }
            
        except Exception as e:
            logger.warning("Row impact estimation failed", error=str(e))
            return {
                "estimated_rows": settings.max_rows,
                "confidence": "unknown",
                "has_aggregation": False,
                "has_limit": False,
                "needs_limit": True
            }
    
    def _extract_group_by_columns(self, parsed: exp.Expression) -> List[str]:
        """Extract GROUP BY column names."""
        group_node = parsed.find(exp.Group)
        if not group_node:
            return []
        
        columns = []
        for expr in group_node.expressions:
            if isinstance(expr, exp.Column):
                columns.append(expr.name)
        
        return columns
    
    def _estimate_group_cardinality(
        self,
        group_columns: List[str],
        dataset: DatasetInfo
    ) -> int:
        """Estimate cardinality of GROUP BY columns."""
        if not group_columns:
            return 1
        
        # Find columns in dataset
        total_cardinality = 1
        for col_name in group_columns:
            for col in dataset.columns:
                if col.name.lower() == col_name.lower():
                    if col.unique_count:
                        total_cardinality *= min(col.unique_count, 1000)  # Cap at reasonable number
                    else:
                        # Estimate based on column type
                        if col.semantic_type.value == "temporal":
                            total_cardinality *= 365  # Days in year
                        elif col.semantic_type.value == "categorical":
                            total_cardinality *= 50   # Reasonable category count
                        else:
                            total_cardinality *= 100  # Conservative estimate
                    break
        
        return min(total_cardinality, settings.max_rows)
    
    def suggest_query_improvements(self, sql: str, dataset: DatasetInfo) -> List[str]:
        """Suggest improvements for the SQL query."""
        suggestions = []
        
        try:
            parsed = sqlglot.parse_one(sql)
            
            # Check for missing indexes (based on WHERE clauses)
            where_columns = []
            for where in parsed.find_all(exp.Where):
                for column in where.find_all(exp.Column):
                    where_columns.append(column.name)
            
            if where_columns:
                suggestions.append(f"Consider indexing columns used in WHERE clause: {', '.join(set(where_columns))}")
            
            # Check for cartesian products
            joins = list(parsed.find_all(exp.Join))
            tables = list(parsed.find_all(exp.Table))
            
            if len(tables) > 1 and not joins:
                suggestions.append("Multiple tables detected without explicit JOINs - ensure this is intentional to avoid cartesian products")
            
            # Check for SELECT *
            if parsed.find(exp.Star):
                suggestions.append("Consider selecting specific columns instead of * for better performance")
            
            # Check for ORDER BY without LIMIT
            has_order = bool(parsed.find(exp.Order))
            has_limit = bool(parsed.find(exp.Limit))
            
            if has_order and not has_limit:
                suggestions.append("ORDER BY without LIMIT may be expensive - consider adding LIMIT")
            
        except Exception as e:
            logger.warning("Failed to generate query suggestions", error=str(e))
        
        return suggestions


# Global validator instance
sql_validator = SQLValidator()


def validate_and_enhance_sql(
    sql: str,
    dataset: DatasetInfo,
    dialect: str = None
) -> tuple[str, List[ValidationError], List[str]]:
    """Validate SQL and enhance with safety measures."""
    
    # Validate original SQL
    validation_errors = sql_validator.validate_sql(sql, dataset, dialect)
    
    if validation_errors:
        return sql, validation_errors, []
    
    # Enhance SQL with safety measures
    enhanced_sql = sql_validator.inject_safety_limit(sql)
    enhanced_sql = sql_validator.normalize_sql(enhanced_sql, dialect)
    
    # Get suggestions
    suggestions = sql_validator.suggest_query_improvements(enhanced_sql, dataset)
    
    return enhanced_sql, [], suggestions


def is_sql_safe(sql: str) -> bool:
    """Quick check if SQL is safe (read-only)."""
    sql_upper = sql.upper().strip()
    
    # Check for any blocked keywords
    for keyword in BLOCKED_KEYWORDS:
        if re.search(rf'\b{keyword}\b', sql_upper):
            return False
    
    # Must start with SELECT or WITH
    if not (sql_upper.startswith("SELECT") or sql_upper.startswith("WITH")):
        return False
    
    return True