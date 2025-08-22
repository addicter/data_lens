# Advanced Visualization System

A production-ready, prompt-based visualization system that integrates LLMs with Apache Superset to turn natural-language questions into SQL and publish charts to Superset.

## 🚀 Features

- **Natural Language to SQL**: Convert plain English questions into safe, optimized SQL queries
- **Multi-Provider LLM Support**: Works with OpenAI, Anthropic Claude, or local Ollama
- **Smart Chart Suggestions**: Automatically suggests appropriate chart types based on data shape
- **Superset Integration**: Publish charts directly to Apache Superset dashboards
- **Interactive Visualizations**: Render charts inline with Vega-Lite
- **Schema Intelligence**: FAISS-powered semantic search over database schemas
- **Production Ready**: Redis caching, OpenTelemetry observability, comprehensive validation

## 🏗️ Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   React UI      │    │   FastAPI       │    │   Apache        │
│   (TypeScript)  │◄──►│   Backend       │◄──►│   Superset      │
│                 │    │   (Python)      │    │                 │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                              │
                              ▼
                       ┌─────────────────┐    ┌─────────────────┐
                       │   Data          │    │   LLM Provider  │
                       │   Warehouse     │    │   (OpenAI/      │
                       │   (PostgreSQL)  │    │   Anthropic/    │
                       │                 │    │   Ollama)       │
                       └─────────────────┘    └─────────────────┘
                              │
                              ▼
                       ┌─────────────────┐
                       │   Redis Cache   │
                       │   + FAISS       │
                       │   Embeddings    │
                       └─────────────────┘
```

## 🚀 Quick Start

### Prerequisites

- Docker & Docker Compose
- Apache Superset instance (optional, for publishing)
- LLM API key (OpenAI, Anthropic, or local Ollama)
- PostgreSQL database (or other supported warehouse)

### 1. Clone and Setup

```bash
git clone <repository-url>
cd advanced-visualization-system
```

### 2. Configure Environment

```bash
cp infra/dev.env.example .env
```

Edit `.env` with your configuration:

```bash
# Required: Database connection
WAREHOUSE_DSN=postgresql://user:password@localhost:5432/your_database

# Required: LLM Provider (choose one)
LLM_PROVIDER=openai
OPENAI_API_KEY=your_openai_api_key_here

# Optional: Superset integration
SUPERSET_HOST=http://localhost:8088
SUPERSET_TOKEN=your_superset_access_token

# Optional: Redis (uses Docker service if not specified)
REDIS_URL=redis://localhost:6379/0
```

### 3. Start the System

```bash
docker compose up --build
```

This will start:
- **API**: http://localhost:8000
- **UI**: http://localhost:5173  
- **Redis**: localhost:6379

### 4. Try It Out

1. Open http://localhost:5173 in your browser
2. Select a dataset from the dropdown
3. Try these example prompts:

```
"Monthly revenue for the last 12 months"
"Top 10 customers by total orders"
"Weekly active users with 4-week moving average"
"Daily sales by region, last 30 days, stacked bar"
"Distribution of order amounts as histogram"
```

4. View the generated chart and optionally publish to Superset

## 📖 Usage Examples

### Basic Time Series
```
"Show me daily sales for the last 30 days"
```
→ Generates line chart with date on x-axis, sales on y-axis

### Comparative Analysis
```
"Monthly GMV by region, last 6 months, stacked bar"
```
→ Generates stacked bar chart with months and regions

### Top-N Analysis
```
"Top 10 products by revenue this quarter"
```
→ Generates bar chart with products ranked by revenue

### Moving Averages
```
"Weekly active users with 4-week moving average"
```
→ Generates line chart with trend line overlay

## 🔧 Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `WAREHOUSE_DSN` | Database connection string | Required |
| `LLM_PROVIDER` | LLM provider (openai/anthropic/ollama) | `openai` |
| `OPENAI_API_KEY` | OpenAI API key | Required if using OpenAI |
| `ANTHROPIC_API_KEY` | Anthropic API key | Required if using Anthropic |
| `SUPERSET_HOST` | Superset instance URL | `http://localhost:8088` |
| `SUPERSET_TOKEN` | Superset access token | Optional |
| `REDIS_URL` | Redis connection string | `redis://localhost:6379/0` |
| `MAX_ROWS` | Maximum rows per query | `5000` |
| `MAX_EXECUTION_TIME` | Query timeout (seconds) | `30` |
| `DEFAULT_DIALECT` | SQL dialect | `postgresql` |

### LLM Provider Setup

#### OpenAI
```bash
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...
```

#### Anthropic Claude
```bash
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...
```

#### Local Ollama
```bash
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
```

### Superset Integration

1. Get your Superset access token:
   ```bash
   curl -X POST http://localhost:8088/api/v1/security/login \
     -H "Content-Type: application/json" \
     -d '{"username": "admin", "password": "admin", "provider": "db"}'
   ```

2. Add to `.env`:
   ```bash
   SUPERSET_HOST=http://localhost:8088
   SUPERSET_TOKEN=your_access_token_here
   ```

## 🏗️ Development

### Backend Development

```bash
cd api
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

### Frontend Development

```bash
cd ui
npm install
npm run dev
```

### Running Tests

```bash
# Backend tests
cd api
pytest

# Frontend tests
cd ui
npm run test

# E2E tests
npm run test:e2e
```

## 📊 Supported Chart Types

| Chart Type | Use Case | Example Prompt |
|------------|----------|----------------|
| **Line** | Time series, trends | "Revenue over time" |
| **Bar** | Categorical comparisons | "Sales by product category" |
| **Stacked Bar** | Multi-dimensional categories | "Revenue by region and month" |
| **Area** | Cumulative trends | "Cumulative user signups" |
| **Scatter** | Correlation analysis | "Price vs. quantity relationship" |
| **Pie** | Proportional breakdowns | "Market share by competitor" |
| **Histogram** | Distributions | "Distribution of order values" |

## 🔒 Security Features

- **Read-Only SQL**: All queries are validated to prevent data modification
- **Schema Validation**: Prevents access to non-existent tables/columns
- **PII Protection**: Configurable blocking of sensitive columns
- **Query Limits**: Automatic row limits to prevent expensive queries
- **SQL Injection Prevention**: AST-based validation using sqlglot
- **Rate Limiting**: Built-in retry logic with exponential backoff

## 🎯 API Endpoints

### Core Endpoints

- `POST /ask` - Convert prompt to SQL and generate chart
- `POST /publish` - Publish chart to Superset
- `GET /datasets` - List available datasets
- `GET /schema/{dataset_id}` - Get dataset schema
- `POST /validate` - Validate SQL query
- `POST /explain` - Explain SQL in natural language
- `POST /refine` - Refine existing SQL query

### Utility Endpoints

- `GET /health` - System health check
- `GET /stats` - System statistics
- `POST /refresh/{dataset_id}` - Refresh dataset schema

## 🔍 Example API Usage

### Ask a Question
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Monthly revenue for the last 12 months",
    "dataset_id": 1
  }'
```

### Publish to Superset
```bash
curl -X POST http://localhost:8000/publish \
  -H "Content-Type: application/json" \
  -d '{
    "sql": "SELECT month, SUM(revenue) FROM sales GROUP BY month",
    "chart_spec": {...},
    "dataset_id": 1,
    "title": "Monthly Revenue Trend"
  }'
```

## 🚨 Troubleshooting

### Common Issues

1. **"Dataset not found"**
   - Check that your database connection is working
   - Verify dataset exists and is accessible
   - Try refreshing the schema: `POST /refresh/{dataset_id}`

2. **"LLM API error"**
   - Verify your API key is correct
   - Check rate limits and quotas
   - Try switching to a different provider

3. **"SQL validation failed"**
   - The AI generated unsafe SQL - this is a safety feature
   - Try rephrasing your prompt to be more specific
   - Check that referenced columns exist in the schema

4. **"Superset publishing failed"**
   - Verify Superset is running and accessible
   - Check your access token is valid
   - Ensure the dataset exists in Superset

### Debug Mode

Enable debug logging:
```bash
DEBUG=true
LOG_LEVEL=DEBUG
docker compose up --build
```

### Health Check

Check system status:
```bash
curl http://localhost:8000/health
```

## 🧪 Testing

The system includes comprehensive tests:

- **Unit Tests**: Validation, SQL generation, chart inference
- **Integration Tests**: End-to-end API workflows  
- **E2E Tests**: Complete user journeys with Playwright

```bash
# Run all backend tests
cd api && pytest

# Run specific test categories
pytest tests/test_validator.py -v
pytest tests/test_charts.py -v

# Run frontend tests
cd ui && npm run test

# Run E2E tests
npm run test:e2e
```

## 📈 Performance

- **Caching**: Redis-based caching for schemas, SQL, and results
- **Connection Pooling**: SQLAlchemy connection pooling for database access
- **Async Processing**: FastAPI async endpoints for concurrent requests
- **Query Optimization**: Automatic LIMIT injection and aggregation preferences
- **Schema Indexing**: FAISS embeddings for fast schema search

## 🔧 Advanced Configuration

### Custom SQL Dialects

Add support for new SQL dialects by extending the few-shot examples in `api/sqlgen.py`:

```python
FEW_SHOT_EXAMPLES["your_dialect"] = """
EXAMPLE 1 - Time series:
User: "Daily sales last month"
Schema: sales table with date, amount
Response: {...}
"""
```

### Custom Chart Types

Extend chart generation in `api/charts.py`:

```python
def _create_custom_chart(self, mappings):
    return {
        "mark": {"type": "custom"},
        "encoding": {...}
    }
```

### PII Column Protection

Configure sensitive columns to block:

```bash
PII_COLUMNS=email,ssn,phone,credit_card,social_security
```

## 📝 License

MIT License - see LICENSE file for details.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Submit a pull request

## 📞 Support

- Check the troubleshooting section above
- Review logs with `docker compose logs api`
- Open an issue for bugs or feature requests