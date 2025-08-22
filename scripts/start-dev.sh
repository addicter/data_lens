#!/bin/bash

# Development startup script for the Advanced Visualization System

set -e

echo "🚀 Starting Advanced Visualization System in Development Mode"

# Check if .env exists
if [ ! -f .env ]; then
    echo "📝 Creating .env file from template..."
    cp infra/dev.env.example .env
    echo "⚠️  Please edit .env file with your actual configuration before proceeding"
    exit 1
fi

# Check if Docker is running
if ! docker info > /dev/null 2>&1; then
    echo "❌ Docker is not running. Please start Docker first."
    exit 1
fi

echo "🔧 Starting services with Docker Compose..."
docker compose up --build -d

echo "⏳ Waiting for services to be ready..."
sleep 10

# Check service health
echo "🔍 Checking service health..."

# Check API health
if curl -f http://localhost:8000/health > /dev/null 2>&1; then
    echo "✅ API is healthy"
else
    echo "❌ API is not responding"
fi

# Check UI
if curl -f http://localhost:5173 > /dev/null 2>&1; then
    echo "✅ UI is accessible"
else
    echo "❌ UI is not responding"
fi

# Check Redis
if docker exec viz-redis redis-cli ping > /dev/null 2>&1; then
    echo "✅ Redis is running"
else
    echo "❌ Redis is not responding"
fi

echo ""
echo "🎉 System is ready!"
echo ""
echo "📊 Access the visualization system:"
echo "   UI:  http://localhost:5173"
echo "   API: http://localhost:8000"
echo "   Docs: http://localhost:8000/docs"
echo ""
echo "🔧 Useful commands:"
echo "   View logs:     docker compose logs -f"
echo "   Stop services: docker compose down"
echo "   Run tests:     ./scripts/run-tests.sh"
echo ""
echo "💡 Example prompts to try:"
echo "   - Monthly revenue for the last 12 months"
echo "   - Top 10 customers by total orders"
echo "   - Weekly active users with 4-week moving average"