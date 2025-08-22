#!/bin/bash

# Test runner script for the Advanced Visualization System

set -e

echo "🧪 Running Advanced Visualization System Tests"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${2}${1}${NC}"
}

# Backend tests
echo ""
print_status "📋 Running Backend Tests..." $YELLOW
cd api

if [ -f "requirements.txt" ]; then
    echo "Installing backend dependencies..."
    pip install -r requirements.txt > /dev/null 2>&1
fi

echo "Running pytest..."
if pytest -v --tb=short; then
    print_status "✅ Backend tests passed!" $GREEN
else
    print_status "❌ Backend tests failed!" $RED
    BACKEND_FAILED=1
fi

cd ..

# Frontend tests
echo ""
print_status "📋 Running Frontend Tests..." $YELLOW
cd ui

if [ -f "package.json" ]; then
    echo "Installing frontend dependencies..."
    npm ci > /dev/null 2>&1
fi

echo "Running Vitest..."
if npm run test -- --run; then
    print_status "✅ Frontend tests passed!" $GREEN
else
    print_status "❌ Frontend tests failed!" $RED
    FRONTEND_FAILED=1
fi

cd ..

# E2E tests (only if services are running)
echo ""
print_status "📋 Checking for E2E Tests..." $YELLOW

if curl -f http://localhost:5173 > /dev/null 2>&1 && curl -f http://localhost:8000/health > /dev/null 2>&1; then
    echo "Services are running, executing E2E tests..."
    cd ui
    
    if npx playwright test; then
        print_status "✅ E2E tests passed!" $GREEN
    else
        print_status "❌ E2E tests failed!" $RED
        E2E_FAILED=1
    fi
    
    cd ..
else
    print_status "⚠️  Services not running, skipping E2E tests" $YELLOW
    echo "   Start services with: docker compose up -d"
fi

# Summary
echo ""
echo "📊 Test Summary:"
if [ -z "$BACKEND_FAILED" ]; then
    print_status "  Backend: ✅ Passed" $GREEN
else
    print_status "  Backend: ❌ Failed" $RED
fi

if [ -z "$FRONTEND_FAILED" ]; then
    print_status "  Frontend: ✅ Passed" $GREEN
else
    print_status "  Frontend: ❌ Failed" $RED
fi

if [ -n "$E2E_FAILED" ]; then
    print_status "  E2E: ❌ Failed" $RED
elif curl -f http://localhost:5173 > /dev/null 2>&1; then
    print_status "  E2E: ✅ Passed" $GREEN
else
    print_status "  E2E: ⚠️  Skipped" $YELLOW
fi

# Exit with error if any tests failed
if [ -n "$BACKEND_FAILED" ] || [ -n "$FRONTEND_FAILED" ] || [ -n "$E2E_FAILED" ]; then
    echo ""
    print_status "❌ Some tests failed!" $RED
    exit 1
else
    echo ""
    print_status "🎉 All tests passed!" $GREEN
    exit 0
fi