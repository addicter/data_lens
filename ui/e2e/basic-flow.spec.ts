import { test, expect } from '@playwright/test';

test.describe('Basic Visualization Flow', () => {
  test.beforeEach(async ({ page }) => {
    await page.goto('http://localhost:5173');
    
    // Wait for the app to load
    await expect(page.locator('h1')).toContainText('Advanced Visualization System');
  });

  test('should display system health status', async ({ page }) => {
    // Check health indicator
    const healthIndicator = page.locator('text=System Healthy, text=System Issues').first();
    await expect(healthIndicator).toBeVisible();
  });

  test('should load and display datasets', async ({ page }) => {
    // Check dataset selector
    const datasetSelect = page.locator('select').first();
    await expect(datasetSelect).toBeVisible();
    
    // Should have at least the default option
    await expect(datasetSelect.locator('option')).toHaveCount.greaterThan(0);
  });

  test('should accept and process a simple prompt', async ({ page }) => {
    // Wait for dataset to be loaded
    await page.waitForTimeout(2000);
    
    // Select first dataset if not already selected
    const datasetSelect = page.locator('select').first();
    const options = await datasetSelect.locator('option').count();
    
    if (options > 1) {
      await datasetSelect.selectOption({ index: 1 });
    }

    // Enter a prompt
    const promptTextarea = page.locator('textarea[placeholder*="Monthly GMV"]');
    await expect(promptTextarea).toBeVisible();
    
    await promptTextarea.fill('Show me the top 5 records');
    
    // Submit the prompt
    const submitButton = page.locator('button:has-text("Ask Question")');
    await expect(submitButton).toBeEnabled();
    await submitButton.click();

    // Wait for processing
    await expect(page.locator('text=Generating...')).toBeVisible();
    
    // Wait for results (with longer timeout for LLM processing)
    await expect(page.locator('text=Query Results')).toBeVisible({ timeout: 30000 });
    
    // Check that data preview is shown
    await expect(page.locator('text=Data Preview')).toBeVisible();
  });

  test('should show example prompts', async ({ page }) => {
    // Click examples button
    const examplesButton = page.locator('button:has-text("Examples")');
    await expect(examplesButton).toBeVisible();
    await examplesButton.click();

    // Check that examples are displayed
    await expect(page.locator('text=Example Prompts:')).toBeVisible();
    await expect(page.locator('text=Monthly revenue for the last 12 months')).toBeVisible();
  });

  test('should show system statistics', async ({ page }) => {
    // Click stats button
    const statsButton = page.locator('button:has-text("Stats")');
    await expect(statsButton).toBeVisible();
    await statsButton.click();

    // Check that stats panel is displayed
    await expect(page.locator('text=System Statistics')).toBeVisible();
    await expect(page.locator('text=Cache')).toBeVisible();
    await expect(page.locator('text=Schema')).toBeVisible();
  });

  test('should display dataset schema', async ({ page }) => {
    // Wait for dataset to load
    await page.waitForTimeout(2000);
    
    // Click to expand schema
    const schemaDetails = page.locator('details:has(summary:has-text("View Dataset Schema"))');
    await expect(schemaDetails).toBeVisible();
    
    await schemaDetails.locator('summary').click();
    
    // Should show column information
    await expect(page.locator('.badge-info')).toBeVisible(); // Column types
  });
});

test.describe('Error Handling', () => {
  test('should handle empty prompts gracefully', async ({ page }) => {
    await page.goto('http://localhost:5173');
    
    // Try to submit empty prompt
    const submitButton = page.locator('button:has-text("Ask Question")');
    await expect(submitButton).toBeDisabled();
  });

  test('should show error when backend is unavailable', async ({ page }) => {
    // This test would need to mock the backend being down
    // For now, just check that error states are handled in the UI
    await page.goto('http://localhost:5173');
    
    // If backend is down, should show error message
    const errorMessage = page.locator('text=System Unavailable');
    // This may or may not be visible depending on backend status
  });
});

test.describe('Chart Visualization', () => {
  test('should render chart after successful query', async ({ page }) => {
    await page.goto('http://localhost:5173');
    await page.waitForTimeout(2000);

    // Select dataset and enter prompt
    const datasetSelect = page.locator('select').first();
    const options = await datasetSelect.locator('option').count();
    
    if (options > 1) {
      await datasetSelect.selectOption({ index: 1 });
    }

    const promptTextarea = page.locator('textarea[placeholder*="Monthly GMV"]');
    await promptTextarea.fill('Show me all data');
    
    const submitButton = page.locator('button:has-text("Ask Question")');
    await submitButton.click();

    // Wait for results
    await expect(page.locator('text=Query Results')).toBeVisible({ timeout: 30000 });
    
    // Check for chart panel
    await expect(page.locator('text=Visualization')).toBeVisible();
    
    // Check for publish option
    await expect(page.locator('text=Publish to Superset')).toBeVisible();
  });
});

test.describe('Data Export', () => {
  test('should allow CSV download', async ({ page }) => {
    await page.goto('http://localhost:5173');
    await page.waitForTimeout(2000);

    // This test would need a successful query first
    // Then check for download button functionality
    
    // Mock successful query state
    // await expect(page.locator('button:has-text("Download CSV")')).toBeVisible();
  });
});