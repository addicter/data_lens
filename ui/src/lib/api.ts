/**
 * Typed API client for the visualization system backend.
 */

import axios, { AxiosInstance, AxiosResponse } from 'axios';

// Types matching the backend Pydantic models
export interface PromptRequest {
  prompt: string;
  dataset_id?: number;
  dataset_name?: string;
  context?: Record<string, any>;
  chart_preferences?: Record<string, any>;
}

export interface ChartSuggestion {
  type: string;
  reasoning: string;
  confidence: number;
  vega_lite_spec: VegaLiteSpec;
  fields: Record<string, string>;
}

export interface VegaLiteSpec {
  $schema: string;
  description?: string;
  data: Record<string, any>;
  mark: string | Record<string, any>;
  encoding: Record<string, any>;
  width?: number;
  height?: number;
  title?: string | Record<string, any>;
  config?: Record<string, any>;
}

export interface PromptResponse {
  sql: string;
  reasoning: string;
  data_preview: Record<string, any>[];
  chart: ChartSuggestion;
  execution_time_ms: number;
  cached: boolean;
  dataset_info: DatasetInfo;
}

export interface DatasetInfo {
  id: number;
  name: string;
  table_name: string;
  schema_name?: string;
  database_id: number;
  description?: string;
  columns: ColumnInfo[];
  metrics: Record<string, any>[];
  filters: Record<string, any>[];
}

export interface ColumnInfo {
  name: string;
  type: string;
  semantic_type: string;
  nullable: boolean;
  primary_key: boolean;
  foreign_key?: string;
  description?: string;
  sample_values: any[];
  unique_count?: number;
  min_value?: any;
  max_value?: any;
}

export interface PublishRequest {
  sql: string;
  chart_spec: VegaLiteSpec;
  dataset_id: number;
  title: string;
  description?: string;
  dashboard_id?: number;
}

export interface PublishResponse {
  slice_id: number;
  permalink: string;
  title: string;
  created: boolean;
}

export interface HealthResponse {
  status: string;
  timestamp: string;
  version: string;
  dependencies: Record<string, string>;
}

export interface ValidationResponse {
  valid: boolean;
  enhanced_sql: string;
  errors: ValidationError[];
  suggestions: string[];
  is_safe: boolean;
}

export interface ValidationError {
  error_type: string;
  message: string;
  line?: number;
  column?: number;
  suggestion?: string;
}

export interface SystemStats {
  cache: {
    connected: boolean;
    hits: number;
    misses: number;
    hit_rate: number;
    total_keys: number;
    memory_usage?: string;
  };
  connections: Record<string, any>;
  schema: {
    datasets_count: number;
    total_columns: number;
    indexed: boolean;
  };
  settings: {
    llm_provider: string;
    default_dialect: string;
    max_rows: number;
    max_execution_time: number;
  };
}

export interface ExplainResponse {
  sql: string;
  explanation: string;
  dataset_name: string;
}

export interface RefineResponse {
  original_sql: string;
  refined_sql: string;
  reasoning: string;
  changes: string[];
  suggestions: string[];
}

class APIClient {
  private client: AxiosInstance;

  constructor(baseURL: string = '/api') {
    this.client = axios.create({
      baseURL,
      timeout: 30000,
      headers: {
        'Content-Type': 'application/json',
      },
    });

    // Add request interceptor for logging
    this.client.interceptors.request.use(
      (config) => {
        console.log(`API Request: ${config.method?.toUpperCase()} ${config.url}`);
        return config;
      },
      (error) => {
        console.error('API Request Error:', error);
        return Promise.reject(error);
      }
    );

    // Add response interceptor for error handling
    this.client.interceptors.response.use(
      (response) => {
        console.log(`API Response: ${response.status} ${response.config.url}`);
        return response;
      },
      (error) => {
        console.error('API Response Error:', error.response?.data || error.message);
        return Promise.reject(error);
      }
    );
  }

  // Health check
  async health(): Promise<HealthResponse> {
    const response: AxiosResponse<HealthResponse> = await this.client.get('/health');
    return response.data;
  }

  // Main prompt processing
  async askQuestion(request: PromptRequest): Promise<PromptResponse> {
    const response: AxiosResponse<PromptResponse> = await this.client.post('/ask', request);
    return response.data;
  }

  // Publish chart to Superset
  async publishChart(request: PublishRequest): Promise<PublishResponse> {
    const response: AxiosResponse<PublishResponse> = await this.client.post('/publish', request);
    return response.data;
  }

  // List available datasets
  async listDatasets(): Promise<{ datasets: DatasetInfo[]; total_count: number }> {
    const response = await this.client.get('/datasets');
    return response.data;
  }

  // Get dataset schema
  async getDatasetSchema(datasetId: number): Promise<{ dataset: DatasetInfo; schema_hash: string; cached: boolean }> {
    const response = await this.client.get(`/schema/${datasetId}`);
    return response.data;
  }

  // Validate SQL
  async validateSQL(sql: string, datasetId: number): Promise<ValidationResponse> {
    const response: AxiosResponse<ValidationResponse> = await this.client.post('/validate', null, {
      params: { sql, dataset_id: datasetId }
    });
    return response.data;
  }

  // Explain SQL
  async explainSQL(sql: string, datasetId: number): Promise<ExplainResponse> {
    const response: AxiosResponse<ExplainResponse> = await this.client.post('/explain', null, {
      params: { sql, dataset_id: datasetId }
    });
    return response.data;
  }

  // Refine SQL
  async refineSQL(originalSQL: string, refinement: string, datasetId: number): Promise<RefineResponse> {
    const response: AxiosResponse<RefineResponse> = await this.client.post('/refine', null, {
      params: { original_sql: originalSQL, refinement, dataset_id: datasetId }
    });
    return response.data;
  }

  // Get system statistics
  async getStats(): Promise<SystemStats> {
    const response: AxiosResponse<SystemStats> = await this.client.get('/stats');
    return response.data;
  }

  // Refresh dataset schema
  async refreshDataset(datasetId: number): Promise<{ status: string; message: string }> {
    const response = await this.client.post(`/refresh/${datasetId}`);
    return response.data;
  }
}

// Global API client instance
export const apiClient = new APIClient();

// Helper functions for common operations
export const useAPIError = (error: any): string => {
  if (error.response?.data?.detail) {
    return error.response.data.detail;
  }
  if (error.response?.data?.error) {
    return error.response.data.error;
  }
  if (error.message) {
    return error.message;
  }
  return 'An unexpected error occurred';
};

export const formatExecutionTime = (ms: number): string => {
  if (ms < 1000) {
    return `${Math.round(ms)}ms`;
  }
  return `${(ms / 1000).toFixed(1)}s`;
};

export const formatRowCount = (count: number): string => {
  if (count < 1000) {
    return count.toString();
  }
  if (count < 1000000) {
    return `${(count / 1000).toFixed(1)}K`;
  }
  return `${(count / 1000000).toFixed(1)}M`;
};