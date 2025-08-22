import React, { useState, useEffect } from 'react';
import { useQuery } from 'react-query';
import toast from 'react-hot-toast';
import { Activity, Database, Settings, HelpCircle } from 'lucide-react';

import { apiClient, useAPIError, DatasetInfo, PromptResponse } from './lib/api';
import PromptBox from './components/PromptBox';
import DataPreview from './components/DataPreview';
import VegaPanel from './components/VegaPanel';
import PublishToSuperset from './components/PublishToSuperset';

function App() {
  const [selectedDataset, setSelectedDataset] = useState<DatasetInfo | null>(null);
  const [currentResult, setCurrentResult] = useState<PromptResponse | null>(null);
  const [showStats, setShowStats] = useState(false);

  // Fetch health status
  const { data: healthData, isError: healthError } = useQuery(
    'health',
    () => apiClient.health(),
    {
      refetchInterval: 30000, // Check every 30 seconds
      onError: (error) => {
        console.error('Health check failed:', error);
      },
    }
  );

  // Fetch available datasets
  const { data: datasetsData, isLoading: datasetsLoading } = useQuery(
    'datasets',
    () => apiClient.listDatasets(),
    {
      onError: (error) => {
        toast.error(`Failed to load datasets: ${useAPIError(error)}`);
      },
    }
  );

  // Fetch system stats
  const { data: statsData } = useQuery(
    'stats',
    () => apiClient.getStats(),
    {
      enabled: showStats,
      refetchInterval: showStats ? 10000 : false,
    }
  );

  // Auto-select first dataset if none selected
  useEffect(() => {
    if (!selectedDataset && datasetsData?.datasets?.length > 0) {
      setSelectedDataset(datasetsData.datasets[0]);
    }
  }, [datasetsData, selectedDataset]);

  const handlePromptSubmit = (result: PromptResponse) => {
    setCurrentResult(result);
    toast.success('Query executed successfully!');
  };

  const handlePublishSuccess = (response: any) => {
    toast.success(
      `Chart ${response.created ? 'created' : 'updated'} successfully!`,
      {
        duration: 5000,
      }
    );
  };

  const isSystemHealthy = healthData?.status === 'healthy';

  return (
    <div className="min-h-screen bg-gray-50">
      {/* Header */}
      <header className="bg-white border-b border-gray-200 shadow-sm">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="flex justify-between items-center h-16">
            <div className="flex items-center space-x-4">
              <div className="flex items-center space-x-2">
                <Activity className="h-8 w-8 text-primary-600" />
                <h1 className="text-xl font-bold text-gray-900">
                  Advanced Visualization System
                </h1>
              </div>
              
              {/* Health indicator */}
              <div className="flex items-center space-x-2">
                <div
                  className={`h-2 w-2 rounded-full ${
                    isSystemHealthy ? 'bg-green-500' : 'bg-red-500'
                  }`}
                />
                <span className="text-sm text-gray-600">
                  {isSystemHealthy ? 'System Healthy' : 'System Issues'}
                </span>
              </div>
            </div>

            <div className="flex items-center space-x-4">
              {/* Dataset selector */}
              <div className="flex items-center space-x-2">
                <Database className="h-4 w-4 text-gray-500" />
                <select
                  value={selectedDataset?.id || ''}
                  onChange={(e) => {
                    const datasetId = parseInt(e.target.value);
                    const dataset = datasetsData?.datasets.find(d => d.id === datasetId);
                    setSelectedDataset(dataset || null);
                  }}
                  className="input w-48"
                  disabled={datasetsLoading}
                >
                  <option value="">Select Dataset</option>
                  {datasetsData?.datasets.map((dataset) => (
                    <option key={dataset.id} value={dataset.id}>
                      {dataset.name} ({dataset.column_count} cols)
                    </option>
                  ))}
                </select>
              </div>

              {/* Stats toggle */}
              <button
                onClick={() => setShowStats(!showStats)}
                className={`btn-outline ${showStats ? 'bg-gray-100' : ''}`}
              >
                <Settings className="h-4 w-4 mr-2" />
                Stats
              </button>
            </div>
          </div>
        </div>
      </header>

      {/* Main content */}
      <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8">
        {/* System stats panel */}
        {showStats && statsData && (
          <div className="mb-8 card animate-slide-up">
            <h3 className="text-lg font-semibold mb-4">System Statistics</h3>
            <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
              <div>
                <h4 className="font-medium text-gray-700 mb-2">Cache</h4>
                <div className="space-y-1 text-sm">
                  <div>Status: <span className={statsData.cache.connected ? 'text-green-600' : 'text-red-600'}>
                    {statsData.cache.connected ? 'Connected' : 'Disconnected'}
                  </span></div>
                  <div>Hit Rate: {(statsData.cache.hit_rate * 100).toFixed(1)}%</div>
                  <div>Keys: {statsData.cache.total_keys}</div>
                </div>
              </div>
              
              <div>
                <h4 className="font-medium text-gray-700 mb-2">Schema</h4>
                <div className="space-y-1 text-sm">
                  <div>Datasets: {statsData.schema.datasets_count}</div>
                  <div>Columns: {statsData.schema.total_columns}</div>
                  <div>Indexed: <span className={statsData.schema.indexed ? 'text-green-600' : 'text-red-600'}>
                    {statsData.schema.indexed ? 'Yes' : 'No'}
                  </span></div>
                </div>
              </div>
              
              <div>
                <h4 className="font-medium text-gray-700 mb-2">Settings</h4>
                <div className="space-y-1 text-sm">
                  <div>LLM: {statsData.settings.llm_provider}</div>
                  <div>Dialect: {statsData.settings.default_dialect}</div>
                  <div>Max Rows: {statsData.settings.max_rows}</div>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* Error state */}
        {healthError && (
          <div className="mb-8 bg-red-50 border border-red-200 rounded-lg p-4">
            <div className="flex items-center space-x-2">
              <HelpCircle className="h-5 w-5 text-red-500" />
              <h3 className="text-red-800 font-medium">System Unavailable</h3>
            </div>
            <p className="text-red-700 mt-2">
              Unable to connect to the backend. Please check if the API server is running.
            </p>
          </div>
        )}

        {/* No dataset selected */}
        {!selectedDataset && !datasetsLoading && (
          <div className="text-center py-12">
            <Database className="h-12 w-12 text-gray-400 mx-auto mb-4" />
            <h3 className="text-lg font-medium text-gray-900 mb-2">No Dataset Selected</h3>
            <p className="text-gray-600">
              Please select a dataset from the dropdown above to start creating visualizations.
            </p>
          </div>
        )}

        {/* Main interface */}
        {selectedDataset && (
          <div className="space-y-8">
            {/* Prompt input */}
            <PromptBox
              dataset={selectedDataset}
              onResult={handlePromptSubmit}
              disabled={!isSystemHealthy}
            />

            {/* Results display */}
            {currentResult && (
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
                {/* Data preview */}
                <div className="space-y-6">
                  <DataPreview
                    data={currentResult.data_preview}
                    sql={currentResult.sql}
                    reasoning={currentResult.reasoning}
                    executionTime={currentResult.execution_time_ms}
                    cached={currentResult.cached}
                  />
                </div>

                {/* Chart and publish */}
                <div className="space-y-6">
                  <VegaPanel
                    chartSuggestion={currentResult.chart}
                    title={`Chart for: ${selectedDataset.name}`}
                  />
                  
                  <PublishToSuperset
                    sql={currentResult.sql}
                    chartSpec={currentResult.chart.vega_lite_spec}
                    datasetId={selectedDataset.id}
                    onSuccess={handlePublishSuccess}
                  />
                </div>
              </div>
            )}
          </div>
        )}
      </main>

      {/* Footer */}
      <footer className="bg-white border-t border-gray-200 mt-16">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-6">
          <div className="flex justify-between items-center text-sm text-gray-600">
            <div>
              Advanced Visualization System v1.0.0
            </div>
            <div className="flex items-center space-x-4">
              {healthData && (
                <span>
                  LLM: {healthData.dependencies.llm?.split('(')[1]?.replace(')', '') || 'Unknown'}
                </span>
              )}
              <span>
                {currentResult ? `Last query: ${(currentResult.execution_time_ms / 1000).toFixed(1)}s` : ''}
              </span>
            </div>
          </div>
        </div>
      </footer>
    </div>
  );
}

export default App;