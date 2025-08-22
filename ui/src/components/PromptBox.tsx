import React, { useState } from 'react';
import { useMutation } from 'react-query';
import toast from 'react-hot-toast';
import { Send, Loader2, RotateCcw, HelpCircle, History, Sparkles } from 'lucide-react';

import { apiClient, useAPIError, DatasetInfo, PromptResponse, PromptRequest } from '../lib/api';

interface PromptBoxProps {
  dataset: DatasetInfo;
  onResult: (result: PromptResponse) => void;
  disabled?: boolean;
}

interface HistoryItem {
  prompt: string;
  timestamp: Date;
  result?: PromptResponse;
}

const EXAMPLE_PROMPTS = [
  "Monthly revenue for the last 12 months",
  "Top 10 customers by total orders",
  "Weekly active users with 4-week moving average",
  "Daily sales by region, last 30 days, stacked bar",
  "Distribution of order amounts as histogram",
];

const PromptBox: React.FC<PromptBoxProps> = ({ dataset, onResult, disabled = false }) => {
  const [prompt, setPrompt] = useState('');
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [showHistory, setShowHistory] = useState(false);
  const [showExamples, setShowExamples] = useState(false);

  // Main ask mutation
  const askMutation = useMutation(
    (request: PromptRequest) => apiClient.askQuestion(request),
    {
      onSuccess: (result) => {
        onResult(result);
        
        // Add to history
        const historyItem: HistoryItem = {
          prompt,
          timestamp: new Date(),
          result,
        };
        setHistory(prev => [historyItem, ...prev.slice(0, 9)]); // Keep last 10
        
        toast.success(`Query completed in ${(result.execution_time_ms / 1000).toFixed(1)}s`);
      },
      onError: (error) => {
        toast.error(`Query failed: ${useAPIError(error)}`);
      },
    }
  );

  // Explain SQL mutation
  const explainMutation = useMutation(
    ({ sql, datasetId }: { sql: string; datasetId: number }) =>
      apiClient.explainSQL(sql, datasetId),
    {
      onSuccess: (result) => {
        toast.success('SQL explanation generated');
        // Could show in a modal or expand section
      },
      onError: (error) => {
        toast.error(`Explanation failed: ${useAPIError(error)}`);
      },
    }
  );

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    
    if (!prompt.trim()) {
      toast.error('Please enter a prompt');
      return;
    }

    if (!dataset) {
      toast.error('Please select a dataset');
      return;
    }

    askMutation.mutate({
      prompt: prompt.trim(),
      dataset_id: dataset.id,
    });
  };

  const handleExampleClick = (examplePrompt: string) => {
    setPrompt(examplePrompt);
    setShowExamples(false);
  };

  const handleHistoryClick = (historyItem: HistoryItem) => {
    setPrompt(historyItem.prompt);
    if (historyItem.result) {
      onResult(historyItem.result);
    }
    setShowHistory(false);
  };

  const isLoading = askMutation.isLoading;

  return (
    <div className="card">
      <div className="flex items-center justify-between mb-4">
        <h2 className="text-lg font-semibold text-gray-900">
          Ask a Question
        </h2>
        
        <div className="flex items-center space-x-2">
          {/* History button */}
          <button
            onClick={() => setShowHistory(!showHistory)}
            className="btn-outline btn-sm"
            disabled={history.length === 0}
          >
            <History className="h-4 w-4 mr-1" />
            History ({history.length})
          </button>
          
          {/* Examples button */}
          <button
            onClick={() => setShowExamples(!showExamples)}
            className="btn-outline btn-sm"
          >
            <Sparkles className="h-4 w-4 mr-1" />
            Examples
          </button>
        </div>
      </div>

      {/* Dataset info */}
      <div className="mb-4 p-3 bg-gray-50 rounded-lg">
        <div className="flex items-center justify-between">
          <div>
            <span className="text-sm font-medium text-gray-700">Dataset: </span>
            <span className="text-sm text-gray-900">{dataset.name}</span>
          </div>
          <div className="text-xs text-gray-500">
            {dataset.columns.length} columns • {dataset.description || 'No description'}
          </div>
        </div>
      </div>

      {/* Examples dropdown */}
      {showExamples && (
        <div className="mb-4 p-4 bg-blue-50 border border-blue-200 rounded-lg animate-slide-up">
          <h4 className="text-sm font-medium text-blue-900 mb-3">Example Prompts:</h4>
          <div className="space-y-2">
            {EXAMPLE_PROMPTS.map((example, index) => (
              <button
                key={index}
                onClick={() => handleExampleClick(example)}
                className="block w-full text-left text-sm text-blue-700 hover:text-blue-900 hover:bg-blue-100 p-2 rounded transition-colors"
              >
                "{example}"
              </button>
            ))}
          </div>
        </div>
      )}

      {/* History dropdown */}
      {showHistory && history.length > 0 && (
        <div className="mb-4 p-4 bg-gray-50 border border-gray-200 rounded-lg animate-slide-up">
          <h4 className="text-sm font-medium text-gray-900 mb-3">Recent Queries:</h4>
          <div className="space-y-2 max-h-64 overflow-y-auto">
            {history.map((item, index) => (
              <button
                key={index}
                onClick={() => handleHistoryClick(item)}
                className="block w-full text-left p-3 hover:bg-gray-100 rounded transition-colors"
              >
                <div className="text-sm text-gray-900 mb-1">"{item.prompt}"</div>
                <div className="text-xs text-gray-500">
                  {item.timestamp.toLocaleString()}
                  {item.result && (
                    <span className="ml-2">
                      • {(item.result.execution_time_ms / 1000).toFixed(1)}s
                      • {item.result.data_preview.length} rows
                    </span>
                  )}
                </div>
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Main prompt form */}
      <form onSubmit={handleSubmit} className="space-y-4">
        <div>
          <label htmlFor="prompt" className="block text-sm font-medium text-gray-700 mb-2">
            Describe the visualization you want to create:
          </label>
          <textarea
            id="prompt"
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            placeholder="e.g., Monthly GMV by region, last 12 months, stacked bar chart"
            className="textarea"
            rows={3}
            disabled={disabled || isLoading}
          />
          <div className="mt-2 text-xs text-gray-500">
            Be specific about time ranges, aggregations, and chart types for best results.
          </div>
        </div>

        <div className="flex items-center justify-between">
          <div className="flex items-center space-x-2">
            {askMutation.isError && (
              <span className="text-sm text-red-600">
                {useAPIError(askMutation.error)}
              </span>
            )}
          </div>
          
          <div className="flex items-center space-x-2">
            {/* Reset button */}
            <button
              type="button"
              onClick={() => {
                setPrompt('');
                askMutation.reset();
              }}
              className="btn-outline btn-sm"
              disabled={isLoading || !prompt}
            >
              <RotateCcw className="h-4 w-4 mr-1" />
              Reset
            </button>

            {/* Submit button */}
            <button
              type="submit"
              className="btn-primary"
              disabled={disabled || isLoading || !prompt.trim()}
            >
              {isLoading ? (
                <>
                  <Loader2 className="h-4 w-4 mr-2 animate-spin" />
                  Generating...
                </>
              ) : (
                <>
                  <Send className="h-4 w-4 mr-2" />
                  Ask Question
                </>
              )}
            </button>
          </div>
        </div>
      </form>

      {/* Loading state details */}
      {isLoading && (
        <div className="mt-4 p-4 bg-blue-50 border border-blue-200 rounded-lg">
          <div className="flex items-center space-x-2 text-blue-800">
            <Loader2 className="h-4 w-4 animate-spin" />
            <span className="text-sm font-medium">Processing your request...</span>
          </div>
          <div className="mt-2 text-xs text-blue-600">
            This may take a few seconds while we analyze the schema, generate SQL, and execute the query.
          </div>
        </div>
      )}

      {/* Schema preview */}
      <div className="mt-6 border-t border-gray-200 pt-4">
        <details className="group">
          <summary className="flex items-center cursor-pointer text-sm font-medium text-gray-700 hover:text-gray-900">
            <HelpCircle className="h-4 w-4 mr-2" />
            View Dataset Schema
            <span className="ml-auto text-xs text-gray-500">
              {dataset.columns.length} columns
            </span>
          </summary>
          
          <div className="mt-3 space-y-2 max-h-64 overflow-y-auto">
            {dataset.columns.map((column, index) => (
              <div key={index} className="flex items-center justify-between py-2 px-3 bg-gray-50 rounded text-xs">
                <div className="flex items-center space-x-2">
                  <span className="font-medium text-gray-900">{column.name}</span>
                  <span className="badge badge-info">{column.semantic_type}</span>
                  {column.primary_key && <span className="badge badge-warning">PK</span>}
                </div>
                <div className="text-gray-500">
                  {column.type}
                  {column.sample_values.length > 0 && (
                    <span className="ml-2">
                      e.g., {column.sample_values.slice(0, 2).join(', ')}
                    </span>
                  )}
                </div>
              </div>
            ))}
          </div>
        </details>
      </div>
    </div>
  );
};

export default PromptBox;