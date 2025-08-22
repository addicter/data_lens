import React, { useState } from 'react';
import { useMutation } from 'react-query';
import toast from 'react-hot-toast';
import { Upload, Loader2, ExternalLink, Edit3, CheckCircle } from 'lucide-react';

import { apiClient, useAPIError, VegaLiteSpec, PublishRequest, PublishResponse } from '../lib/api';

interface PublishToSupersetProps {
  sql: string;
  chartSpec: VegaLiteSpec;
  datasetId: number;
  onSuccess?: (response: PublishResponse) => void;
}

const PublishToSuperset: React.FC<PublishToSupersetProps> = ({
  sql,
  chartSpec,
  datasetId,
  onSuccess,
}) => {
  const [title, setTitle] = useState('');
  const [description, setDescription] = useState('');
  const [showForm, setShowForm] = useState(false);
  const [publishedResult, setPublishedResult] = useState<PublishResponse | null>(null);

  const publishMutation = useMutation(
    (request: PublishRequest) => apiClient.publishChart(request),
    {
      onSuccess: (result) => {
        setPublishedResult(result);
        setShowForm(false);
        onSuccess?.(result);
        
        toast.success(
          `Chart ${result.created ? 'created' : 'updated'} in Superset!`,
          { duration: 5000 }
        );
      },
      onError: (error) => {
        toast.error(`Publishing failed: ${useAPIError(error)}`);
      },
    }
  );

  const handlePublish = () => {
    if (!title.trim()) {
      toast.error('Please enter a chart title');
      return;
    }

    publishMutation.mutate({
      sql,
      chart_spec: chartSpec,
      dataset_id: datasetId,
      title: title.trim(),
      description: description.trim() || undefined,
    });
  };

  const generateSuggestedTitle = () => {
    // Generate a title based on the chart type and current timestamp
    const chartType = chartSpec.mark;
    const timestamp = new Date().toLocaleString('en-US', {
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
    });
    
    return `${typeof chartType === 'string' ? chartType : 'Chart'} - ${timestamp}`;
  };

  const handleStartPublish = () => {
    if (!title) {
      setTitle(generateSuggestedTitle());
    }
    setShowForm(true);
  };

  const isLoading = publishMutation.isLoading;

  return (
    <div className="card">
      <div className="flex items-center justify-between mb-4">
        <h3 className="text-lg font-semibold text-gray-900">
          Publish to Superset
        </h3>
        
        {publishedResult && (
          <span className="badge badge-success">
            <CheckCircle className="h-3 w-3 mr-1" />
            Published
          </span>
        )}
      </div>

      {!showForm && !publishedResult && (
        <div className="text-center py-8">
          <Upload className="h-12 w-12 text-gray-400 mx-auto mb-4" />
          <h4 className="text-lg font-medium text-gray-900 mb-2">
            Ready to Publish
          </h4>
          <p className="text-gray-600 mb-6">
            Create or update a chart in Apache Superset that you can add to dashboards.
          </p>
          
          <button
            onClick={handleStartPublish}
            className="btn-primary btn-lg"
          >
            <Upload className="h-5 w-5 mr-2" />
            Publish Chart
          </button>
        </div>
      )}

      {showForm && (
        <div className="space-y-4 animate-slide-up">
          <div>
            <label htmlFor="chart-title" className="block text-sm font-medium text-gray-700 mb-2">
              Chart Title *
            </label>
            <input
              id="chart-title"
              type="text"
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              placeholder="Enter a descriptive title for your chart"
              className="input"
              disabled={isLoading}
            />
          </div>

          <div>
            <label htmlFor="chart-description" className="block text-sm font-medium text-gray-700 mb-2">
              Description (Optional)
            </label>
            <textarea
              id="chart-description"
              value={description}
              onChange={(e) => setDescription(e.target.value)}
              placeholder="Add a description to help others understand this chart"
              className="textarea"
              rows={3}
              disabled={isLoading}
            />
          </div>

          <div className="bg-gray-50 p-4 rounded-lg">
            <h5 className="text-sm font-medium text-gray-900 mb-2">Publishing Details</h5>
            <div className="space-y-2 text-sm text-gray-600">
              <div>• Chart will be created in Superset and can be added to dashboards</div>
              <div>• If a chart with the same title exists, it will be updated</div>
              <div>• You'll receive a direct link to view and edit the chart</div>
            </div>
          </div>

          <div className="flex items-center justify-between pt-4">
            <button
              onClick={() => setShowForm(false)}
              className="btn-outline"
              disabled={isLoading}
            >
              Cancel
            </button>

            <button
              onClick={handlePublish}
              className="btn-primary"
              disabled={isLoading || !title.trim()}
            >
              {isLoading ? (
                <>
                  <Loader2 className="h-4 w-4 mr-2 animate-spin" />
                  Publishing...
                </>
              ) : (
                <>
                  <Upload className="h-4 w-4 mr-2" />
                  Publish to Superset
                </>
              )}
            </button>
          </div>

          {publishMutation.isError && (
            <div className="mt-4 p-3 bg-red-50 border border-red-200 rounded-lg">
              <p className="text-sm text-red-800">
                {useAPIError(publishMutation.error)}
              </p>
            </div>
          )}
        </div>
      )}

      {publishedResult && (
        <div className="space-y-4 animate-slide-up">
          <div className="bg-green-50 border border-green-200 rounded-lg p-4">
            <div className="flex items-center space-x-2 mb-3">
              <CheckCircle className="h-5 w-5 text-green-600" />
              <h4 className="font-medium text-green-900">
                Chart {publishedResult.created ? 'Created' : 'Updated'} Successfully!
              </h4>
            </div>
            
            <div className="space-y-3">
              <div>
                <span className="text-sm font-medium text-green-900">Title:</span>
                <span className="ml-2 text-sm text-green-800">{publishedResult.title}</span>
              </div>
              
              <div>
                <span className="text-sm font-medium text-green-900">Slice ID:</span>
                <span className="ml-2 text-sm text-green-800 font-mono">{publishedResult.slice_id}</span>
              </div>
              
              <div className="flex items-center space-x-2">
                <span className="text-sm font-medium text-green-900">Superset Link:</span>
                <a
                  href={publishedResult.permalink}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex items-center text-sm text-blue-600 hover:text-blue-800"
                >
                  <span>Open in Superset</span>
                  <ExternalLink className="h-3 w-3 ml-1" />
                </a>
              </div>
            </div>
          </div>

          <div className="flex items-center space-x-3">
            <button
              onClick={() => {
                setPublishedResult(null);
                setShowForm(true);
              }}
              className="btn-outline"
            >
              <Edit3 className="h-4 w-4 mr-2" />
              Publish Another
            </button>
            
            <a
              href={publishedResult.permalink}
              target="_blank"
              rel="noopener noreferrer"
              className="btn-primary"
            >
              <ExternalLink className="h-4 w-4 mr-2" />
              View in Superset
            </a>
          </div>

          <div className="bg-blue-50 border border-blue-200 rounded-lg p-3">
            <h5 className="text-sm font-medium text-blue-900 mb-2">Next Steps</h5>
            <div className="text-sm text-blue-800 space-y-1">
              <div>• Add this chart to a dashboard in Superset</div>
              <div>• Configure additional filters or drill-down options</div>
              <div>• Share the chart with your team</div>
              <div>• Set up automated refreshes if needed</div>
            </div>
          </div>
        </div>
      )}

      {/* Chart preview info */}
      {!showForm && !publishedResult && (
        <div className="mt-6 pt-4 border-t border-gray-200">
          <h5 className="text-sm font-medium text-gray-900 mb-3">Chart Preview Info</h5>
          <div className="grid grid-cols-2 gap-4 text-sm">
            <div>
              <span className="text-gray-600">Chart Type:</span>
              <span className="ml-2 font-medium capitalize">
                {typeof chartSpec.mark === 'string' 
                  ? chartSpec.mark 
                  : chartSpec.mark?.type || 'Unknown'
                }
              </span>
            </div>
            <div>
              <span className="text-gray-600">Data Points:</span>
              <span className="ml-2 font-medium">
                {chartSpec.data?.values?.length || 0}
              </span>
            </div>
            <div>
              <span className="text-gray-600">Width:</span>
              <span className="ml-2 font-medium">{chartSpec.width || 'Auto'}</span>
            </div>
            <div>
              <span className="text-gray-600">Height:</span>
              <span className="ml-2 font-medium">{chartSpec.height || 'Auto'}</span>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

export default PublishToSuperset;