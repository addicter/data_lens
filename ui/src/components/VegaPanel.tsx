import React, { useEffect, useRef, useState } from 'react';
import { BarChart3, Download, Settings, RefreshCw } from 'lucide-react';
import toast from 'react-hot-toast';
import embed, { Result } from 'vega-embed';

import { ChartSuggestion, VegaLiteSpec } from '../lib/api';

interface VegaPanelProps {
  chartSuggestion: ChartSuggestion;
  title?: string;
}

const VegaPanel: React.FC<VegaPanelProps> = ({ chartSuggestion, title }) => {
  const chartRef = useRef<HTMLDivElement>(null);
  const [vegaView, setVegaView] = useState<Result | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [showCustomization, setShowCustomization] = useState(false);
  const [customSpec, setCustomSpec] = useState<VegaLiteSpec>(chartSuggestion.vega_lite_spec);

  useEffect(() => {
    if (chartRef.current && chartSuggestion.vega_lite_spec) {
      renderChart(chartSuggestion.vega_lite_spec);
    }
  }, [chartSuggestion]);

  const renderChart = async (spec: VegaLiteSpec) => {
    if (!chartRef.current) return;

    setIsLoading(true);
    
    try {
      // Clear previous chart
      chartRef.current.innerHTML = '';

      // Render new chart
      const result = await embed(chartRef.current, spec, {
        actions: {
          export: true,
          source: false,
          compiled: false,
          editor: false,
        },
        theme: 'light',
        renderer: 'svg',
      });

      setVegaView(result);
      
    } catch (error) {
      console.error('Chart rendering error:', error);
      toast.error('Failed to render chart');
      
      // Show error state
      if (chartRef.current) {
        chartRef.current.innerHTML = `
          <div class="flex items-center justify-center h-64 bg-gray-50 rounded-lg border-2 border-dashed border-gray-300">
            <div class="text-center">
              <div class="text-gray-400 mb-2">⚠️</div>
              <div class="text-sm text-gray-600">Failed to render chart</div>
            </div>
          </div>
        `;
      }
    } finally {
      setIsLoading(false);
    }
  };

  const handleDownloadPNG = async () => {
    if (!vegaView) {
      toast.error('No chart to download');
      return;
    }

    try {
      const url = await vegaView.view.toImageURL('png', 2); // 2x scale for better quality
      const a = document.createElement('a');
      a.href = url;
      a.download = `chart_${new Date().toISOString().slice(0, 10)}.png`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      
      toast.success('Chart downloaded as PNG');
    } catch (error) {
      toast.error('Failed to download chart');
    }
  };

  const handleDownloadSVG = async () => {
    if (!vegaView) {
      toast.error('No chart to download');
      return;
    }

    try {
      const url = await vegaView.view.toImageURL('svg');
      const a = document.createElement('a');
      a.href = url;
      a.download = `chart_${new Date().toISOString().slice(0, 10)}.svg`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      
      toast.success('Chart downloaded as SVG');
    } catch (error) {
      toast.error('Failed to download chart');
    }
  };

  const handleSpecUpdate = () => {
    try {
      renderChart(customSpec);
      setShowCustomization(false);
      toast.success('Chart updated');
    } catch (error) {
      toast.error('Invalid chart specification');
    }
  };

  const resetToOriginal = () => {
    setCustomSpec(chartSuggestion.vega_lite_spec);
    renderChart(chartSuggestion.vega_lite_spec);
    setShowCustomization(false);
  };

  return (
    <div className="card">
      {/* Header */}
      <div className="flex items-center justify-between mb-6">
        <div>
          <h3 className="text-lg font-semibold text-gray-900">
            {title || 'Visualization'}
          </h3>
          <div className="flex items-center space-x-4 mt-1">
            <span className="badge badge-info">{chartSuggestion.type}</span>
            <span className="text-sm text-gray-600">
              Confidence: {(chartSuggestion.confidence * 100).toFixed(0)}%
            </span>
          </div>
        </div>

        <div className="flex items-center space-x-2">
          {/* Customization toggle */}
          <button
            onClick={() => setShowCustomization(!showCustomization)}
            className={`btn-outline btn-sm ${showCustomization ? 'bg-gray-100' : ''}`}
          >
            <Settings className="h-4 w-4 mr-1" />
            Customize
          </button>

          {/* Download dropdown */}
          <div className="relative group">
            <button className="btn-outline btn-sm">
              <Download className="h-4 w-4 mr-1" />
              Download
            </button>
            
            <div className="absolute right-0 mt-2 w-48 bg-white border border-gray-200 rounded-lg shadow-lg opacity-0 invisible group-hover:opacity-100 group-hover:visible transition-all duration-200 z-10">
              <div className="py-1">
                <button
                  onClick={handleDownloadPNG}
                  className="block w-full text-left px-4 py-2 text-sm text-gray-700 hover:bg-gray-100"
                >
                  Download as PNG
                </button>
                <button
                  onClick={handleDownloadSVG}
                  className="block w-full text-left px-4 py-2 text-sm text-gray-700 hover:bg-gray-100"
                >
                  Download as SVG
                </button>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Chart reasoning */}
      <div className="mb-4 p-3 bg-yellow-50 border border-yellow-200 rounded-lg">
        <h5 className="text-sm font-medium text-yellow-900 mb-1">Chart Selection Reasoning</h5>
        <p className="text-sm text-yellow-800">{chartSuggestion.reasoning}</p>
      </div>

      {/* Customization panel */}
      {showCustomization && (
        <div className="mb-6 p-4 bg-gray-50 border border-gray-200 rounded-lg animate-slide-up">
          <div className="flex items-center justify-between mb-3">
            <h4 className="font-medium text-gray-900">Chart Specification</h4>
            <div className="flex items-center space-x-2">
              <button
                onClick={resetToOriginal}
                className="btn-outline btn-sm"
              >
                <RefreshCw className="h-4 w-4 mr-1" />
                Reset
              </button>
              <button
                onClick={handleSpecUpdate}
                className="btn-primary btn-sm"
              >
                Update Chart
              </button>
            </div>
          </div>
          
          <textarea
            value={JSON.stringify(customSpec, null, 2)}
            onChange={(e) => {
              try {
                const newSpec = JSON.parse(e.target.value);
                setCustomSpec(newSpec);
              } catch (error) {
                // Invalid JSON, don't update
              }
            }}
            className="textarea font-mono text-xs"
            rows={12}
            placeholder="Vega-Lite specification (JSON)"
          />
          
          <div className="mt-2 text-xs text-gray-500">
            Edit the Vega-Lite specification above to customize the chart appearance.
            <a 
              href="https://vega.github.io/vega-lite/docs/" 
              target="_blank" 
              rel="noopener noreferrer"
              className="ml-1 text-blue-600 hover:text-blue-800"
            >
              View documentation →
            </a>
          </div>
        </div>
      )}

      {/* Chart container */}
      <div className="relative">
        {isLoading && (
          <div className="absolute inset-0 bg-white bg-opacity-75 flex items-center justify-center z-10">
            <div className="flex items-center space-x-2 text-gray-600">
              <RefreshCw className="h-5 w-5 animate-spin" />
              <span>Rendering chart...</span>
            </div>
          </div>
        )}
        
        <div 
          ref={chartRef} 
          className="min-h-[400px] flex items-center justify-center"
        >
          {!chartSuggestion.vega_lite_spec && (
            <div className="text-center text-gray-500">
              <BarChart3 className="h-12 w-12 mx-auto mb-2 text-gray-400" />
              <p>No chart data available</p>
            </div>
          )}
        </div>
      </div>

      {/* Chart metadata */}
      <div className="mt-4 pt-4 border-t border-gray-200">
        <div className="grid grid-cols-2 gap-4 text-sm">
          <div>
            <span className="text-gray-600">Chart Type:</span>
            <span className="ml-2 font-medium capitalize">{chartSuggestion.type.replace('_', ' ')}</span>
          </div>
          <div>
            <span className="text-gray-600">Field Mappings:</span>
            <div className="ml-2 space-y-1">
              {Object.entries(chartSuggestion.fields).map(([role, field]) => (
                <div key={role} className="text-xs">
                  <span className="font-medium">{role}:</span> {field}
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

export default VegaPanel;