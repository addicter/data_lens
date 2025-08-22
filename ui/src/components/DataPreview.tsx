import React, { useState } from 'react';
import { Eye, Code, Clock, Database, Download, Copy, Check } from 'lucide-react';
import toast from 'react-hot-toast';

import { formatExecutionTime, formatRowCount } from '../lib/api';

interface DataPreviewProps {
  data: Record<string, any>[];
  sql: string;
  reasoning: string;
  executionTime: number;
  cached: boolean;
}

const DataPreview: React.FC<DataPreviewProps> = ({
  data,
  sql,
  reasoning,
  executionTime,
  cached,
}) => {
  const [activeTab, setActiveTab] = useState<'data' | 'sql' | 'reasoning'>('data');
  const [copied, setCopied] = useState(false);

  const handleCopySQL = async () => {
    try {
      await navigator.clipboard.writeText(sql);
      setCopied(true);
      toast.success('SQL copied to clipboard');
      setTimeout(() => setCopied(false), 2000);
    } catch (error) {
      toast.error('Failed to copy SQL');
    }
  };

  const handleDownloadCSV = () => {
    if (!data.length) return;

    // Convert data to CSV
    const headers = Object.keys(data[0]);
    const csvContent = [
      headers.join(','),
      ...data.map(row => 
        headers.map(header => {
          const value = row[header];
          // Escape quotes and wrap in quotes if contains comma
          if (typeof value === 'string' && (value.includes(',') || value.includes('"'))) {
            return `"${value.replace(/"/g, '""')}"`;
          }
          return value;
        }).join(',')
      )
    ].join('\n');

    // Download
    const blob = new Blob([csvContent], { type: 'text/csv' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `query_results_${new Date().toISOString().slice(0, 10)}.csv`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);

    toast.success('CSV downloaded');
  };

  const formatSQLForDisplay = (sql: string) => {
    // Basic SQL syntax highlighting
    return sql
      .replace(/\b(SELECT|FROM|WHERE|GROUP BY|ORDER BY|HAVING|JOIN|LEFT|RIGHT|INNER|OUTER|AS|AND|OR|IN|NOT|NULL|LIMIT|OFFSET)\b/gi, 
        '<span class="sql-keyword">$1</span>')
      .replace(/('[^']*')/g, '<span class="sql-string">$1</span>')
      .replace(/\b(\d+\.?\d*)\b/g, '<span class="sql-number">$1</span>')
      .replace(/(--.*$)/gm, '<span class="sql-comment">$1</span>');
  };

  const tabs = [
    { id: 'data', label: 'Data Preview', icon: Eye },
    { id: 'sql', label: 'Generated SQL', icon: Code },
    { id: 'reasoning', label: 'AI Reasoning', icon: Database },
  ] as const;

  return (
    <div className="card">
      {/* Header with metrics */}
      <div className="flex items-center justify-between mb-6">
        <h3 className="text-lg font-semibold text-gray-900">Query Results</h3>
        
        <div className="flex items-center space-x-4 text-sm text-gray-600">
          <div className="flex items-center space-x-1">
            <Clock className="h-4 w-4" />
            <span>{formatExecutionTime(executionTime)}</span>
            {cached && <span className="badge badge-info">Cached</span>}
          </div>
          
          <div className="flex items-center space-x-1">
            <Database className="h-4 w-4" />
            <span>{formatRowCount(data.length)} rows</span>
          </div>
        </div>
      </div>

      {/* Tab navigation */}
      <div className="border-b border-gray-200 mb-6">
        <nav className="-mb-px flex space-x-8">
          {tabs.map((tab) => {
            const Icon = tab.icon;
            return (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id)}
                className={`flex items-center space-x-2 py-2 px-1 border-b-2 font-medium text-sm ${
                  activeTab === tab.id
                    ? 'border-primary-500 text-primary-600'
                    : 'border-transparent text-gray-500 hover:text-gray-700 hover:border-gray-300'
                }`}
              >
                <Icon className="h-4 w-4" />
                <span>{tab.label}</span>
              </button>
            );
          })}
        </nav>
      </div>

      {/* Tab content */}
      <div className="min-h-[300px]">
        {activeTab === 'data' && (
          <div>
            <div className="flex items-center justify-between mb-4">
              <h4 className="font-medium text-gray-900">
                Data Preview ({data.length} rows shown)
              </h4>
              
              <button
                onClick={handleDownloadCSV}
                className="btn-outline btn-sm"
                disabled={!data.length}
              >
                <Download className="h-4 w-4 mr-1" />
                Download CSV
              </button>
            </div>

            {data.length > 0 ? (
              <div className="overflow-x-auto">
                <table className="min-w-full divide-y divide-gray-200">
                  <thead className="bg-gray-50">
                    <tr>
                      {Object.keys(data[0]).map((header) => (
                        <th
                          key={header}
                          className="px-6 py-3 text-left text-xs font-medium text-gray-500 uppercase tracking-wider"
                        >
                          {header}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="bg-white divide-y divide-gray-200">
                    {data.map((row, index) => (
                      <tr key={index} className={index % 2 === 0 ? 'bg-white' : 'bg-gray-50'}>
                        {Object.values(row).map((value, cellIndex) => (
                          <td
                            key={cellIndex}
                            className="px-6 py-4 whitespace-nowrap text-sm text-gray-900"
                          >
                            {value === null || value === undefined ? (
                              <span className="text-gray-400 italic">null</span>
                            ) : typeof value === 'number' ? (
                              value.toLocaleString()
                            ) : (
                              String(value)
                            )}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="text-center py-8 text-gray-500">
                No data returned from query
              </div>
            )}
          </div>
        )}

        {activeTab === 'sql' && (
          <div>
            <div className="flex items-center justify-between mb-4">
              <h4 className="font-medium text-gray-900">Generated SQL Query</h4>
              
              <button
                onClick={handleCopySQL}
                className="btn-outline btn-sm"
              >
                {copied ? (
                  <>
                    <Check className="h-4 w-4 mr-1 text-green-600" />
                    Copied
                  </>
                ) : (
                  <>
                    <Copy className="h-4 w-4 mr-1" />
                    Copy SQL
                  </>
                )}
              </button>
            </div>

            <div className="code-block">
              <pre
                className="whitespace-pre-wrap"
                dangerouslySetInnerHTML={{
                  __html: formatSQLForDisplay(sql)
                }}
              />
            </div>

            <div className="mt-4 text-xs text-gray-500">
              This SQL query was generated by the AI and validated for safety.
              It includes appropriate limits and follows read-only constraints.
            </div>
          </div>
        )}

        {activeTab === 'reasoning' && (
          <div>
            <h4 className="font-medium text-gray-900 mb-4">AI Reasoning</h4>
            
            <div className="prose prose-sm max-w-none">
              <div className="bg-blue-50 border border-blue-200 rounded-lg p-4">
                <h5 className="text-blue-900 font-medium mb-2">Query Logic</h5>
                <p className="text-blue-800 text-sm leading-relaxed">
                  {reasoning}
                </p>
              </div>

              <div className="mt-4 space-y-3">
                <div>
                  <h5 className="font-medium text-gray-900 text-sm mb-2">Execution Details</h5>
                  <div className="grid grid-cols-2 gap-4 text-sm">
                    <div>
                      <span className="text-gray-600">Execution Time:</span>
                      <span className="ml-2 font-medium">{formatExecutionTime(executionTime)}</span>
                    </div>
                    <div>
                      <span className="text-gray-600">Rows Returned:</span>
                      <span className="ml-2 font-medium">{formatRowCount(data.length)}</span>
                    </div>
                    <div>
                      <span className="text-gray-600">Source:</span>
                      <span className="ml-2 font-medium">{cached ? 'Cache' : 'Database'}</span>
                    </div>
                    <div>
                      <span className="text-gray-600">Columns:</span>
                      <span className="ml-2 font-medium">{data.length > 0 ? Object.keys(data[0]).length : 0}</span>
                    </div>
                  </div>
                </div>

                {data.length > 0 && (
                  <div>
                    <h5 className="font-medium text-gray-900 text-sm mb-2">Data Summary</h5>
                    <div className="text-sm text-gray-600">
                      <p>
                        The query returned {formatRowCount(data.length)} rows with {Object.keys(data[0]).length} columns.
                        {cached && ' This result was served from cache for faster response.'}
                      </p>
                    </div>
                  </div>
                )}
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};

export default DataPreview;