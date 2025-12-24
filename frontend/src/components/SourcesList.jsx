import { useState } from 'react';
import './SourcesList.css';

export default function SourcesList({ sources, messageId }) {
  const [expandedIds, setExpandedIds] = useState([]);

  if (!sources || sources.length === 0) {
    return null;
  }

  const cleanFilename = (filename) => {
    // Remove patterns like d20487-20241229.pdf
    return filename.replace(/[a-z]\d{5}-\d{8}\.pdf$/i, '').trim();
  };

  const toggleSource = (sourceNum) => {
    setExpandedIds((prev) => {
      if (prev.includes(sourceNum)) {
        return prev.filter((id) => id !== sourceNum);
      } else {
        return [...prev, sourceNum];
      }
    });
  };

  return (
    <div className="sources-container">
      <div className="sources-title">Джерела:</div>
      <div className="sources-list">
        {sources.map((source) => {
          const isExpanded = expandedIds.includes(source.number);

          return (
            <div
              key={source.number}
              id={`source-${messageId}-${source.number}`}
              className="source-item"
            >
              <button
                className={`source-header ${isExpanded ? 'expanded' : ''}`}
                onClick={() => toggleSource(source.number)}
              >
                <span className="source-badge">[{source.number}]</span>
                <span className="source-name">
                  {cleanFilename(source.filename)}
                </span>
                <span className="source-toggle-icon">
                  {isExpanded ? '−' : '+'}
                </span>
              </button>
              {isExpanded && (
                <div className="source-content">{source.content}</div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
