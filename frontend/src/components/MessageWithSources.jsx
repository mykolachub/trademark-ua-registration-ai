import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import './MessageWithSources.css';

export default function MessageWithSources({ content, sources, messageId }) {
  // Replace [Джерело X] with anchor links
  const processContent = (text) => {
    if (!sources || sources.length === 0) return text;

    // Replace [Джерело X] with markdown links
    return text.replace(/\[Джерело (\d+)\]/g, (match, num) => {
      return `[Джерело ${num}](#source-${messageId}-${num})`;
    });
  };

  const processedContent = processContent(content);

  const handleLinkClick = (e) => {
    // Handle clicks on source links
    if (e.target.tagName === 'A' && e.target.hash) {
      e.preventDefault();
      const targetId = e.target.hash.substring(1);
      const targetElement = document.getElementById(targetId);

      if (targetElement) {
        targetElement.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        // Trigger click on the source item to expand it
        const button = targetElement.querySelector('.source-header');
        if (button) {
          button.click();
        }
      }
    }
  };

  return (
    <div className="message-with-sources" onClick={handleLinkClick}>
      <ReactMarkdown remarkPlugins={[remarkGfm]}>
        {processedContent}
      </ReactMarkdown>
    </div>
  );
}
