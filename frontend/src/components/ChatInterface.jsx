import { useState, useRef, useEffect } from 'react';
import WelcomeScreen from './WelcomeScreen';
import LoadingIndicator from './LoadingIndicator';
import MessageWithSources from './MessageWithSources';
import SourcesList from './SourcesList';

export default function ChatInterface() {
  const [messages, setMessages] = useState([]);
  const [inputValue, setInputValue] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const messagesEndRef = useRef(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages, isLoading]);

  const handleSendMessage = async (text) => {
    if (!text.trim()) return;

    const userMessage = { role: 'user', content: text };
    setMessages((prev) => [...prev, userMessage]);
    setInputValue('');
    setIsLoading(true);

    try {
      const response = await fetch(
        'http://localhost:8000/api/chat?embedding_model=text-embedding-3-large',
        {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
          },
          body: JSON.stringify({ message: text }),
        }
      );

      if (!response.ok) {
        throw new Error('Network response was not ok');
      }

      const data = await response.json();
      const botMessage = {
        role: 'bot',
        content: data.response,
        sources: data.sources || [],
      };
      setMessages((prev) => [...prev, botMessage]);
    } catch (error) {
      console.error('Error:', error);
      const errorMessage = {
        role: 'bot',
        content:
          'Вибачте, сталася помилка при обробці запиту. Спробуйте пізніше.',
      };
      setMessages((prev) => [...prev, errorMessage]);
    } finally {
      setIsLoading(false);
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSendMessage(inputValue);
    }
  };

  return (
    <div className="app-container">
      <header className="header">Робот-консультант реєстрації ТМ</header>

      <main className="chat-area">
        {messages.length === 0 ? (
          <WelcomeScreen onSuggestionClick={handleSendMessage} />
        ) : (
          <>
            {messages.map((msg, index) => (
              <div key={index} className={`message ${msg.role}`}>
                {msg.role === 'bot' ? (
                  <>
                    <MessageWithSources
                      content={msg.content}
                      sources={msg.sources}
                      messageId={index}
                    />
                    <SourcesList sources={msg.sources} messageId={index} />
                  </>
                ) : (
                  msg.content
                )}
              </div>
            ))}
            {isLoading && <LoadingIndicator />}
            <div ref={messagesEndRef} />
          </>
        )}
      </main>

      <div className="input-area">
        <div className="input-container">
          <textarea
            className="chat-input"
            placeholder="Введіть ваше запитання..."
            value={inputValue}
            onChange={(e) => setInputValue(e.target.value)}
            onKeyDown={handleKeyDown}
            disabled={isLoading}
            rows={1}
          />
          <button
            className="send-button"
            onClick={() => handleSendMessage(inputValue)}
            disabled={!inputValue.trim() || isLoading}
          >
            Надіслати
          </button>
        </div>
      </div>
    </div>
  );
}
