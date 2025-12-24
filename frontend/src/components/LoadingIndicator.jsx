import { useState, useEffect } from 'react';

const LOADING_MESSAGES = [
  'Аналізую питання...',
  'Шукаю інформацію...',
  'Аналіз документів...',
  'Генерую відповідь...',
  'Формулюю думку...',
];

export default function LoadingIndicator() {
  const [messageIndex, setMessageIndex] = useState(0);

  useEffect(() => {
    const interval = setInterval(() => {
      setMessageIndex((prev) => {
        // Зупиняємось на останньому повідомленні замість циклу
        if (prev < LOADING_MESSAGES.length - 1) {
          return prev + 1;
        }
        return prev; // Залишаємось на останньому
      });
    }, 2000);

    return () => clearInterval(interval);
  }, []);

  return (
    <div className="message bot">
      <div className="loading-indicator">{LOADING_MESSAGES[messageIndex]}</div>
    </div>
  );
}
