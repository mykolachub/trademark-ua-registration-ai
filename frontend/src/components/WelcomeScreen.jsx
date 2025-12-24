import React from 'react';

const SUGGESTIONS = [
  'Які документи потрібні для реєстрації торговельної марки?',
  'Що таке торговельна марка?',
  'Як перевірити, чи не зайнята торговельна марка?',
  'Які класи МКТП обрати для моєї торговельної марки?',
];

export default function WelcomeScreen({ onSuggestionClick }) {
  return (
    <div className="welcome-screen">
      <div className="welcome-content">
        <h1 className="welcome-title">
          Інтелектуальний робот-консультант для підтримки процесу реєстрації
          торговельних марок
        </h1>
        <p className="welcome-subtitle">
          Вітаю! Я допомагаю вирішувати питання, які виникають під час
          реєстрації торговельної марки в Україні. Надаю консультації щодо
          необхідних документів, процедури подання заявки, вибору класів МКТП та
          інших аспектів захисту інтелектуальної власності.
        </p>
      </div>

      <div className="suggestions-grid">
        {SUGGESTIONS.map((suggestion, index) => (
          <button
            key={index}
            className="suggestion-card"
            onClick={() => onSuggestionClick(suggestion)}
          >
            {suggestion}
          </button>
        ))}
      </div>
    </div>
  );
}
