import { useState, useRef, useEffect } from "react";
import axios from "axios";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import "./App.css";

function App() {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [sessionId, setSessionId] = useState(null);
  const [typing, setTyping] = useState(false);
  const chatEndRef = useRef(null);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, typing]);

  const sendMessage = async () => {
    if (!input.trim()) return;

    const userMsg = { role: "user", text: input };
    setMessages(prev => [...prev, userMsg]);
    setTyping(true);

    try {
      const res = await axios.post("http://127.0.0.1:8000/chat", {
        message: input,
        session_id: sessionId,
        history: messages
      });

      setSessionId(res.data.session_id);
      typeBotMessage(res.data.reply);
    } catch (err) {
      setTyping(false);
      console.error(err);
    }

    setInput("");
  };

  // =========================
  // Typing animation
  // =========================
const typeBotMessage = (fullText) => {
  let index = 0;

  setMessages(prev => [...prev, { role: "bot", text: "" }]);

  const interval = setInterval(() => {
    index++;

    setMessages(prev => {
      const updated = [...prev];
      updated[updated.length - 1] = {
        role: "bot",
        text: fullText.slice(0, index)
      };
      return updated;
    });

    if (index >= fullText.length) {
      clearInterval(interval);
      setTyping(false);
    }
  }, 15);
};


  return (
    <div className="app">
      <div className="header">NITP Faculty Assistant</div>

      <div className="chat-area">
        {messages.map((msg, i) => (
          <Message key={i} msg={msg} />
        ))}
        {typing && <div className="bot-msg typing">Typing...</div>}
        <div ref={chatEndRef} />
      </div>

      <div className="input-bar">
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask about any professor..."
          onKeyDown={(e) => e.key === "Enter" && sendMessage()}
        />
        <button onClick={sendMessage}>Send</button>
      </div>
    </div>
  );
}

function Message({ msg }) {
  if (msg.role === "user") {
    return <div className="user-msg">{msg.text}</div>;
  }

  return (
    <div className="bot-msg">
      <ReactMarkdown remarkPlugins={[remarkGfm]}>
        {msg.text}
      </ReactMarkdown>
    </div>
  );
}

export default App;
