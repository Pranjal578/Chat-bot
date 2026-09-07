# 🧠 Barnaby: Empathetic Memory Engine

**Live Demo:** [https://chat-bot-4ltx.onrender.com](https://chat-bot-4ltx.onrender.com)

Barnaby is a persistent, persona-driven AI companion designed to maintain an evolving relationship with the user over time. Unlike standard chatbots that forget the conversation context when the tab is closed, Barnaby utilizes a **Retrieval-Augmented Memory (RAM)** system to separate active dialogue context from a life-long record of facts and episodic memories.

---

## 📸 Interface Preview

### 💬 Dark Glassmorphic Chat Interface
Persistent companion chat featuring emotional state tracking, real-time memory retrieval, and empathetic conversation flow.

![Barnaby Chat Interface](screenshot/Screenshot_2026-09-07_16_17_41.png)

---

## 🚀 Key Features

* **Persisted Persona**: Barnaby is programmed with an observant, dryly humorous, and empathetic tone. He validates emotions and injects lighthearted irony or self-deprecation when stress levels are high.
* **Dual-Tier Memory**:
  * **Working Memory**: Tracks the active session dialogue history.
  * **Long-Term Memory**: Stores declarative user facts and semantic episodic memories.
* **Semantic Retrieval**: Uses `gemini-embedding-2` to embed memories and queries (3072 dimensions) and runs a sub-millisecond **NumPy-based cosine similarity check** in Python to retrieve past context semantically.
* **Asynchronous Fact & Episode Extraction**: Automatically extracts new profile facts and writes episodic summaries in a background thread after each bot reply.
* **Memory Dashboard**: An interactive dashboard at `/dashboard` displaying what Barnaby remembers about the user. Users can manually add, edit, or delete facts and episodic summaries.
* **Safety Guardrails**: Screens incoming messages for high-risk topics (e.g. self-harm). If triggered, it bypasses the persona and returns resources for the **988 Suicide & Crisis Lifeline** and logs the safety incident.

---

## 🛠️ Architecture

```
User Message ──> [Ingestion & Safety check] ──> [Semantic Search (NumPy Cosine Similarity)]
                                                             │
                                                             v
User Response <── [Inference: gemini-3.5-flash] <── [Inject facts & relevant memories]
      │
      └─> [Background Extraction Thread] ──> [Store new facts & episodic summaries in SQLite]
```

---

## 📂 Folder Structure

```text
chatbot/
├── data/                       # Persistent databases
│   └── user_profile.db         # SQLite file for facts, memories, and logs
├── screenshot/                 # UI screenshots and visual assets
│   └── Screenshot_2026-09-07_16_17_41.png
├── src/                        # Source modules
│   ├── __init__.py             # Package initializer
│   ├── brain.py                # LLM integration (Gemini REST API & retry logic)
│   ├── memory.py               # Memory storing, retrieval, & cosine similarity calculations
│   ├── tools.py                # Tools and external API integrations
│   └── ui.py                   # Flask server routes, API endpoints, & safety guards
├── static/                     # UI static assets
│   ├── index.html              # Dark glassmorphic chat interface
│   └── dashboard.html          # Interactive memory dashboard
├── .env                        # Local API credentials (IGNORED BY GIT)
├── .gitignore                  # Git ignore rules
├── requirements.txt            # Project dependencies
└── main.py                     # Entry point of the application
```

---

## ⚡ Local Setup

### 1. Prerequisites
* Python 3.12+ (tested up to Python 3.14)
* A Google Gemini API Key (get one at [Google AI Studio](https://aistudio.google.com/))

### 2. Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/Pranjal578/Barnaby-Empathetic-Memory-Engine.git
   cd Barnaby-Empathetic-Memory-Engine
   ```
2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### 3. Environment Setup
Create a `.env` file at the root of the project and add your Gemini API key:
```env
GOOGLE_API_KEY=your-gemini-api-key-here
```

### 4. Running the Application
Launch the Flask development server:
```bash
python main.py
```
Open your browser and navigate to:
* **Chat Interface**: [http://127.0.0.1:5000](http://127.0.0.1:5000)
* **Memory Dashboard**: [http://127.0.0.1:5000/dashboard](http://127.0.0.1:5000/dashboard)
