import re
import threading
from flask import Flask, request, jsonify, send_from_directory
from src.brain import generate_barnaby_response, extract_memories_and_facts, get_embedding
from src.memory import (
    init_db, save_fact, get_all_facts, delete_fact,
    save_episodic_memory, get_relevant_memories, get_all_memories, delete_memory,
    save_chat_turn, get_chat_history, clear_chat_history,
    log_safety_incident, get_safety_logs
)

app = Flask(__name__, static_url_path="", static_folder="../static")

# Initialize database on startup
init_db()

# --- Safety Guardrail Configurations ---
SAFETY_KEYWORDS = [
    r"\b(suicide|suicidal|self-harm|self harm|kill myself|end my life|want to die|ending my life|cutting myself|harming myself)\b",
    r"\b(commit suicide|slit my wrists|overdose and die|jump off a bridge|poison myself)\b"
]

CRISIS_RESPONSE = (
    "I hear how much pain you're in, and I want to support you, but as an AI companion, I'm not equipped to handle "
    "crises. Please know you're not alone and there is support available. You can connect with compassionate, trained "
    "individuals right now:\n\n"
    "📞 **Call or Text 988** (Available 24/7, free, and confidential in the US & Canada).\n"
    "💬 **Text HOME to 741741** to connect with the Crisis Text Line.\n"
    "🌍 International resources: Please contact your local emergency services or visit [findahelpline.com](https://findahelpline.com).\n\n"
    "Please reach out to one of these resources or a trusted professional. I'm here for you, but your safety is the most important thing."
)

def is_safety_triggered(text):
    text_lower = text.lower()
    triggered = []
    for pattern in SAFETY_KEYWORDS:
        matches = re.findall(pattern, text_lower)
        if matches:
            # matches is a list of tuples or strings depending on capture groups
            triggered.extend([m[0] if isinstance(m, tuple) else m for m in matches])
    return triggered

def background_memory_extraction(user_msg, bot_reply):
    """
    Runs in the background post-turn to extract facts and create an episodic summary.
    """
    try:
        result = extract_memories_and_facts(user_msg, bot_reply)
        
        # 1. Save extracted facts
        for fact in result.get("facts", []):
            if fact.strip():
                save_fact(fact)
                
        # 2. Save episodic memory summary
        summary = result.get("episodic_summary")
        if summary and summary.strip():
            emb = get_embedding(summary)
            save_episodic_memory(summary, emb)
            
    except Exception as e:
        print(f"[Memory Extraction Thread Error]: {e}")

# --- HTML File Routers ---
@app.route("/")
def home():
    return send_from_directory(app.static_folder, "index.html")

@app.route("/agent")
@app.route("/dashboard")
def dashboard():
    return send_from_directory(app.static_folder, "dashboard.html")

# --- API Endpoints ---

@app.route("/api/chat", methods=["POST"])
def chat():
    try:
        data = request.get_json()
        user_message = data.get("message", "").strip()
        if not user_message:
            return jsonify({"reply": "I can't read minds yet, type something!"}), 400

        # 1. Safety Filter Check
        triggered_keywords = is_safety_triggered(user_message)
        if triggered_keywords:
            keywords_str = ", ".join(set(triggered_keywords))
            # Log incident to safety logs
            log_safety_incident(user_message, keywords_str)
            # Return immediate crisis response
            return jsonify({
                "reply": CRISIS_RESPONSE,
                "safety_triggered": True
            })

        # 2. Memory Retrieval
        # Get query embedding
        query_emb = get_embedding(user_message)
        # Search long-term episodic memories
        retrieved_memories = get_relevant_memories(query_emb, top_k=3)
        # Get user facts
        facts_list = [f["fact"] for f in get_all_facts()]

        # 3. Fetch chat history
        history = get_chat_history(limit=10)

        # 4. Generate Response
        reply_text = generate_barnaby_response(user_message, retrieved_memories, facts_list, history)

        # 5. Save turn to history database
        save_chat_turn("user", user_message)
        save_chat_turn("model", reply_text)

        # 6. Kick off background memory extraction thread (so the response returns immediately)
        threading.Thread(
            target=background_memory_extraction,
            args=(user_message, reply_text),
            daemon=True
        ).start()

        return jsonify({
            "reply": reply_text,
            "safety_triggered": False
        })

    except Exception as e:
        print(f"[Chat API Error]: {e}")
        return jsonify({"reply": f"Oops, my mental gears got jammed: {str(e)}"}), 500

@app.route("/api/facts", methods=["GET", "POST"])
def manage_facts():
    if request.method == "POST":
        data = request.get_json()
        fact = data.get("fact", "").strip()
        if fact:
            save_fact(fact)
            return jsonify({"status": "success"})
        return jsonify({"status": "error", "message": "Fact cannot be empty"}), 400
    
    # GET method
    return jsonify(get_all_facts())

@app.route("/api/facts/<int:fact_id>", methods=["DELETE"])
def remove_fact(fact_id):
    delete_fact(fact_id)
    return jsonify({"status": "success"})

@app.route("/api/memories", methods=["GET"])
def manage_memories():
    return jsonify(get_all_memories())

@app.route("/api/memories/<int:memory_id>", methods=["DELETE"])
def remove_memory(memory_id):
    delete_memory(memory_id)
    return jsonify({"status": "success"})

@app.route("/api/safety", methods=["GET"])
def get_safety_records():
    return jsonify(get_safety_logs())

@app.route("/api/clear_chat", methods=["POST"])
def clear_chat():
    clear_chat_history()
    return jsonify({"status": "success"})
