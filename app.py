from flask import Flask, request, jsonify, send_from_directory
import json, os
from datetime import datetime
from threading import Lock
import spacy
from difflib import SequenceMatcher

app = Flask(__name__, static_url_path="", static_folder=".")

KB_FILE = "knowledge_base.json"
ESC_FILE = "escalations.json"
lock = Lock()

# Load spaCy English model
nlp = spacy.load("en_core_web_sm")

# Load or initialize knowledge base
if os.path.exists(KB_FILE):
    with open(KB_FILE, "r") as f:
        knowledge_base = json.load(f)
else:
    knowledge_base = {
        "wifi not working": "Please restart your router and check if the internet light is blinking.",
        "password reset": "You can reset your password by clicking 'Forgot Password' on the login page.",
        "slow internet": "Try restarting your router. If the issue persists, contact your ISP."
    }
    with open(KB_FILE, "w") as f:
        json.dump(knowledge_base, f, indent=4)

# Load or initialize escalations
if os.path.exists(ESC_FILE):
    with open(ESC_FILE, "r") as f:
        escalations = json.load(f)
else:
    escalations = []
    with open(ESC_FILE, "w") as f:
        json.dump(escalations, f, indent=4)

def save_kb():
    with lock:
        with open(KB_FILE, "w") as f:
            json.dump(knowledge_base, f, indent=4)

def save_escalations():
    with lock:
        with open(ESC_FILE, "w") as f:
            json.dump(escalations, f, indent=4)

# ---------------------
# NLP Similarity Helper
# ---------------------
def find_best_match(user_query):
    """
    Uses NLP (semantic + fuzzy) similarity to find the best matching question.
    Returns (best_match, score)
    """
    user_doc = nlp(user_query.lower())
    best_match, best_score = None, 0.0

    for stored_q in knowledge_base.keys():
        kb_doc = nlp(stored_q.lower())
        # spaCy semantic similarity
        semantic_score = user_doc.similarity(kb_doc)
        # string fuzzy score (to complement semantic similarity)
        fuzzy_score = SequenceMatcher(None, user_query, stored_q).ratio()
        combined_score = (semantic_score + fuzzy_score) / 2
        if combined_score > best_score:
            best_match, best_score = stored_q, combined_score

    return best_match, best_score


@app.route("/")
def home():
    return send_from_directory(".", "index.html")

@app.route("/agent")
def agent_ui():
    return send_from_directory(".", "agent_dashboard.html")


# ---------------------
# Chat endpoint (with NLP matching)
# ---------------------
@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json()
    user_query = data.get("message", "").strip().lower()
    if not user_query:
        return jsonify({"reply": "Please enter a valid query."}), 400

    # Try NLP-based matching
    best_match, score = find_best_match(user_query)
    if best_match and score > 0.80:  # threshold for confident match
        return jsonify({"reply": knowledge_base[best_match], "escalation_id": None})

    # If no good match, escalate
    esc_id = (escalations[-1]["id"] + 1) if escalations else 1
    entry = {
        "id": esc_id,
        "question": user_query,
        "status": "pending",
        "created_at": datetime.utcnow().isoformat() + "Z",
        "agent_name": None,
        "agent_answer": None,
        "resolved_at": None
    }
    escalations.append(entry)
    save_escalations()

    reply = (
        "I’m not sure how to solve that yet. I've created a ticket for a human support agent."
    )
    return jsonify({"reply": reply, "escalation_id": esc_id})


# ---------------------
# Other endpoints unchanged
# ---------------------
@app.route("/api/escalations", methods=["GET"])
def get_escalations():
    status = request.args.get("status")
    if status:
        filtered = [e for e in escalations if e["status"] == status]
        return jsonify(filtered)
    return jsonify(escalations)


@app.route("/api/escalation/<int:esc_id>", methods=["GET"])
def get_escalation(esc_id):
    for e in escalations:
        if e["id"] == esc_id:
            return jsonify(e)
    return jsonify({"error": "not found"}), 404


@app.route("/api/respond", methods=["POST"])
def respond():
    data = request.get_json()
    esc_id = data.get("id")
    answer = data.get("answer", "").strip()
    agent_name = data.get("agent_name", "Agent").strip()

    if not esc_id or not answer:
        return jsonify({"status": "error", "message": "Missing id or answer"}), 400

    for e in escalations:
        if e["id"] == int(esc_id):
            if e["status"] == "resolved":
                return jsonify({"status": "error", "message": "Already resolved"}), 400

            question = e["question"]
            knowledge_base[question] = answer
            save_kb()

            e["status"] = "resolved"
            e["agent_name"] = agent_name
            e["agent_answer"] = answer
            e["resolved_at"] = datetime.utcnow().isoformat() + "Z"
            save_escalations()

            return jsonify({
                "status": "success",
                "message": "Saved and marked resolved",
                "question": question,
                "answer": answer
            })

    return jsonify({"status": "error", "message": "Escalation not found"}), 404


@app.route("/api/knowledge", methods=["GET"])
def get_knowledge():
    return jsonify(knowledge_base)


if __name__ == "__main__":
    app.run(debug=True)
