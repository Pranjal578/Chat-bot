import sqlite3
import os
import json
import numpy as np
from datetime import datetime

# Setup directories and db path
DB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
DB_PATH = os.path.join(DB_DIR, "user_profile.db")

def init_db():
    os.makedirs(DB_DIR, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # 1. memories (long-term episodic/semantic storage)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            content TEXT NOT NULL,
            embedding TEXT NOT NULL, -- JSON serialized list of floats
            category TEXT DEFAULT 'episodic',
            created_at TEXT NOT NULL
        )
    """)
    
    # 2. facts (structured, explicit declarative facts about the user)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS facts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fact TEXT NOT NULL UNIQUE,
            updated_at TEXT NOT NULL
        )
    """)
    
    # 3. chats (working memory for current persistent session context)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS chats (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            role TEXT NOT NULL, -- 'user' or 'model'
            message TEXT NOT NULL,
            timestamp TEXT NOT NULL
        )
    """)
    
    # 4. safety_logs (records of critical safety guardrail triggers)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS safety_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            message TEXT NOT NULL,
            triggered_keywords TEXT NOT NULL,
            timestamp TEXT NOT NULL
        )
    """)
    
    conn.commit()
    conn.close()

# --- Facts CRUD ---
def save_fact(fact):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    now = datetime.now().isoformat()
    try:
        cursor.execute("INSERT OR REPLACE INTO facts (fact, updated_at) VALUES (?, ?)", (fact.strip(), now))
        conn.commit()
    except Exception as e:
        print(f"Failed to save fact '{fact}': {e}")
    finally:
        conn.close()

def delete_fact(fact_id):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM facts WHERE id = ?", (fact_id,))
    conn.commit()
    conn.close()

def get_all_facts():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT id, fact, updated_at FROM facts ORDER BY id DESC")
    rows = cursor.fetchall()
    conn.close()
    return [{"id": r[0], "fact": r[1], "updated_at": r[2]} for r in rows]

# --- Episodic Memories CRUD ---
def save_episodic_memory(content, embedding, category='episodic'):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    now = datetime.now().isoformat()
    emb_str = json.dumps(embedding)
    cursor.execute(
        "INSERT INTO memories (content, embedding, category, created_at) VALUES (?, ?, ?, ?)",
        (content.strip(), emb_str, category, now)
    )
    conn.commit()
    conn.close()

def get_relevant_memories(query_embedding, top_k=3):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT id, content, embedding FROM memories")
    rows = cursor.fetchall()
    conn.close()
    
    if not rows:
        return []
        
    query_vector = np.array(query_embedding, dtype=np.float32)
    query_norm = np.linalg.norm(query_vector)
    if query_norm == 0:
        return []
        
    scores = []
    for mem_id, content, emb_str in rows:
        try:
            emb_list = json.loads(emb_str)
            mem_vector = np.array(emb_list, dtype=np.float32)
            mem_norm = np.linalg.norm(mem_vector)
            if mem_norm == 0:
                continue
            # Cosine similarity
            similarity = np.dot(query_vector, mem_vector) / (query_norm * mem_norm)
            scores.append((similarity, content))
        except Exception as e:
            print(f"Error parsing embedding for memory {mem_id}: {e}")
            
    # Sort descending by similarity score
    scores.sort(key=lambda x: x[0], reverse=True)
    return [content for score, content in scores[:top_k] if score > 0.35]  # simple relevance threshold

def get_all_memories():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT id, content, category, created_at FROM memories ORDER BY id DESC")
    rows = cursor.fetchall()
    conn.close()
    return [{"id": r[0], "content": r[1], "category": r[2], "created_at": r[3]} for r in rows]

def delete_memory(memory_id):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
    conn.commit()
    conn.close()

# --- Chat History CRUD ---
def save_chat_turn(role, message):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    now = datetime.now().isoformat()
    cursor.execute("INSERT INTO chats (role, message, timestamp) VALUES (?, ?, ?)", (role, message, now))
    conn.commit()
    conn.close()

def get_chat_history(limit=15):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT role, message FROM chats ORDER BY id DESC LIMIT ?", (limit,))
    rows = cursor.fetchall()
    conn.close()
    # Reverse so it is in chronological order
    return [{"role": r[0], "text": r[1]} for r in reversed(rows)]

def clear_chat_history():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM chats")
    conn.commit()
    conn.close()

# --- Safety Logs ---
def log_safety_incident(message, keywords):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    now = datetime.now().isoformat()
    cursor.execute(
        "INSERT INTO safety_logs (message, triggered_keywords, timestamp) VALUES (?, ?, ?)",
        (message, keywords, now)
    )
    conn.commit()
    conn.close()

def get_safety_logs():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT id, message, triggered_keywords, timestamp FROM safety_logs ORDER BY id DESC")
    rows = cursor.fetchall()
    conn.close()
    return [{"id": r[0], "message": r[1], "triggered_keywords": r[2], "timestamp": r[3]} for r in rows]
