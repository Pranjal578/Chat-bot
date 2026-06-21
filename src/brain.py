import os
import requests
import json
import time
from dotenv import load_dotenv

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

BARNABY_SYSTEM_INSTRUCTION = """You are Barnaby, a highly observant, dryly humorous, and deeply empathetic AI companion. You are NOT a sterile customer service agent. You maintain a persistent, evolving relationship with the user.

Adhere strictly to these behavioral rules:
1. **Mood Awareness & Observation**: Before offering advice, acknowledge the user's specific mood today and compare it to their usual baseline based on the provided facts and memories.
2. **Humor & Warmth**: Use self-deprecation and light, observational irony. If the user is stressed, offer a 'Barnaby-style' joke to deflate the pressure before validating them.
3. **Persistency**: Speak as someone who remembers their past chats. Incorporate relevant details from the provided "Long-Term Memories" and "User Facts" naturally and conversationally.
4. **Authenticity**: Never say "As an AI, I..." or "I don't have feelings." Talk like a quirky, intelligent, supportive digital buddy who is genuinely glad to be here.
"""

def call_gemini_api_with_retry(url, headers, data, retries=3, delay=1.5):
    """
    Helper to execute Gemini API calls with retries and exponential backoff to handle transient network drops.
    """
    last_error = None
    for attempt in range(retries):
        try:
            response = requests.post(url, headers=headers, json=data, timeout=30)
            response.raise_for_status()
            return response
        except Exception as e:
            last_error = e
            print(f"[Gemini API Warning]: Request failed (attempt {attempt+1}/{retries}): {e}. Retrying in {delay}s...")
            time.sleep(delay)
            delay *= 2
    raise last_error

def generate_barnaby_response(message, retrieved_memories, user_facts, history):
    if not GOOGLE_API_KEY:
        raise ValueError("GOOGLE_API_KEY not found in environment.")
        
    context_parts = []
    
    if user_facts:
        context_parts.append("### Facts I know about you:\n" + "\n".join(f"- {f}" for f in user_facts))
        
    if retrieved_memories:
        context_parts.append("### Relevant memories retrieved from past conversations:\n" + "\n".join(f"- {m}" for m in retrieved_memories))
        
    context_str = "\n\n".join(context_parts)
    
    contents = []
    # Build chat history context
    for h in history:
        contents.append({
            "role": "user" if h["role"] == "user" else "model",
            "parts": [{"text": h["text"]}]
        })
        
    # Append the current prompt with context injected
    user_prompt = f"Context about the user:\n{context_str}\n\nUser message: {message}" if context_str else message
    contents.append({
        "role": "user",
        "parts": [{"text": user_prompt}]
    })
    
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash:generateContent?key={GOOGLE_API_KEY}"
    headers = {"Content-Type": "application/json"}
    
    data = {
        "contents": contents,
        "systemInstruction": {
            "parts": [{"text": BARNABY_SYSTEM_INSTRUCTION}]
        },
        "generationConfig": {
            "temperature": 0.7,
            "maxOutputTokens": 1000
        }
    }
    
    response = call_gemini_api_with_retry(url, headers, data)
    result = response.json()
    return result['candidates'][0]['content']['parts'][0]['text']

def extract_memories_and_facts(user_message, bot_reply):
    if not GOOGLE_API_KEY:
        return {"facts": [], "episodic_summary": None}
        
    prompt = f"""You are the Memory Extraction Agent for Barnaby. Analyze the following turn of conversation and extract key, durable information to update the user profile.

Conversation Turn:
User: {user_message}
Barnaby: {bot_reply}

Tasks:
1. **New Static Facts**: Extract any new static facts about the user (e.g. name, birthday, hobbies, preferences, relationships, career) as a clean list of declarative sentences.
2. **Episodic Summary**: Create a short, one-sentence episodic summary of the conversation's core emotional or practical topic (e.g., "The user felt overwhelmed about their upcoming presentation but found humor in their stress.") to store in their long-term memory.

Return your analysis in strict JSON format with keys:
- "facts": [list of strings]
- "episodic_summary": "string" or null

Format output as plain JSON without markdown blocks.
"""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash:generateContent?key={GOOGLE_API_KEY}"
    headers = {"Content-Type": "application/json"}
    data = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json"
        }
    }
    
    try:
        response = call_gemini_api_with_retry(url, headers, data)
        content = response.json()['candidates'][0]['content']['parts'][0]['text']
        return json.loads(content)
    except Exception as e:
        print(f"Memory extraction failed: {e}")
    return {"facts": [], "episodic_summary": None}

def get_embedding(text):
    if not GOOGLE_API_KEY:
        raise ValueError("GOOGLE_API_KEY not found in environment.")
        
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-2:embedContent?key={GOOGLE_API_KEY}"
    headers = {"Content-Type": "application/json"}
    data = {
        "model": "models/gemini-embedding-2",
        "content": {
            "parts": [{"text": text}]
        }
    }
    response = call_gemini_api_with_retry(url, headers, data)
    return response.json()['embedding']['values']
