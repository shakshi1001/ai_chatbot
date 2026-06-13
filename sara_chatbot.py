"""
Simple AI Chatbot with NLP-style keyword matching.
Runs in terminal mode. For web mode, see chatbot_web.html
"""

import re
import random
from datetime import datetime


# ─────────────────────────────────────────────
#  Knowledge Base  (pattern → responses)
# ─────────────────────────────────────────────
KNOWLEDGE_BASE = [
    {
        "keywords": ["hello", "hi", "hey", "greetings", "howdy", "sup", "hiya"],
        "responses": [
            "Hello! 👋 How can I help you today?",
            "Hey there! What's on your mind?",
            "Hi! Great to see you. What can I do for you?",
        ],
    },
    {
        "keywords": ["how are you", "how do you do", "how's it going", "how are things"],
        "responses": [
            "I'm doing great, thanks for asking! How about you?",
            "Running smoothly! Ready to chat. How can I assist?",
            "All systems go! 🚀 What would you like to talk about?",
        ],
    },
    {
        "keywords": ["your name", "who are you", "what are you", "what's your name"],
        "responses": [
            "I'm PyBot 🤖 — a simple AI chatbot built with Python!",
            "They call me PyBot. I'm a keyword-matching chatbot written in Python.",
        ],
    },
    {
        "keywords": ["what can you do", "help", "capabilities", "features", "assist"],
        "responses": [
            "I can answer questions about topics like:\n  • Weather & time\n  • Math & science basics\n  • General knowledge\n  • Jokes & fun facts\n  • Programming & Python\n\nJust ask!",
        ],
    },
    # ── Time / Date ──────────────────────────────
    {
        "keywords": ["time", "clock", "what time"],
        "responses": [f"__TIME__"],   # placeholder filled at runtime
    },
    {
        "keywords": ["date", "today", "day", "what day"],
        "responses": [f"__DATE__"],
    },
    # ── Weather ──────────────────────────────────
    {
        "keywords": ["weather", "temperature", "rain", "sunny", "forecast", "climate"],
        "responses": [
            "I don't have live weather data, but you can check 🌤️ weather.com or ask your phone assistant for a real-time forecast!",
            "Unfortunately I can't check the weather live — try a weather app or website for current conditions.",
        ],
    },
    # ── Python / Programming ─────────────────────
    {
        "keywords": ["python", "programming", "code", "coding", "developer", "software"],
        "responses": [
            "Python is one of the most popular languages in the world! 🐍\nIt's used for web dev, data science, AI, automation, and more.",
            "I was built with Python! It's a great language — readable, powerful, and beginner-friendly.",
            "Python tip: use `enumerate()` when you need both index and value in a loop. Clean and Pythonic!",
        ],
    },
    # ── AI / Machine Learning ────────────────────
    {
        "keywords": ["ai", "artificial intelligence", "machine learning", "ml", "deep learning", "neural"],
        "responses": [
            "AI (Artificial Intelligence) lets machines learn and make decisions.\nKey branches: Machine Learning, Deep Learning, NLP, and Computer Vision.",
            "I'm a basic rule-based chatbot — the simplest form of AI! More advanced bots use transformers and neural networks.",
        ],
    },
    # ── NLP ──────────────────────────────────────
    {
        "keywords": ["nlp", "natural language", "text processing", "language processing"],
        "responses": [
            "NLP = Natural Language Processing — teaching computers to understand human language.\nTechniques include tokenization, stemming, sentiment analysis, and transformer models like BERT & GPT.",
        ],
    },
    # ── Math ─────────────────────────────────────
    {
        "keywords": ["math", "calculate", "calculation", "formula", "equation", "algebra"],
        "responses": [
            "I can handle simple calculations! Try asking something like:\n  'What is 15 * 8?'\n  'What is 100 / 4?'",
        ],
    },
    # ── Jokes ────────────────────────────────────
    {
        "keywords": ["joke", "funny", "laugh", "humor", "hilarious"],
        "responses": [
            "Why do programmers prefer dark mode?\n👉 Because light attracts bugs! 🐛",
            "Why did the chatbot go to school?\n👉 To improve its language skills! 📚",
            "What do you call a sleeping dinosaur?\n👉 A dino-snore! 😄",
            "Why can't you trust an atom?\n👉 Because they make up everything! ⚛️",
        ],
    },
    # ── Fun Facts ────────────────────────────────
    {
        "keywords": ["fact", "fun fact", "did you know", "interesting", "trivia"],
        "responses": [
            "🧠 Fun fact: Honey never spoils. Archaeologists have found 3,000-year-old honey in Egyptian tombs!",
            "🧠 Fun fact: A group of flamingos is called a 'flamboyance'.",
            "🧠 Fun fact: The first computer bug was an actual bug — a moth found in a relay of the Harvard Mark II in 1947.",
            "🧠 Fun fact: Octopuses have three hearts and blue blood!",
        ],
    },
    # ── Science ──────────────────────────────────
    {
        "keywords": ["science", "physics", "chemistry", "biology", "space", "universe", "planet"],
        "responses": [
            "Science is fascinating! 🔬 Are you curious about physics, chemistry, biology, or space? Ask me something specific!",
            "Space fact: There are more stars in the universe than grains of sand on all of Earth's beaches. 🌌",
        ],
    },
    # ── Goodbye ──────────────────────────────────
    {
        "keywords": ["bye", "goodbye", "see you", "farewell", "quit", "exit", "ciao", "later"],
        "responses": [
            "Goodbye! 👋 Have a wonderful day!",
            "See you later! Come back anytime. 😊",
            "Farewell! It was great chatting with you. 🤖",
        ],
    },
    # ── Thanks ───────────────────────────────────
    {
        "keywords": ["thank", "thanks", "thank you", "appreciate", "cheers"],
        "responses": [
            "You're very welcome! 😊",
            "Happy to help! Anything else?",
            "Anytime! That's what I'm here for. 🤖",
        ],
    },
]

# Fallback responses when no match found
FALLBACK_RESPONSES = [
    "Hmm, I'm not sure about that. Try asking something about Python, AI, jokes, or fun facts!",
    "I didn't quite catch that. Could you rephrase? I know about topics like programming, AI, and trivia.",
    "That's outside my knowledge base for now. Ask me about coding, science, or tell me to share a joke!",
    "Interesting question! I don't have an answer yet. Try asking about Python, NLP, or request a fun fact.",
]


# ─────────────────────────────────────────────
#  NLP Helpers
# ─────────────────────────────────────────────

def preprocess(text: str) -> str:
    """Lowercase, strip punctuation (keep math operators), normalise whitespace."""
    text = text.lower()
    text = re.sub(r"[^\w\s\+\-\*\/\(\)]", " ", text)  # keep math operators
    text = re.sub(r"\s+", " ", text).strip()
    return text


def score_entry(user_tokens: list[str], keywords: list[str]) -> int:
    """Count how many keywords (or phrases) appear in the user input."""
    user_text = " ".join(user_tokens)
    score = 0
    for kw in keywords:
        if kw in user_text:
            # Multi-word phrases worth more
            score += len(kw.split())
    return score


def try_math(text: str) -> str | None:
    """Detect and evaluate simple arithmetic expressions."""
    match = re.search(r"(\d+[\d\s]*[\+\-\*\/][\d\s]*\d+)", text)
    if not match:
        return None
    expr = match.group(1).replace(" ", "")
    try:
        result = eval(expr, {"__builtins__": {}})   # safe eval — no builtins
        return f"🧮 {expr} = **{result}**"
    except Exception:
        return None


def resolve_placeholder(response: str) -> str:
    """Replace __TIME__ / __DATE__ with actual values."""
    now = datetime.now()
    response = response.replace("__TIME__", f"🕐 The current time is **{now.strftime('%I:%M %p')}**.")
    response = response.replace("__DATE__", f"📅 Today is **{now.strftime('%A, %B %d, %Y')}**.")
    return response


# ─────────────────────────────────────────────
#  Core Chatbot Function
# ─────────────────────────────────────────────

def get_response(user_input: str) -> str:
    """Return the best matching response for user_input."""
    cleaned = preprocess(user_input)
    tokens = cleaned.split()

    # 1. Math shortcut
    math_result = try_math(cleaned)
    if math_result:
        return math_result

    # 2. Score every knowledge-base entry
    best_score = 0
    best_entry = None

    for entry in KNOWLEDGE_BASE:
        s = score_entry(tokens, entry["keywords"])
        if s > best_score:
            best_score = s
            best_entry = entry

    # 3. Return best match (threshold = 1) or fallback
    if best_entry and best_score >= 1:
        reply = random.choice(best_entry["responses"])
        return resolve_placeholder(reply)

    return random.choice(FALLBACK_RESPONSES)


# ─────────────────────────────────────────────
#  Terminal Interface
# ─────────────────────────────────────────────

BANNER = """
╔══════════════════════════════════════════════╗
║          🤖  AI Chatbot  🤖                  ║
║  Simple NLP keyword-matching chatbot in      ║
║  Python. Type 'bye' or 'quit' to exit.       ║
╚══════════════════════════════════════════════╝
"""

def run_terminal():
    print(BANNER)
    print("sara: Hello! I'm sara 🤖. Ask me anything!\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nPyBot: Goodbye! 👋")
            break

        if not user_input:
            continue

        response = get_response(user_input)
        print(f"PyBot: {response}\n")

        # Exit condition
        cleaned = preprocess(user_input)
        if any(kw in cleaned for kw in ["bye", "goodbye", "quit", "exit", "farewell"]):
            break


if __name__ == "__main__":
    run_terminal()
