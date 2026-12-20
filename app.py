"""EdTech - AI learning assistant built with Streamlit, Groq and YouTube."""

import copy
import html
import io
import json
import os
import re
import time
from datetime import datetime, timedelta, timezone

import requests
import streamlit as st
from groq import Groq
from gtts import gTTS
from pypdf import PdfReader

st.set_page_config(
    page_title="EdTech | AI Learning Assistant",
    page_icon="🎓",
    layout="wide",
)

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
DEFAULT_MODEL = "openai/gpt-oss-120b"  # Groq-hosted OpenAI open-weight model
LEVELS = ["Beginner", "Intermediate", "Advanced"]
DIFFICULTIES = ["Easy", "Medium", "Hard"]
LANGUAGES = {
    "English": "en",
    "Urdu": "ur",
    "Hindi": "hi",
    "Arabic": "ar",
    "Spanish": "es",
    "French": "fr",
    "German": "de",
}
MAX_INPUT_CHARS = 12000
CHAT_CONTEXT_MESSAGES = 8  # how many recent follow-up messages the tutor remembers
CHECK_ROUNDS = 5  # how many questions the tutor asks in "Tutor Quiz"
SUGGESTED_TOPICS = ["Photosynthesis", "Machine Learning", "Newton's Laws", "Blockchain"]
FEATURES = [
    ("📖", "Explain", "Clear, structured lessons at your level"),
    ("💬", "Ask follow-ups", "Chat with your tutor about anything unclear"),
    ("🎯", "Tutor quiz", "The tutor asks YOU questions and checks your answers"),
    ("🔊", "Listen", "Audio of every lesson in 7 languages"),
]
PKT = timezone(timedelta(hours=5))  # Asia/Karachi (UTC+05:00)

LIGHT_THEME = {
    "bg": "#F5F7FB",
    "card": "#FFFFFF",
    "text": "#1F2937",
    "muted": "#6B7280",
    "accent": "#4F46E5",
    "accent2": "#06B6D4",
    "border": "#E5E7EB",
    "sidebar": "#EEF2FF",
}
DARK_THEME = {
    "bg": "#0F172A",
    "card": "#1E293B",
    "text": "#E2E8F0",
    "muted": "#94A3B8",
    "accent": "#818CF8",
    "accent2": "#22D3EE",
    "border": "#334155",
    "sidebar": "#111C33",
}

BASE_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');

/* ---------- Base layout and theme ---------- */
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: var(--bg); }
.stApp, .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4 { color: var(--text); }
[data-testid="stSidebar"] { background: var(--sidebar); }
[data-testid="stCaptionContainer"] { color: var(--muted) !important; }
[data-testid="stVerticalBlockBorderWrapper"] > div { background: var(--card); border-radius: 16px; }
input, textarea { background: var(--card) !important; color: var(--text) !important; }

/* ---------- Components ---------- */
.hero {
    background: linear-gradient(135deg, var(--accent), var(--accent2), var(--accent));
    background-size: 200% 200%;
    border-radius: 18px; padding: 1.4rem 1.6rem; margin-bottom: 1.2rem;
    box-shadow: 0 8px 24px rgba(79, 70, 229, 0.25);
}
.hero h1 { color: #FFFFFF !important; font-size: 2rem; margin: 0 0 0.25rem 0; }
.hero p { color: #EEF2FF !important; margin: 0; }
.badge {
    display: inline-block; padding: 0.2rem 0.7rem; border-radius: 999px;
    background: var(--accent); color: #FFFFFF !important; font-size: 0.8rem; font-weight: 600;
}
.card {
    background: var(--card); border: 1px solid var(--border); border-radius: 16px;
    padding: 1rem 1.2rem; margin-bottom: 0.8rem; box-shadow: 0 4px 16px rgba(0, 0, 0, 0.06);
    color: var(--text);
}
.vid-thumb { overflow: hidden; border-radius: 12px; }
.vid-thumb img { display: block; width: 100%; border-radius: 12px; }
.vid-title { font-size: 1rem; margin: 0.6rem 0 0 0; color: var(--text); }
.score-value { font-size: 3rem; font-weight: 800; color: var(--accent); }
.empty {
    border: 2px dashed var(--border); border-radius: 16px; padding: 1.5rem;
    text-align: center; color: var(--muted);
}
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"],
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"] {
    background: var(--accent) !important; border: none !important; border-radius: 10px !important;
    color: #FFFFFF !important;
}
[data-testid="stBaseButton-primary"]:disabled, [data-testid="stBaseButton-primaryFormSubmit"]:disabled {
    opacity: 0.5;
}

/* Flip flashcards: hover (or keyboard focus) turns the card over */
.flip-card { perspective: 1000px; height: 150px; margin-bottom: 0.8rem; }
.flip-inner {
    position: relative; width: 100%; height: 100%;
    transition: transform 0.6s ease; transform-style: preserve-3d;
}
.flip-card:hover .flip-inner, .flip-card:focus-within .flip-inner { transform: rotateY(180deg); }
.flip-front, .flip-back {
    position: absolute; inset: 0; border-radius: 16px; padding: 1rem;
    display: flex; align-items: center; justify-content: center; text-align: center;
    backface-visibility: hidden; -webkit-backface-visibility: hidden;
}
.flip-front { background: var(--card); border: 1px solid var(--border); color: var(--text); font-weight: 600; }
.flip-back {
    background: linear-gradient(135deg, var(--accent), var(--accent2)); color: #FFFFFF;
    transform: rotateY(180deg); font-weight: 500;
}

/* ---------- Extra UI polish ---------- */
.stButton > button, .stFormSubmitButton > button { border-radius: 10px; font-weight: 600; }
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"] {
    background: linear-gradient(135deg, var(--accent), var(--accent2)) !important;
}
.hero-chips { margin-top: 0.8rem; display: flex; flex-wrap: wrap; gap: 0.5rem; }
.chip {
    display: inline-block; padding: 0.25rem 0.8rem; border-radius: 999px;
    background: rgba(255, 255, 255, 0.2); color: #FFFFFF !important; font-size: 0.8rem; font-weight: 600;
    border: 1px solid rgba(255, 255, 255, 0.35);
}
.feature-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 0.9rem; margin: 0.4rem 0 1.2rem 0; }
.feature {
    background: var(--card); border: 1px solid var(--border); border-radius: 16px; padding: 1.1rem;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.06); transition: transform 0.2s ease, box-shadow 0.2s ease;
    animation: fadeSlideUp 0.45s ease-out both;
}
.feature:hover { transform: translateY(-4px); box-shadow: 0 12px 26px rgba(79, 70, 229, 0.18); }
.feature .icon { font-size: 1.8rem; }
.feature h4 { margin: 0.4rem 0 0.2rem 0; color: var(--text); }
.feature p { margin: 0; color: var(--muted) !important; font-size: 0.9rem; }
.stat-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.5rem; margin: 0.8rem 0; }
.stat {
    background: var(--card); border: 1px solid var(--border); border-radius: 12px;
    padding: 0.5rem 0.2rem; text-align: center;
}
.stat b { display: block; font-size: 1.3rem; color: var(--accent); }
.stat span { font-size: 0.7rem; color: var(--muted); }
.steps { display: flex; gap: 0.5rem; align-items: center; margin: 0.4rem 0 1rem 0; flex-wrap: wrap; }
.step {
    width: 2rem; height: 2rem; border-radius: 50%; display: flex; align-items: center; justify-content: center;
    font-weight: 700; font-size: 0.85rem; background: var(--card); border: 2px solid var(--border); color: var(--muted);
}
.step.done { background: var(--accent); border-color: var(--accent); color: #FFFFFF; }
.step.current { border-color: var(--accent); color: var(--accent); box-shadow: 0 0 0 4px rgba(79, 70, 229, 0.18); }
.intro-card {
    background: var(--card); border: 1px solid var(--border); border-left: 5px solid var(--accent);
    border-radius: 16px; padding: 1.1rem 1.3rem; margin-bottom: 1rem;
}
.intro-card h3 { margin: 0 0 0.3rem 0; }
.intro-card p { margin: 0; color: var(--muted) !important; }

/* Pill-style tabs */
.stTabs [data-baseweb="tab-list"] { gap: 6px; flex-wrap: wrap; border-bottom: none; }
.stTabs [data-baseweb="tab"] {
    border-radius: 999px; padding: 0.35rem 1rem; background: var(--card); border: 1px solid var(--border);
}
.stTabs [aria-selected="true"] { background: var(--accent); border-color: var(--accent); }
.stTabs [aria-selected="true"] p { color: #FFFFFF !important; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }

/* Chat bubbles */
[data-testid="stChatMessage"] {
    background: var(--card); border: 1px solid var(--border); border-radius: 16px;
    padding: 0.8rem 1rem; margin-bottom: 0.6rem; box-shadow: 0 2px 10px rgba(0, 0, 0, 0.04);
}

/* ---------- Animations ---------- */
@keyframes fadeSlideUp {
    from { opacity: 0; transform: translateY(12px); }
    to { opacity: 1; transform: translateY(0); }
}
@keyframes gradientShift {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}
@keyframes popIn {
    0% { opacity: 0; transform: scale(0.92); }
    60% { opacity: 1; transform: scale(1.02); }
    100% { transform: scale(1); }
}
@keyframes scoreBounce {
    0% { opacity: 0; transform: scale(0.6); }
    70% { opacity: 1; transform: scale(1.12); }
    100% { transform: scale(1); }
}
@keyframes shimmer {
    0% { background-position: -200% 0; }
    100% { background-position: 200% 0; }
}

.hero { animation: fadeSlideUp 0.5s ease-out both, gradientShift 8s ease infinite; }
.card {
    animation: fadeSlideUp 0.4s ease-out both;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.card:hover { transform: translateY(-3px); box-shadow: 0 10px 24px rgba(0, 0, 0, 0.12); }
.card:hover .vid-thumb img { transform: scale(1.03); }
.vid-thumb img { transition: transform 0.25s ease; }
.empty { animation: fadeSlideUp 0.4s ease-out both; }
[data-testid="stAlert"] { animation: popIn 0.35s ease-out both; }
[data-testid="stChatMessage"] { animation: fadeSlideUp 0.35s ease-out both; }
[data-testid="stToast"] { animation: popIn 0.35s ease-out both; }
.score-value { animation: scoreBounce 0.6s ease-out both; }
.flip-card { animation: fadeSlideUp 0.4s ease-out both; }

.stButton > button {
    transition: transform 0.12s ease, filter 0.2s ease, box-shadow 0.2s ease;
}
.stButton > button:hover { transform: translateY(-1px); filter: brightness(1.06); }
.stButton > button:active { transform: scale(0.97); }

[data-testid="stProgress"] > div > div > div {
    background-image: linear-gradient(90deg, var(--accent), var(--accent2), var(--accent));
    background-size: 200% 100%;
    animation: shimmer 2s linear infinite;
}

@media (max-width: 768px) {
    .hero h1 { font-size: 1.5rem; }
    .hero { padding: 1rem; }
    .flip-card { height: 130px; }
}

@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation: none !important;
        transition: none !important;
    }
}
"""


# ----------------------------------------------------------------------------
# Follow-up area colors (added): light mode = black text on white,
# dark mode = white text on black. Scoped to the "Ask a follow-up" section only.
# ----------------------------------------------------------------------------
LIGHT_THEME.update({"fu_bg": "#FFFFFF", "fu_text": "#000000"})
DARK_THEME.update({"fu_bg": "#000000", "fu_text": "#FFFFFF"})

BASE_CSS += """
/* ---------- Follow-up area: readable black-on-white / white-on-black ---------- */
/* Form box (question input + labels) */
.st-key-followup_form {
    background: var(--fu_bg) !important; border: 1px solid var(--border) !important;
    border-radius: 16px; padding: 1rem;
}
.st-key-followup_form label, .st-key-followup_form label p, .st-key-followup_form p {
    color: var(--fu_text) !important;
}
.st-key-followup_form input {
    background: var(--fu_bg) !important; color: var(--fu_text) !important;
    border: 1px solid var(--border) !important;
}
.st-key-followup_form input::placeholder { color: var(--fu_text) !important; opacity: 0.55; }

/* Chat bubbles inside the follow-up tab (the Tutor Quiz keeps its own style) */
[data-baseweb="tab-panel"]:has(.st-key-followup_form) [data-testid="stChatMessage"] {
    background: var(--fu_bg) !important; border: 1px solid var(--border) !important;
}
[data-baseweb="tab-panel"]:has(.st-key-followup_form) [data-testid="stChatMessage"] p,
[data-baseweb="tab-panel"]:has(.st-key-followup_form) [data-testid="stChatMessage"] li,
[data-baseweb="tab-panel"]:has(.st-key-followup_form) [data-testid="stChatMessage"] span,
[data-baseweb="tab-panel"]:has(.st-key-followup_form) [data-testid="stChatMessage"] strong,
[data-baseweb="tab-panel"]:has(.st-key-followup_form) [data-testid="stChatMessage"] em,
[data-baseweb="tab-panel"]:has(.st-key-followup_form) [data-testid="stChatMessage"] h1,
[data-baseweb="tab-panel"]:has(.st-key-followup_form) [data-testid="stChatMessage"] h2,
[data-baseweb="tab-panel"]:has(.st-key-followup_form) [data-testid="stChatMessage"] h3,
[data-baseweb="tab-panel"]:has(.st-key-followup_form) [data-testid="stChatMessage"] h4 {
    color: var(--fu_text) !important;
}

/* Quick-help buttons, suggested questions and "Clear conversation" */
[class*="st-key-quick_"] button, [class*="st-key-sugg_"] button, .st-key-clear_chat button {
    background: var(--fu_bg) !important; border: 1px solid var(--border) !important;
}
[class*="st-key-quick_"] button p, [class*="st-key-sugg_"] button p, .st-key-clear_chat button p {
    color: var(--fu_text) !important;
}
"""


# ----------------------------------------------------------------------------
# "Learn next" buttons (added): same readable colors as the follow-up area
# (light mode = black text on white, dark mode = white text on black).
# ----------------------------------------------------------------------------
BASE_CSS += """
/* ---------- Learn next buttons ---------- */
[class*="st-key-related_"] button {
    background: var(--fu_bg) !important; border: 1px solid var(--border) !important;
}
[class*="st-key-related_"] button p, [class*="st-key-related_"] button span,
[class*="st-key-related_"] button div {
    color: var(--fu_text) !important;
}
[class*="st-key-related_"] button:hover, [class*="st-key-related_"] button:focus {
    background: var(--fu_bg) !important; border-color: var(--accent) !important;
}
"""


# ----------------------------------------------------------------------------
# Helpers: secrets, theme, state
# ----------------------------------------------------------------------------
def get_secret(name, default=None):
    """Read from Streamlit secrets first, then environment variables."""
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:
        pass
    return os.getenv(name, default)


def inject_css(dark):
    theme = DARK_THEME if dark else LIGHT_THEME
    variables = "".join(f"--{key}: {value};" for key, value in theme.items())
    st.markdown(f"<style>:root{{{variables}}}{BASE_CSS}</style>", unsafe_allow_html=True)


def init_state():
    defaults = {
        "active_topic": "",
        "active_level": "",
        "explanation": "",
        "videos": [],
        "video_error": None,
        "summary": "",
        "chat": [],
        "suggestions": [],
        "pending_q": None,
        "pending_topic": None,
        "understood": [],
        "feedback_seen": None,
        "sum_result": "",
        "history": [],
        "scores": [],
        "quiz": None,
        "check_chat": [],
        "check_round": 0,
        "check_done": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = copy.deepcopy(value)


def now_pkt():
    return datetime.now(PKT).strftime("%d %b %Y, %I:%M %p")


def add_history(topic, level):
    st.session_state.history.append({"Topic": topic, "Level": level, "When": now_pkt()})


def render_header(title, subtitle):
    chips = "".join(
        f'<span class="chip">{label}</span>'
        for label in ("AI tutor", "Follow-up chat", "Tutor quiz", "Videos", "Audio")
    )
    st.markdown(
        f'<div class="hero"><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p>'
        f'<div class="hero-chips">{chips}</div></div>',
        unsafe_allow_html=True,
    )


def render_empty(message):
    st.markdown(f'<div class="empty">💡 {message}</div>', unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# AI engine (Groq)
# ----------------------------------------------------------------------------
def get_groq_client():
    api_key = get_secret("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing. Add it to your Streamlit secrets or environment.")
    return Groq(api_key=api_key)


def call_llm_messages(messages, json_mode=False, temperature=0.4, max_tokens=2000):
    """Send a chat message list to Groq with retries. Raises RuntimeError with a friendly message."""
    client = get_groq_client()
    kwargs = {
        "model": get_secret("GROQ_MODEL", DEFAULT_MODEL),
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    last_error = None
    for attempt in range(3):
        try:
            response = client.chat.completions.create(**kwargs)
            content = (response.choices[0].message.content or "").strip()
            if not content:
                raise ValueError("Empty response from model.")
            return content
        except Exception as exc:  # SDK exceptions carry an HTTP status_code when available
            status = getattr(exc, "status_code", None)
            if status in (401, 403):
                raise RuntimeError("Groq rejected the API key. Check GROQ_API_KEY.") from exc
            if status == 400 and "response_format" in kwargs:
                kwargs.pop("response_format")  # model may not support JSON mode; parse text instead
            last_error = exc
            if attempt < 2:
                time.sleep(2 ** (attempt + 1))

    if getattr(last_error, "status_code", None) == 429:
        raise RuntimeError("Groq rate limit reached. Please wait a minute and try again.")
    raise RuntimeError("The AI service is unavailable right now. Please try again shortly.") from last_error


def call_llm(system_prompt, user_prompt, json_mode=False, temperature=0.4, max_tokens=2000):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    return call_llm_messages(messages, json_mode=json_mode, temperature=temperature, max_tokens=max_tokens)


def extract_json(raw):
    """Parse JSON from model output, tolerating extra text around it."""
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                return None
        return None


def call_json(system_prompt, user_prompt, max_tokens=900, temperature=0.4):
    """Call the model in JSON mode and return a validated dict, or raise RuntimeError."""
    raw = call_llm(system_prompt, user_prompt, json_mode=True, temperature=temperature, max_tokens=max_tokens)
    data = extract_json(raw)
    if not isinstance(data, dict):
        raise RuntimeError("The AI returned an unexpected format. Please try again.")
    return data


def clean_pairs(items, keys):
    """Keep only dict items where every required key has text."""
    cleaned = []
    for item in items if isinstance(items, list) else []:
        if isinstance(item, dict) and all(str(item.get(k, "")).strip() for k in keys):
            cleaned.append({k: str(item[k]).strip() for k in keys})
    return cleaned


def clean_strings(items):
    if not isinstance(items, list):
        return []
    return [str(item).strip() for item in items if str(item).strip()]


def parse_quiz(raw):
    """Validate quiz JSON and keep only well-formed questions."""
    data = extract_json(raw)
    items = data.get("questions", []) if isinstance(data, dict) else []
    valid = []
    for item in items:
        try:
            question = str(item["question"]).strip()
            options = [str(opt).strip() for opt in item["options"]]
            answer_index = int(item["answer_index"])
            explanation = str(item.get("explanation", "")).strip()
        except (KeyError, TypeError, ValueError):
            continue
        if (
            not question
            or len(options) != 4
            or len(set(options)) != 4
            or any(not opt for opt in options)
            or not 0 <= answer_index <= 3
        ):
            continue
        valid.append({
            "question": question,
            "options": options,
            "answer_index": answer_index,
            "explanation": explanation or "No explanation provided.",
        })
    return valid


TUTOR_SYSTEM = (
    "You are a patient, friendly tutor. A student is following a lesson and may not understand part of it. "
    "Answer their question using the lesson as your main context. If they seem confused, simplify, use "
    "everyday analogies, and check understanding with a short question at the end. Use Markdown. "
    "Keep answers under 250 words. Never invent facts that contradict the lesson."
)

# Plain JSON shape hints (kept out of f-strings on purpose, so braces stay literal).
SHAPE_TERMS = '{"terms": [{"term": "...", "definition": "..."}]}'
SHAPE_CARDS = '{"cards": [{"front": "...", "back": "..."}]}'
SHAPE_TOPICS = '{"topics": ["...", "...", "...", "..."]}'
SHAPE_QUESTIONS = '{"questions": ["...", "...", "..."]}'


@st.cache_data(ttl=3600, show_spinner=False, max_entries=100)
def explain_topic(topic, level):
    system = (
        "You are an expert teacher. You explain topics clearly, accurately and in a structured way. "
        "Never invent facts."
    )
    user = (
        f"Explain the topic '{topic}' for a {level} learner. Use exactly these Markdown sections:\n"
        "## Introduction (2-3 sentences)\n"
        "## Key Concepts (bullet points)\n"
        "## Examples (at least two, concrete)\n"
        "## Summary (3-4 sentences)\n"
        "Keep it under 600 words."
    )
    return call_llm(system, user, max_tokens=1800)


@st.cache_data(ttl=3600, show_spinner=False, max_entries=100)
def summarize_text(text):
    system = "You write precise, faithful summaries. You never add information that is not in the text."
    user = (
        "Summarize the text below in exactly 5 concise bullet points. "
        "Start each bullet with '- '. Output only the bullets.\n\n"
        f"TEXT:\n{text}"
    )
    return call_llm(system, user, temperature=0.2, max_tokens=700)


@st.cache_data(ttl=3600, show_spinner=False, max_entries=50)
def generate_quiz(topic, difficulty, count):
    schema = (
        '{"questions": [{"question": "...", "options": ["...", "...", "...", "..."], '
        '"answer_index": 0, "explanation": "..."}]}'
    )
    system = "You create accurate multiple-choice quizzes. You respond only with valid JSON."
    user = (
        f'Create {count} multiple-choice questions about "{topic}" at {difficulty} difficulty. '
        f"Return only JSON in this exact shape: {schema}. "
        "Rules: exactly 4 options per question; answer_index is 0, 1, 2 or 3 and points to the single "
        "correct option; all options must be distinct; explanation is one or two sentences."
    )
    raw = call_llm(system, user, json_mode=True, temperature=0.5, max_tokens=3000)
    questions = parse_quiz(raw)
    if not questions:
        raise RuntimeError("Could not build a valid quiz for this topic. Please try again.")
    return questions[:count]


@st.cache_data(ttl=3600, show_spinner=False, max_entries=100)
def generate_key_terms(topic, level):
    system = "You are a precise teacher who writes clear, accurate glossaries."
    user = (
        f"List the 6 to 8 most important key terms for '{topic}' at a {level} level. "
        "Each definition must be one clear sentence. Return only JSON in this shape: " + SHAPE_TERMS
    )
    data = call_json(system, user, max_tokens=900)
    return clean_pairs(data.get("terms", []), ("term", "definition"))


@st.cache_data(ttl=3600, show_spinner=False, max_entries=100)
def generate_flashcards(topic, level):
    system = "You create effective study flashcards."
    user = (
        f"Create 8 flashcards for '{topic}' at a {level} level. The front is a short question or term. "
        "The back is a concise answer of one or two sentences. Return only JSON in this shape: " + SHAPE_CARDS
    )
    data = call_json(system, user, max_tokens=1200)
    return clean_pairs(data.get("cards", []), ("front", "back"))


@st.cache_data(ttl=3600, show_spinner=False, max_entries=100)
def generate_related_topics(topic, level):
    system = "You plan sensible learning paths."
    user = (
        f"Suggest 4 related topics a {level} learner should study next after '{topic}'. "
        "Keep each name under 5 words. Return only JSON in this shape: " + SHAPE_TOPICS
    )
    data = call_json(system, user, max_tokens=300)
    return clean_strings(data.get("topics", []))[:4]


@st.cache_data(ttl=3600, show_spinner=False, max_entries=100)
def generate_starter_questions(topic, level):
    system = "You suggest helpful questions students ask after reading a lesson."
    user = (
        f"A {level} learner just read an explanation of '{topic}'. Suggest 3 short follow-up questions "
        "they could ask next to understand it better. Return only JSON in this shape: " + SHAPE_QUESTIONS
    )
    data = call_json(system, user, max_tokens=300, temperature=0.6)
    return clean_strings(data.get("questions", []))[:3]


def suggest_followups(topic, question, answer):
    """Suggest related questions after each tutor answer."""
    system = "You suggest helpful follow-up questions for students."
    user = (
        f"Topic: {topic}\nThe student asked: {question}\nThe tutor answered: {answer[:1200]}\n\n"
        "Suggest 3 short related questions the student could ask next to understand this better. "
        "Return only JSON in this shape: " + SHAPE_QUESTIONS
    )
    data = call_json(system, user, max_tokens=300, temperature=0.6)
    return clean_strings(data.get("questions", []))[:3]


def ask_followup(question):
    """Answer a follow-up question in the context of the current lesson, keeping chat memory."""
    question = question.strip()
    if not question:
        return
    st.session_state.chat.append({"role": "user", "content": question})

    lesson = st.session_state.explanation[:MAX_INPUT_CHARS]
    messages = [{
        "role": "system",
        "content": f"{TUTOR_SYSTEM}\n\nTOPIC: {st.session_state.active_topic}\n"
                   f"LEVEL: {st.session_state.active_level}\n\nLESSON:\n{lesson}",
    }]
    messages += st.session_state.chat[-CHAT_CONTEXT_MESSAGES:]

    with st.spinner("Thinking..."):
        try:
            answer = call_llm_messages(messages, temperature=0.4, max_tokens=800)
        except RuntimeError as exc:
            st.session_state.chat.pop()  # drop the unanswered question so the user can retry
            st.error(str(exc))
            return

    st.session_state.chat.append({"role": "assistant", "content": answer})
    try:
        st.session_state.suggestions = suggest_followups(st.session_state.active_topic, question, answer)
    except RuntimeError:
        st.session_state.suggestions = []  # suggestions are optional; the answer still shows
    st.toast("Tutor answered your question", icon="💬")


def explain_question(question, options, correct_option, topic):
    """Explain a quiz answer more deeply when the student is still confused."""
    user = (
        f"Topic: {topic}\n"
        f"Question: {question}\n"
        f"Options: {', '.join(options)}\n"
        f"Correct answer: {correct_option}\n\n"
        "The student is still confused. Explain why the correct answer is right, why the common wrong "
        "options are wrong, and give one simple analogy. Keep it under 200 words."
    )
    return call_llm(TUTOR_SYSTEM, user, temperature=0.4, max_tokens=500)


CHECK_SYSTEM = (
    "You are a friendly Socratic tutor testing a student on a lesson they just read. "
    "Ask exactly ONE question per message. Questions must be short, clear, and answerable in 1-3 sentences. "
    "When the student answers, begin with a verdict emoji (✅ correct, 🟡 partly correct, ❌ not correct), "
    "explain the gap in 1-2 sentences, then follow your current instruction. "
    "Never reveal the answer to a question you just asked unless the student has already answered it. "
    "Use Markdown. Keep each message under 130 words."
)


def tutor_check_step(directive):
    """Ask the model for the tutor's next message in the 'Tutor Quiz' conversation."""
    system = (
        f"{CHECK_SYSTEM}\n\nTOPIC: {st.session_state.active_topic}\nLEVEL: {st.session_state.active_level}\n\n"
        f"LESSON:\n{st.session_state.explanation[:MAX_INPUT_CHARS]}\n\nCURRENT INSTRUCTION: {directive}"
    )
    messages = [{"role": "system", "content": system}] + st.session_state.check_chat[-12:]
    if messages[-1]["role"] != "user":
        messages.append({"role": "user", "content": "Please begin."})
    return call_llm_messages(messages, temperature=0.5, max_tokens=500)


def start_check():
    st.session_state.check_chat = []
    st.session_state.check_done = False
    first = tutor_check_step(
        f"Ask question 1 of {CHECK_ROUNDS}. Make it an easy question about the lesson. Do not give the answer."
    )
    st.session_state.check_chat = [{"role": "assistant", "content": first}]
    st.session_state.check_round = 1


def answer_check(text, hint=False):
    """Send the student's answer (or a hint request) and get the tutor's feedback + next question."""
    chat = st.session_state.check_chat
    chat.append({"role": "user", "content": text})
    round_now = st.session_state.check_round
    finishing = False

    if hint:
        directive = (
            "The student is stuck. Give a short hint that does NOT reveal the answer, "
            "then repeat the current question in one line."
        )
    elif round_now >= CHECK_ROUNDS:
        finishing = True
        directive = (
            "That was the final answer. Give brief feedback on it, then a short recap: what the student "
            "understands well, and 2-3 bullet points to review. End with one encouraging sentence. "
            "Do NOT ask another question."
        )
    else:
        directive = (
            f"Give brief feedback on the answer, then ask question {round_now + 1} of {CHECK_ROUNDS}: "
            "ONE follow-up question that builds on the student's answer and goes slightly deeper."
        )

    try:
        reply = tutor_check_step(directive)
    except RuntimeError as exc:
        chat.pop()  # let the student retry
        st.error(str(exc))
        return False

    chat.append({"role": "assistant", "content": reply})
    if finishing:
        st.session_state.check_done = True
        st.toast("Tutor quiz complete!", icon="🏁")
    elif not hint:
        st.session_state.check_round = round_now + 1
    return True


# ----------------------------------------------------------------------------
# YouTube, PDF, text-to-speech
# ----------------------------------------------------------------------------
@st.cache_data(ttl=21600, show_spinner=False, max_entries=100)
def search_videos(topic, max_results=5):
    """Fetch relevant YouTube videos. Each search costs ~100 quota units, so results are cached."""
    api_key = get_secret("YOUTUBE_API_KEY")
    if not api_key:
        raise RuntimeError("YOUTUBE_API_KEY is missing, so video recommendations are unavailable.")

    params = {
        "part": "snippet",
        "q": f"{topic} explained",
        "type": "video",
        "maxResults": max_results,
        "safeSearch": "strict",
        "videoEmbeddable": "true",
        "key": api_key,
    }
    try:
        response = requests.get("https://www.googleapis.com/youtube/v3/search", params=params, timeout=15)
    except requests.RequestException as exc:
        raise RuntimeError("Could not reach YouTube. Check your connection and try again.") from exc

    if response.status_code == 403:
        raise RuntimeError("YouTube quota is used up or the API key is restricted. Try again later.")
    if response.status_code != 200:
        raise RuntimeError(f"YouTube returned an error (HTTP {response.status_code}).")

    videos = []
    for item in response.json().get("items", []):
        video_id = item.get("id", {}).get("videoId")
        if not video_id:
            continue
        snippet = item.get("snippet", {})
        thumbs = snippet.get("thumbnails", {})
        thumbnail = (thumbs.get("medium") or thumbs.get("default") or {}).get("url", "")
        videos.append({
            "title": html.unescape(snippet.get("title", "Untitled")),
            "channel": html.unescape(snippet.get("channelTitle", "")),
            "thumbnail": thumbnail,
            "url": f"https://www.youtube.com/watch?v={video_id}",
        })
    return videos


def extract_pdf_text(uploaded_file):
    reader = PdfReader(io.BytesIO(uploaded_file.getvalue()))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages).strip()


def clean_for_speech(text):
    text = re.sub(r"[#*_`>|]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:4000]  # keep audio generation fast and reliable


@st.cache_data(ttl=3600, show_spinner=False, max_entries=50)
def text_to_speech(text, lang_code):
    spoken = clean_for_speech(text)
    buffer = io.BytesIO()
    gTTS(text=spoken, lang=lang_code).write_to_fp(buffer)
    return buffer.getvalue()


# ----------------------------------------------------------------------------
# Reusable UI pieces
# ----------------------------------------------------------------------------
def render_audio(sources, key):
    """Let the user pick a text source and language, then play and download the audio."""
    sources = {label: text for label, text in sources.items() if text}
    if not sources:
        render_empty("Nothing to read yet. Generate an explanation or summary first.")
        return

    col_source, col_lang = st.columns(2)
    source = col_source.selectbox("Read aloud", list(sources), key=f"{key}_src")
    language = col_lang.selectbox("Language", list(LANGUAGES), key=f"{key}_lang")

    if st.button("🔊 Listen", type="primary", key=f"{key}_btn"):
        with st.spinner("Generating audio..."):
            try:
                st.session_state[f"{key}_audio"] = text_to_speech(sources[source], LANGUAGES[language])
                st.toast("Audio is ready", icon="🔊")
            except Exception:
                st.error("Could not generate audio. Check your internet connection and try again.")

    audio = st.session_state.get(f"{key}_audio")
    if audio:
        st.audio(audio, format="audio/mp3")
        st.download_button(
            "⬇️ Download MP3",
            data=audio,
            file_name="edtech_audio.mp3",
            mime="audio/mpeg",
            key=f"{key}_dl",
        )


# ----------------------------------------------------------------------------
# Page: Learn
# ----------------------------------------------------------------------------
def run_explanation(topic, level):
    st.session_state.video_error = None
    with st.spinner("Writing your explanation..."):
        try:
            explanation = explain_topic(topic, level)
        except RuntimeError as exc:
            st.error(str(exc))
            return
        videos = []
        try:
            videos = search_videos(topic)
        except RuntimeError as exc:
            st.session_state.video_error = str(exc)
        try:
            starters = generate_starter_questions(topic, level)
        except RuntimeError:
            starters = []

    st.session_state.active_topic = topic
    st.session_state.active_level = level
    st.session_state.explanation = explanation
    st.session_state.videos = videos
    st.session_state.summary = ""
    st.session_state.chat = []  # new topic, new conversation
    st.session_state.check_chat = []
    st.session_state.check_round = 0
    st.session_state.check_done = False
    st.session_state.suggestions = starters
    add_history(topic, level)
    st.toast("Explanation is ready", icon="✅")


def render_video_card(video):
    thumb = ""
    if video["thumbnail"]:
        thumb = f'<img src="{html.escape(video["thumbnail"])}" alt="" />'
    st.markdown(
        f'<div class="card"><div class="vid-thumb">{thumb}</div>'
        f'<h4 class="vid-title">{html.escape(video["title"])}</h4></div>',
        unsafe_allow_html=True,
    )
    st.caption(video["channel"])
    st.link_button("▶ Watch on YouTube", video["url"])


def render_videos():
    if st.session_state.video_error:
        st.info(st.session_state.video_error)
        return
    videos = st.session_state.videos
    if not videos:
        render_empty("No videos found for this topic.")
        return

    st.markdown("#### ⭐ Top pick")
    st.video(videos[0]["url"])

    st.markdown("#### More videos")
    rest = videos[1:]
    for start in range(0, len(rest), 2):
        cols = st.columns(2)
        for col, video in zip(cols, rest[start:start + 2]):
            with col:
                render_video_card(video)


def render_key_terms():
    try:
        with st.spinner("Building key terms..."):
            terms = generate_key_terms(st.session_state.active_topic, st.session_state.active_level)
    except RuntimeError as exc:
        st.error(str(exc))
        return
    if not terms:
        render_empty("No key terms were generated. Try another topic.")
        return
    for item in terms:
        st.markdown(
            f'<div class="card"><strong>{html.escape(item["term"])}</strong><br>'
            f'{html.escape(item["definition"])}</div>',
            unsafe_allow_html=True,
        )


def render_flashcards():
    try:
        with st.spinner("Creating flashcards..."):
            cards = generate_flashcards(st.session_state.active_topic, st.session_state.active_level)
    except RuntimeError as exc:
        st.error(str(exc))
        return
    if not cards:
        render_empty("No flashcards were generated. Try another topic.")
        return

    st.caption("Hover over a card (or tab to it) to flip it and see the answer.")
    cols = st.columns(2)
    for index, card in enumerate(cards):
        with cols[index % 2]:
            st.markdown(
                f'<div class="flip-card" tabindex="0"><div class="flip-inner">'
                f'<div class="flip-front">{html.escape(card["front"])}</div>'
                f'<div class="flip-back">{html.escape(card["back"])}</div>'
                f"</div></div>",
                unsafe_allow_html=True,
            )


def render_related_topics():
    st.markdown("#### 🧭 Learn next")
    try:
        with st.spinner("Finding related topics..."):
            topics = generate_related_topics(st.session_state.active_topic, st.session_state.active_level)
    except RuntimeError as exc:
        st.caption(str(exc))
        return
    if not topics:
        return
    cols = st.columns(len(topics))
    for index, (col, topic) in enumerate(zip(cols, topics)):
        with col:
            if st.button(topic, key=f"related_{index}_{topic}", use_container_width=True):
                st.session_state.pending_topic = topic
                st.rerun()


def render_learn_summary():
    st.caption("A five-point summary of the explanation.")
    if st.button("Generate 5-point summary", type="primary", key="learn_sum_btn"):
        with st.spinner("Summarizing..."):
            try:
                st.session_state.summary = summarize_text(st.session_state.explanation[:MAX_INPUT_CHARS])
                st.toast("Summary is ready", icon="📝")
            except RuntimeError as exc:
                st.error(str(exc))
    if st.session_state.summary:
        with st.container(border=True):
            st.markdown(st.session_state.summary)


def render_followup():
    """Follow-up tutor: quick help, free-text questions, suggested next questions and chat history."""
    # Handle questions queued by buttons on the previous interaction.
    if st.session_state.pending_q:
        pending = st.session_state.pending_q
        st.session_state.pending_q = None
        ask_followup(pending)

    st.markdown("#### 💬 Still confused? Ask a follow-up")
    st.caption("Ask anything about this topic. The tutor answers using this lesson as context.")

    quick_prompts = {
        "🔁 Explain more simply": "Explain this again in much simpler words, using an everyday analogy.",
        "🌍 Real-life example": "Give one clear real-life example of this topic and walk through it step by step.",
        "🪜 Step by step": "Break this topic down into small numbered steps I can follow.",
    }
    cols = st.columns(len(quick_prompts))
    for index, (col, (label, prompt)) in enumerate(zip(cols, quick_prompts.items())):
        with col:
            if st.button(label, key=f"quick_{index}", use_container_width=True):
                st.session_state.pending_q = prompt
                st.rerun()

    # Placeholder so the conversation appears above the input box after processing.
    chat_box = st.container()

    with st.form("followup_form", clear_on_submit=True):
        question = st.text_input(
            "Your question",
            placeholder="e.g. Why does this step matter?",
            max_chars=300,
        )
        submitted = st.form_submit_button("Ask", type="primary")

    if submitted:
        if question.strip():
            ask_followup(question)
        else:
            st.warning("Please type a question first.")

    with chat_box:
        for message in st.session_state.chat:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        if st.session_state.suggestions:
            st.markdown("**💡 You can also ask:**")
            for index, suggestion in enumerate(st.session_state.suggestions):
                if st.button(suggestion, key=f"sugg_{index}_{len(st.session_state.chat)}", use_container_width=True):
                    st.session_state.pending_q = suggestion
                    st.rerun()

        if st.session_state.chat:
            if st.button("Clear conversation", key="clear_chat"):
                st.session_state.chat = []
                st.rerun()


def render_landing():
    """Welcome screen shown before the first topic."""
    cards = "".join(
        f'<div class="feature"><div class="icon">{icon}</div><h4>{html.escape(title)}</h4>'
        f"<p>{html.escape(text)}</p></div>"
        for icon, title, text in FEATURES
    )
    st.markdown(f'<div class="feature-grid">{cards}</div>', unsafe_allow_html=True)
    st.markdown("**✨ Not sure where to start? Try one of these:**")
    cols = st.columns(len(SUGGESTED_TOPICS))
    for index, (col, topic) in enumerate(zip(cols, SUGGESTED_TOPICS)):
        with col:
            if st.button(topic, key=f"landing_{index}", use_container_width=True):
                st.session_state.pending_topic = topic
                st.rerun()


def render_steps(current, total, all_done):
    dots = []
    for number in range(1, total + 1):
        if all_done or number < current:
            dots.append(f'<div class="step done">✓</div>')
        elif number == current:
            dots.append(f'<div class="step current">{number}</div>')
        else:
            dots.append(f'<div class="step">{number}</div>')
    st.markdown(f'<div class="steps">{"".join(dots)}</div>', unsafe_allow_html=True)


def render_check_understanding():
    """Tutor Quiz: the model asks the student questions, grades answers and asks follow-ups."""
    chat = st.session_state.check_chat

    if not chat:
        st.markdown(
            '<div class="intro-card"><h3>🎯 Let the tutor quiz you</h3>'
            f"<p>The tutor will ask you {CHECK_ROUNDS} questions about this topic, check each answer, "
            "and ask smarter follow-up questions based on what you say.</p></div>",
            unsafe_allow_html=True,
        )
        if st.button("Start tutor quiz", type="primary", key="check_start"):
            with st.spinner("Tutor is preparing the first question..."):
                try:
                    start_check()
                except RuntimeError as exc:
                    st.error(str(exc))
                    return
            st.rerun()
        return

    render_steps(st.session_state.check_round, CHECK_ROUNDS, st.session_state.check_done)

    for message in chat:
        with st.chat_message(message["role"], avatar="🧑‍🏫" if message["role"] == "assistant" else "🧑‍🎓"):
            st.markdown(message["content"])

    if st.session_state.check_done:
        st.success("🏁 You finished the tutor quiz. Review the recap above.")
    else:
        with st.form("check_form", clear_on_submit=True):
            answer = st.text_area("Your answer", placeholder="Type your answer here...", max_chars=600, height=110)
            sent = st.form_submit_button("Send answer", type="primary")
        if sent:
            if answer.strip():
                with st.spinner("Tutor is checking your answer..."):
                    ok = answer_check(answer.strip())
                if ok:
                    st.rerun()
            else:
                st.warning("Please type an answer first.")
        if st.button("💡 Give me a hint", key="check_hint"):
            with st.spinner("Thinking of a hint..."):
                ok = answer_check("I'm stuck. Can I get a hint?", hint=True)
            if ok:
                st.rerun()

    if st.button("🔄 Restart tutor quiz", key="check_restart"):
        st.session_state.check_chat = []
        st.session_state.check_round = 0
        st.session_state.check_done = False
        st.rerun()


def render_learn():
    render_header("Learn anything", "Type a topic, choose your level, and get a clear, structured explanation.")

    # Handle a related-topic click from the previous interaction.
    if st.session_state.pending_topic:
        next_topic = st.session_state.pending_topic
        st.session_state.pending_topic = None
        run_explanation(next_topic, st.session_state.active_level or LEVELS[0])

    with st.form("learn_form"):
        col_topic, col_level = st.columns([3, 1])
        topic = col_topic.text_input("Topic", placeholder="e.g. Photosynthesis", max_chars=100)
        level = col_level.selectbox("Level", LEVELS)
        submitted = st.form_submit_button("Explain topic", type="primary")

    if submitted:
        if topic.strip():
            run_explanation(topic.strip(), level)
        else:
            st.warning("Please enter a topic first.")

    if not st.session_state.active_topic:
        render_landing()
        return

    current = st.session_state.active_topic
    tab_explain, tab_check, tab_terms, tab_cards, tab_videos, tab_summary, tab_audio = st.tabs(
        ["📖 Explanation", "🎯 Tutor Quiz", "🧠 Key Terms", "🃏 Flashcards", "🎥 Videos", "📝 Summary", "🔊 Audio"]
    )

    with tab_explain:
        st.markdown(f'<span class="badge">{st.session_state.active_level}</span>', unsafe_allow_html=True)

        # "I understand" tracking
        understood_list = st.session_state.understood
        checked = st.checkbox(
            "✅ I understand this topic",
            value=current in understood_list,
            key=f"understood_{current}",
        )
        if checked and current not in understood_list:
            understood_list.append(current)
            st.toast(f"Marked '{current}' as understood", icon="🎉")
        elif not checked and current in understood_list:
            understood_list.remove(current)

        with st.container(border=True):
            st.markdown(st.session_state.explanation)

        # Feedback on the explanation
        feedback = st.feedback("thumbs", key=f"feedback_{current}")
        if feedback is not None and st.session_state.feedback_seen != f"{current}:{feedback}":
            st.session_state.feedback_seen = f"{current}:{feedback}"
            st.toast("Thanks for your feedback!", icon="🙏")

        render_related_topics()
        render_followup()

    with tab_check:
        render_check_understanding()
    with tab_terms:
        render_key_terms()
    with tab_cards:
        render_flashcards()
    with tab_videos:
        render_videos()
    with tab_summary:
        render_learn_summary()
    with tab_audio:
        render_audio(
            {"Explanation": st.session_state.explanation, "Summary": st.session_state.summary},
            key="learn_audio",
        )


# ----------------------------------------------------------------------------
# Page: Summarize
# ----------------------------------------------------------------------------
def run_summary(text):
    if len(text) > MAX_INPUT_CHARS:
        st.info(f"Long input: only the first {MAX_INPUT_CHARS:,} characters will be summarized.")
    with st.spinner("Summarizing..."):
        try:
            st.session_state.sum_result = summarize_text(text[:MAX_INPUT_CHARS])
            st.toast("Summary is ready", icon="📝")
        except RuntimeError as exc:
            st.session_state.sum_result = ""
            st.error(str(exc))


def render_summarize():
    render_header("Summarize", "Paste any article, notes or chapter, or upload a PDF, and get five key points.")

    tab_text, tab_pdf = st.tabs(["✏️ Paste text", "📄 Upload PDF"])

    with tab_text:
        text = st.text_area(
            "Your text",
            height=220,
            placeholder="Paste at least a few sentences here...",
            key="sum_input",
        )
        if st.button("Summarize text", type="primary", key="sum_text_btn"):
            if len(text.strip()) < 80:
                st.warning("Please paste at least 80 characters of text.")
            else:
                run_summary(text.strip())

    with tab_pdf:
        pdf = st.file_uploader("Upload a PDF", type=["pdf"], key="sum_pdf")
        if st.button("Summarize PDF", type="primary", key="sum_pdf_btn", disabled=pdf is None):
            try:
                pdf_text = extract_pdf_text(pdf)
            except Exception:
                st.error("Could not read this PDF. It may be encrypted or damaged.")
            else:
                if len(pdf_text) < 80:
                    st.warning("No readable text found. Scanned PDFs need OCR before they can be summarized.")
                else:
                    run_summary(pdf_text)

    if st.session_state.sum_result:
        st.subheader("Summary")
        with st.container(border=True):
            st.markdown(st.session_state.sum_result)
        render_audio({"Summary": st.session_state.sum_result}, key="sum_audio")


# ----------------------------------------------------------------------------
# Page: Quiz
# ----------------------------------------------------------------------------
def render_question(quiz):
    index = quiz["index"]
    question = quiz["questions"][index]
    total = len(quiz["questions"])

    st.progress(index / total, text=f"Question {index + 1} of {total}")
    with st.container(border=True):
        st.markdown(f"### {question['question']}")

        if not quiz["revealed"]:
            choice = st.radio(
                "Choose one",
                options=range(4),
                format_func=lambda k: question["options"][k],
                index=None,
                key=f"choice_{index}",
            )
            if st.button("Check answer", type="primary", disabled=choice is None, key=f"check_{index}"):
                quiz["answers"].append(choice)
                quiz["revealed"] = True
                st.rerun()
        else:
            chosen = quiz["answers"][-1]
            correct = question["answer_index"]
            for option_index, option in enumerate(question["options"]):
                if option_index == correct:
                    st.success(f"✅ {option}")
                elif option_index == chosen:
                    st.error(f"❌ {option}")
                else:
                    st.markdown(f"- {option}")

            if chosen == correct:
                st.success("Correct!")
            else:
                st.error(f"Not quite. The correct answer is: {question['options'][correct]}")
            st.info(question["explanation"])

            # Deeper follow-up explanation for this question, generated on demand.
            deep = quiz["deep"].get(str(index))
            if deep is None and st.button("🤔 Still not clear? Explain more", key=f"why_{index}"):
                with st.spinner("Explaining..."):
                    try:
                        deep = explain_question(
                            question["question"],
                            question["options"],
                            question["options"][correct],
                            quiz["topic"],
                        )
                        quiz["deep"][str(index)] = deep
                    except RuntimeError as exc:
                        st.error(str(exc))
            if deep:
                with st.container(border=True):
                    st.markdown(deep)

            label = "See results" if index == total - 1 else "Next question"
            if st.button(label, type="primary", key=f"next_{index}"):
                quiz["index"] += 1
                quiz["revealed"] = False
                st.rerun()


def render_quiz_results(quiz):
    total = len(quiz["questions"])
    correct = sum(1 for q, a in zip(quiz["questions"], quiz["answers"]) if a == q["answer_index"])
    percent = round(correct / total * 100)

    if not quiz["recorded"]:
        st.session_state.scores.append({
            "Topic": quiz["topic"],
            "Difficulty": quiz["difficulty"],
            "Score": f"{correct}/{total}",
            "When": now_pkt(),
        })
        quiz["recorded"] = True
        st.toast("Quiz score saved", icon="💾")

    if percent >= 80:
        message = "Excellent work!"
    elif percent >= 50:
        message = "Good effort. Review the mistakes below."
    else:
        message = "Keep practising. Review the explanations below."

    st.markdown(
        f'<div class="card" style="text-align:center">'
        f'<div class="score-value">{correct}/{total}</div>'
        f"<div>{percent}% | {message}</div></div>",
        unsafe_allow_html=True,
    )
    st.progress(correct / total)

    wrong = [
        (number, q, a)
        for number, (q, a) in enumerate(zip(quiz["questions"], quiz["answers"]), start=1)
        if a != q["answer_index"]
    ]
    if wrong:
        with st.expander("Review wrong answers", expanded=True):
            for number, q, a in wrong:
                st.markdown(f"**Q{number}. {q['question']}**")
                st.markdown(f"- Your answer: {q['options'][a]}")
                st.markdown(f"- Correct answer: {q['options'][q['answer_index']]}")
                st.caption(q["explanation"])
                st.divider()
    else:
        st.success("Perfect score. Nothing to review!")

    if st.button("Start a new quiz", type="primary"):
        st.session_state.quiz = None
        st.rerun()


def render_quiz():
    render_header("Quiz mode", "Test yourself with multiple-choice questions and instant feedback.")

    with st.form("quiz_setup"):
        topic = st.text_input(
            "Quiz topic",
            value=st.session_state.active_topic,
            placeholder="e.g. Photosynthesis",
            max_chars=100,
        )
        col_diff, col_count = st.columns(2)
        difficulty = col_diff.selectbox("Difficulty", DIFFICULTIES, index=1)
        count = col_count.slider("Number of questions", min_value=5, max_value=10, value=5)
        start = st.form_submit_button("Generate quiz", type="primary")

    if start:
        if not topic.strip():
            st.warning("Please enter a topic for the quiz.")
        else:
            with st.spinner("Writing questions..."):
                try:
                    questions = generate_quiz(topic.strip(), difficulty, count)
                except RuntimeError as exc:
                    st.error(str(exc))
                else:
                    st.session_state.quiz = {
                        "topic": topic.strip(),
                        "difficulty": difficulty,
                        "questions": questions,
                        "index": 0,
                        "answers": [],
                        "revealed": False,
                        "recorded": False,
                        "deep": {},
                    }
                    st.toast(f"Quiz ready: {len(questions)} questions", icon="📝")

    quiz = st.session_state.quiz
    if not quiz:
        render_empty("Enter a topic and generate a quiz to begin.")
        return
    if quiz["index"] >= len(quiz["questions"]):
        render_quiz_results(quiz)
    else:
        render_question(quiz)


# ----------------------------------------------------------------------------
# Page: History
# ----------------------------------------------------------------------------
def render_history():
    render_header("History", "Your recent topics and quiz scores in this session.")

    if not st.session_state.history and not st.session_state.scores:
        render_empty("Nothing yet. Explore a topic or finish a quiz and it will appear here.")
        return

    st.subheader("Recent topics")
    if st.session_state.history:
        st.dataframe(list(reversed(st.session_state.history)), hide_index=True)
    else:
        st.caption("No topics explored yet.")

    st.subheader("Quiz scores")
    if st.session_state.scores:
        st.dataframe(list(reversed(st.session_state.scores)), hide_index=True)
    else:
        st.caption("No quizzes completed yet.")

    if st.button("Clear history"):
        st.session_state.history = []
        st.session_state.scores = []
        st.toast("History cleared", icon="🧹")
        st.rerun()


# ----------------------------------------------------------------------------
# App shell
# ----------------------------------------------------------------------------
def main():
    init_state()

    with st.sidebar:
        st.markdown("## 🎓 EdTech")
        page = st.radio(
            "Navigation",
            ["Learn", "Summarize", "Quiz", "History"],
            label_visibility="collapsed",
        )
        dark = st.toggle("🌙 Dark mode", value=False)
        if not get_secret("GROQ_API_KEY"):
            st.warning("GROQ_API_KEY is not set. Add it in your app secrets.")
        st.markdown(
            '<div class="stat-grid">'
            f'<div class="stat"><b>{len(st.session_state.history)}</b><span>Topics</span></div>'
            f'<div class="stat"><b>{len(st.session_state.understood)}</b><span>Understood</span></div>'
            f'<div class="stat"><b>{len(st.session_state.scores)}</b><span>Quizzes</span></div>'
            "</div>",
            unsafe_allow_html=True,
        )
        st.caption("Powered by Groq and OpenAI open-weight models.")

    inject_css(dark)

    if page == "Learn":
        render_learn()
    elif page == "Summarize":
        render_summarize()
    elif page == "Quiz":
        render_quiz()
    else:
        render_history()


main()


# ----------------------------------------------------------------------------
# Mobile sidebar auto-close (added)
# On phones, tapping Learn / Summarize / Quiz / History now closes the sidebar
# automatically, so the new page is visible straight away.
# ----------------------------------------------------------------------------
_SIDEBAR_AUTOCLOSE_JS = """
(function () {
  var win = window.parent || window;       // works inside an iframe or directly in the page
  var doc = win.document;
  if (win.__edtechSidebarAutoClose) { return; }   // install only once
  win.__edtechSidebarAutoClose = true;

  function sidebarIsOpen() {
    var sb = doc.querySelector('section[data-testid="stSidebar"]');
    return !!sb && sb.getAttribute('aria-expanded') !== 'false';
  }

  function closeSidebar() {
    if (!sidebarIsOpen()) { return; }
    var holder = doc.querySelector('[data-testid="stSidebarCollapseButton"]');
    if (!holder) { return; }
    var btn = holder.tagName === 'BUTTON' ? holder : holder.querySelector('button');
    if (btn) { btn.click(); }
  }

  // One listener on the whole page, so it keeps working after every Streamlit rerun.
  doc.addEventListener('click', function (event) {
    var option = event.target.closest(
      'section[data-testid="stSidebar"] [data-testid="stRadio"] label'
    );
    if (!option || win.innerWidth > 768) { return; }   // phones / small screens only
    setTimeout(closeSidebar, 250);
    setTimeout(closeSidebar, 900);                       // retry once if the page was still reloading
  }, true);
})();
"""


def _install_sidebar_autoclose():
    """Run the script with whichever Streamlit API this version supports (newest first)."""
    try:  # newest Streamlit: run JavaScript directly in the page
        st.html(f"<script>{_SIDEBAR_AUTOCLOSE_JS}</script>", unsafe_allow_javascript=True)
        return
    except Exception:
        pass
    page = f"<script>{_SIDEBAR_AUTOCLOSE_JS}</script>"
    try:  # newer Streamlit: iframe element
        st.iframe(page, height=1)
        return
    except Exception:
        pass
    try:  # older Streamlit: components iframe
        import streamlit.components.v1 as _components
        _components.html(page, height=0)
    except Exception:
        pass  # auto-close is a nicety; never break the app because of it


_install_sidebar_autoclose()


# ----------------------------------------------------------------------------
# Keep scroll position after asking a question (added)
# Asking a follow-up (or answering the Tutor Quiz) reruns the page, which made
# it jump back to the top. This remembers where you were and puts you back there.
# ----------------------------------------------------------------------------
_KEEP_SCROLL_JS = """
(function () {
  var win = window.parent || window;
  var doc = win.document;
  if (win.__edtechKeepScroll) { return; }          // install only once
  win.__edtechKeepScroll = true;

  var WATCH = '[class*="st-key-quick_"], [class*="st-key-sugg_"], [class*="st-key-followup_form"], ' +
              '[class*="st-key-clear_chat"], [class*="st-key-check_"]';
  var token = 0, userMoved = false;

  function scroller(from) {            // the element that actually scrolls (not always the window)
    for (var el = from; el && el !== doc.body; el = el.parentElement) {
      var cs = win.getComputedStyle(el);
      if ((cs.overflowY === 'auto' || cs.overflowY === 'scroll') && el.scrollHeight > el.clientHeight) { return el; }
    }
    return doc.scrollingElement || doc.documentElement;
  }

  function appRunning() {
    var app = doc.querySelector('[data-testid="stApp"]');
    return (app && app.getAttribute('data-test-script-state') === 'running') ||
           !!doc.querySelector('[data-testid="stStatusWidget"]') ||
           !!doc.querySelector('[data-testid="stSpinner"]');
  }

  function keepPosition(target) {
    var el = scroller(target), top = el.scrollTop, start = Date.now(), calmSince = null;
    var mine = ++token;
    userMoved = false;
    var timer = setInterval(function () {
      if (mine !== token || userMoved || Date.now() - start > 120000) { clearInterval(timer); return; }
      if (Math.abs(el.scrollTop - top) > 30) { el.scrollTop = top; }     // jumped away: go back
      if (!appRunning() && Date.now() - start > 1500) {
        calmSince = calmSince || Date.now();
        if (Date.now() - calmSince > 1000) { clearInterval(timer); }     // finished and stable
      } else { calmSince = null; }
    }, 80);
  }

  function onAction(event) {
    var hit = event.target.closest && event.target.closest(WATCH);
    if (!hit) { return; }
    if (event.type === 'keydown' && !(event.key === 'Enter' && event.target.tagName === 'INPUT')) { return; }
    if (event.type === 'click' && !event.target.closest('button')) { return; }
    keepPosition(event.target);
  }

  doc.addEventListener('click', onAction, true);
  doc.addEventListener('keydown', onAction, true);
  // If the reader scrolls on purpose, stop interfering.
  ['wheel', 'touchmove'].forEach(function (name) {
    doc.addEventListener(name, function () { userMoved = true; }, { passive: true, capture: true });
  });
})();
"""


def _install_keep_scroll():
    """Run the script with whichever Streamlit API this version supports (newest first)."""
    page = f"<script>{_KEEP_SCROLL_JS}</script>"
    try:  # newest Streamlit: run JavaScript directly in the page
        st.html(page, unsafe_allow_javascript=True)
        return
    except Exception:
        pass
    try:  # newer Streamlit: iframe element
        st.iframe(page, height=1)
        return
    except Exception:
        pass
    try:  # older Streamlit: components iframe
        import streamlit.components.v1 as _components
        _components.html(page, height=0)
    except Exception:
        pass  # scroll keeping is a nicety; never break the app because of it


_install_keep_scroll()


# ----------------------------------------------------------------------------
# Keep scroll position (added)
# When you ask a question (Ask, quick buttons, suggested questions, Tutor Quiz
# answers ...) the page reloads and could jump back to the top. This watches for
# a sudden jump to the top that YOU did not cause by scrolling, and puts the
# page back exactly where you were. Scrolling by hand always works normally.
# ----------------------------------------------------------------------------
_KEEP_SCROLL_JS = """
(function () {
  var win = window.parent || window;
  var doc = win.document;
  if (win.__edtechKeepScroll2) { return; }            // install only once
  win.__edtechKeepScroll2 = true;

  var lastTop = 0;      // last scroll position we trust
  var lastAction = 0;   // when you last clicked a button / submitted a question
  var lastHand = 0;     // when you last scrolled by hand
  var target = null, timer = null, calmSince = 0;

  function scroller() {
    var list = [
      doc.querySelector('[data-testid="stMain"]'),
      doc.querySelector('section.main'),
      doc.querySelector('[data-testid="stAppViewContainer"]'),
      doc.scrollingElement
    ];
    for (var i = 0; i < list.length; i++) {
      if (list[i] && list[i].scrollHeight > list[i].clientHeight + 5) { return list[i]; }
    }
    return list[0] || doc.scrollingElement;
  }

  function busy() {   // true while Streamlit is running the script
    return !!doc.querySelector('[data-testid="stStatusWidget"], [data-stale="true"]');
  }

  function stopRestore() {
    clearInterval(timer); timer = null; target = null;
    var el = scroller(); if (el) { lastTop = el.scrollTop; }
  }

  // Keep trying to go back while the page is reloading (it may be too short for a moment).
  function startRestore(pos) {
    target = pos; calmSince = 0;
    if (timer) { return; }
    timer = setInterval(function () {
      var el = scroller();
      if (target === null || !el || Date.now() - lastHand < 700) { stopRestore(); return; }
      var maxScroll = el.scrollHeight - el.clientHeight;
      if (el.scrollTop < target - 40 && maxScroll >= target) { el.scrollTop = target; }
      if (busy()) { calmSince = 0; }
      else {
        if (!calmSince) { calmSince = Date.now(); }
        if (Date.now() - calmSince > 1500) { stopRestore(); }   // reload finished
      }
    }, 100);
  }

  // A scroll event we did not cause by hand, jumping far up soon after a click = the page jumped.
  doc.addEventListener('scroll', function (e) {
    var el = scroller();
    if (!el || (e.target !== el && e.target !== doc && e.target !== doc.scrollingElement)) { return; }
    var top = el.scrollTop;
    var byHand = Date.now() - lastHand < 700;
    var afterAction = Date.now() - lastAction < 90000;
    if (!byHand && afterAction && lastTop > 300 && top < lastTop - 300 && (top < 60 || busy())) {
      startRestore(lastTop);
      return;                                   // keep the good position
    }
    lastTop = top;
  }, true);

  function noteAction() {
    var el = scroller();
    if (el) { lastTop = el.scrollTop; lastAction = Date.now(); }
  }

  doc.addEventListener('click', function (e) {
    var t = e.target;
    if (!t.closest) { return; }
    if (t.closest('section[data-testid="stSidebar"]')) { lastAction = 0; stopRestore(); return; }   // changing page: top is right
    if (t.closest('[role="tab"]')) { return; }
    if (t.closest('[class*="st-key-related_"], [class*="st-key-landing_"], [class*="st-key-FormSubmitter-learn_form"]')) {
      lastAction = 0; stopRestore(); return;                                                        // new topic: top is right
    }
    if (t.closest('button')) { noteAction(); }
  }, true);

  doc.addEventListener('keydown', function (e) {
    var t = e.target;
    if (e.key === 'Enter' && t.closest && (e.ctrlKey || e.metaKey || t.closest('form'))) {
      if (!t.closest('[class*="st-key-learn_form"]')) { noteAction(); }
    }
    if (['PageUp', 'PageDown', 'Home', 'End', 'ArrowUp', 'ArrowDown', ' '].indexOf(e.key) > -1 &&
        !/INPUT|TEXTAREA|SELECT/.test((t && t.tagName) || '')) { lastHand = Date.now(); }
  }, true);

  // Anything the user does to scroll by hand is never fought.
  function byHand() { lastHand = Date.now(); }
  doc.addEventListener('wheel', byHand, { passive: true, capture: true });
  doc.addEventListener('touchmove', byHand, { passive: true, capture: true });
  doc.addEventListener('mousedown', function (e) {
    var el = scroller();
    if (e.target === el || e.target === doc.documentElement) { byHand(); }   // dragging the scrollbar
  }, true);
})();
"""


def _install_keep_scroll():
    """Run the script with whichever Streamlit API this version supports (newest first)."""
    page = f"<script>{_KEEP_SCROLL_JS}</script>"
    try:  # newest Streamlit: run JavaScript directly in the page
        st.html(page, unsafe_allow_javascript=True)
        return
    except Exception:
        pass
    try:  # newer Streamlit: iframe element
        st.iframe(page, height=1)
        return
    except Exception:
        pass
    try:  # older Streamlit: components iframe
        import streamlit.components.v1 as _components
        _components.html(page, height=0)
    except Exception:
        pass  # a nicety only; never break the app because of it


_install_keep_scroll()
