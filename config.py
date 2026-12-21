from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MEMORY_FILE = BASE_DIR / "diya_memory.json"

ASSISTANT_NAME = "Diya"
ASSISTANT_ICON = "🪔"
LLM_MODEL = "qwen/qwen3.8-27b"
WHISPER_MODEL = "whisper-large-v3-turbo"
TTS_VOICE = "en-IN-NeerjaNeural"
INACTIVITY_TIMEOUT = 180
TIMEZONE_OFFSET_HOURS = 5.5
ROLLING_WINDOW_SIZE = 6

NO_SPEECH_PROB_THRESHOLD = 0.45
AVG_LOGPROB_THRESHOLD = -1.0

WHISPER_HALLUCINATIONS = frozenset({
    "you", "uh", "um", "hmm", "hm", "ah", "oh", "i", "so", "well",
    "and", "the", "a", "an", "okay", "ok", "yes", "no", "right", "sure",
    "alright", ".", "..", "...", "hmm.", "uh.", "um.", "thank you", "thanks",
    "thanks for watching", "thank you for watching", "thank you.", "thanks.",
    "thank you so much", "thanks so much", "please subscribe", "like and subscribe",
    "see you next time", "subscribe to the channel", "don't forget to subscribe",
    "hit the like button", "click the bell", "see you in the next video", "bye",
    "bye.", "goodbye", "goodbye.", "see you", "see ya", "order of p1",
    "order of pi", "cheers", "cheers.", "welcome", "welcome.", "hello", "hi",
    "hey", "oh.", "ah.", "right.", "ok.", "okay.", "yes.", "no.", "mm",
    "mm.", "mm-hmm", "mm-hmm.", "mhm", "yep", "yep.", "nope", "nah", "yeah",
    "yeah.",
})

SEARCH_KEYWORDS = (
    "latest", "recent", "today", "news", "current", "now", "trending",
    "update", "released", "live", "price", "weather", "score", "who is",
    "when did", "how much", "where is", "located", "place", "area", "city",
    "address", "near", "directions", "location", "neighbourhood", "street",
    "road", "locality", "pincode", "election", "elections", "when are", "poll",
    "polls", "vote", "voting", "government", "minister", "chief minister", "cm ",
    "pm ", "mla", "mp ", "policy", "budget", "scheme", "yojana", "act ", "bill ",
    "law ", "party", "bjp", "congress", "aap", "dmk", "tmc", "shiv sena",
    "assembly", "parliament", "lok sabha", "rajya sabha", "vidhan sabha", "ipl",
    "cricket", "match", "tournament", "world cup", "league", "stock", "market",
    "sensex", "nifty", "rupee", "inflation", "gdp", "interest rate", "rbi", "sebi",
    " rag", "rag ", "rag,", "rag.", "r.a.g", " llm", "llm ", "llm,", "llm.",
    "large language model", "retrieval", "augmented generation", "vector database",
    "vectorless", "embedding", "fine-tuning", "transformer", "generative ai",
    "langchain", "llamaindex", "openai", "anthropic", "hugging face", "gemini", "gpt",
    "claude", "llama", "mistral",
)

SUMMARIZE_TRIGGERS = (
    "summarize", "summary", "what have we discussed", "what did we talk", "recap",
    "give me a recap", "what was said", "summarise",
)