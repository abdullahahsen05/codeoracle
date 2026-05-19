from pathlib import Path
from dotenv import load_dotenv
import os

load_dotenv()

BASE_DIR = Path(__file__).parent.parent.parent
DATA_DIR = BASE_DIR / "data"
SNAPSHOTS_DIR = BASE_DIR / "snapshots"
BENCHMARKS_DIR = BASE_DIR / "benchmarks"

DATA_DIR.mkdir(exist_ok=True)
SNAPSHOTS_DIR.mkdir(exist_ok=True)
BENCHMARKS_DIR.mkdir(exist_ok=True)

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
CEREBRAS_API_KEY = os.environ.get("CEREBRAS_API_KEY", "")
LANGFUSE_PUBLIC_KEY = os.environ.get("LANGFUSE_PUBLIC_KEY", "")
LANGFUSE_SECRET_KEY = os.environ.get("LANGFUSE_SECRET_KEY", "")
LANGFUSE_HOST = os.environ.get("LANGFUSE_HOST", "https://cloud.langfuse.com")

QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

OLLAMA_BASE_URL = "http://localhost:11434/v1"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
CEREBRAS_BASE_URL = "https://api.cerebras.ai/v1"

# Provider priority: Ollama > Cerebras > Gemini > Groq
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "")
if OLLAMA_MODEL:
    LLM_PROVIDER = "ollama"
elif CEREBRAS_API_KEY:
    LLM_PROVIDER = "cerebras"
elif GEMINI_API_KEY:
    LLM_PROVIDER = "gemini"
else:
    LLM_PROVIDER = "groq"

LLM_MODEL = (
    OLLAMA_MODEL if LLM_PROVIDER == "ollama" else
    "llama3.1-8b" if LLM_PROVIDER == "cerebras" else
    "gemini-2.0-flash" if LLM_PROVIDER == "gemini" else
    "llama-3.3-70b-versatile"
)
LLM_MODEL_SMALL = LLM_MODEL if LLM_PROVIDER == "ollama" else (
    "llama3.1-8b" if LLM_PROVIDER == "cerebras" else
    "gemini-2.0-flash-lite" if LLM_PROVIDER == "gemini" else
    "llama-3.1-8b-instant"
)
