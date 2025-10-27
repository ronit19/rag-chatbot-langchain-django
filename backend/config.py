import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Get project base directory dynamically
BASE_DIR = Path(__file__).resolve().parent.parent

# Auto-correct FAISS index path if not absolute
raw_path = os.getenv("FAISS_INDEX_PATH", str(BASE_DIR / "faiss_index"))
FAISS_INDEX_PATH = str(Path(raw_path))
if not Path(FAISS_INDEX_PATH).is_absolute():
    FAISS_INDEX_PATH = str((BASE_DIR / raw_path).resolve())

# Default model and embedding configuration
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "distilgpt2")  # faster model for local CPU testing
DEVICE = os.getenv("DEVICE", "cpu")
TOP_K_DEFAULT = int(os.getenv("TOP_K_DEFAULT", "4"))
MAX_CONTEXT_TOKENS = int(os.getenv("MAX_CONTEXT_TOKENS", "1500"))

# Debug print
print(f"[CONFIG] FAISS_INDEX_PATH: {FAISS_INDEX_PATH}")
