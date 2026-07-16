import os
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
VECTORSTORE_DIR = BASE_DIR / "vectorstore"
ASSETS_DIR = BASE_DIR / "assets"
LOGS_DIR = BASE_DIR / "logs"

# Ensure directories exist
for directory in [DATA_DIR, PROCESSED_DIR, VECTORSTORE_DIR, ASSETS_DIR, LOGS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# File Paths
SAMPLE_DATA_PATH = DATA_DIR / "sample_arxiv.json"
PROCESSED_DATA_PATH = PROCESSED_DIR / "processed_arxiv.parquet"
FAISS_INDEX_PATH = VECTORSTORE_DIR / "faiss_index"

# Embedding Configurations
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384

# LLM Configurations
# local Ollama parameters
OLLAMA_API_URL = os.getenv("OLLAMA_API_URL", "http://localhost:11434/api/generate")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")  # Primary choice

# Local Hugging Face pipeline fallback (small, fast, and offline)
HF_FALLBACK_MODEL = os.getenv("HF_FALLBACK_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
USE_HF_FALLBACK = False  # Set to True to allow Hugging Face offline fallback if Ollama is not active

# Search Configurations
TOP_K_SEARCH_RESULTS = 5
SIMILARITY_THRESHOLD = 0.35  # Minimum score for similarity-based recommendations

# Categories (Computer Science mapping)
CS_CATEGORIES = {
    "cs.AI": "Artificial Intelligence",
    "cs.CL": "Computation and Language (NLP)",
    "cs.CV": "Computer Vision and Pattern Recognition",
    "cs.LG": "Machine Learning",
    "cs.NE": "Neural and Evolutionary Computing",
    "cs.IR": "Information Retrieval",
    "cs.RO": "Robotics",
    "cs.HC": "Human-Computer Interaction",
    "cs.DC": "Distributed, Parallel, and Cluster Computing",
    "cs.DB": "Databases",
    "cs.CY": "Computers and Society",
    "cs.CR": "Cryptography and Security",
    "cs.SE": "Software Engineering",
    "cs.SY": "Systems and Control"
}

# General App Config
APP_TITLE = "ArXiv Research Assistant"
APP_ICON = "🔬"
DEBUG_MODE = True
