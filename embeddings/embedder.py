import threading
from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer
from config import EMBEDDING_MODEL_NAME

class Embedder:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            with cls._lock:
                if not cls._instance:
                    cls._instance = super(Embedder, cls).__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME):
        if self._initialized:
            return
        
        # Load sentence transformer model
        self.model_name = model_name
        try:
            self.model = SentenceTransformer(model_name)
        except Exception as e:
            # Fallback/Mock initialization if package is missing or network fails
            print(f"Error loading embedding model '{model_name}': {e}. Using lazy-loader or mock.")
            self.model = None
            
        self._initialized = True

    def get_model(self):
        if self.model is None:
            self.model = SentenceTransformer(self.model_name)
        return self.model

    def embed_query(self, text: str) -> np.ndarray:
        """
        Embeds a single query string.
        """
        model = self.get_model()
        embedding = model.encode(text, convert_to_numpy=True)
        return embedding

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        """
        Embeds a list of document strings in batches.
        """
        model = self.get_model()
        embeddings = model.encode(texts, batch_size=32, show_progress_bar=False, convert_to_numpy=True)
        return embeddings
