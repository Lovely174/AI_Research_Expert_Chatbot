import os
import pickle
from typing import List, Dict, Any, Tuple
import numpy as np
import faiss
from config import FAISS_INDEX_PATH, EMBEDDING_DIMENSION

class VectorStore:
    def __init__(self, index_dir: str = str(FAISS_INDEX_PATH)):
        self.index_dir = index_dir
        self.index_path = os.path.join(index_dir, "index.faiss")
        self.metadata_path = os.path.join(index_dir, "metadata.pkl")
        
        self.index = None
        self.metadata: List[Dict[str, Any]] = []
        
        os.makedirs(self.index_dir, exist_ok=True)
        self.load()

    def load(self) -> bool:
        """
        Loads the FAISS index and metadata from disk if they exist.
        """
        if os.path.exists(self.index_path) and os.path.exists(self.metadata_path):
            try:
                self.index = faiss.read_index(self.index_path)
                with open(self.metadata_path, "rb") as f:
                    self.metadata = pickle.load(f)
                print(f"Loaded FAISS index with {self.index.ntotal} items from {self.index_dir}")
                return True
            except Exception as e:
                print(f"Error loading FAISS index: {e}. Reinitializing.")
        
        # Initialize empty index if loading fails or files don't exist
        # IndexFlatIP (Inner Product) is equivalent to Cosine Similarity when vectors are L2-normalized
        self.index = faiss.IndexFlatIP(EMBEDDING_DIMENSION)
        self.metadata = []
        return False

    def save(self) -> None:
        """
        Saves the FAISS index and metadata to disk.
        """
        if self.index is None:
            return
        
        try:
            faiss.write_index(self.index, self.index_path)
            with open(self.metadata_path, "wb") as f:
                pickle.dump(self.metadata, f)
            print(f"Saved FAISS index with {self.index.ntotal} items to {self.index_dir}")
        except Exception as e:
            print(f"Failed to save FAISS store: {e}")

    def add_documents(self, documents: List[Dict[str, Any]], embeddings: np.ndarray) -> None:
        """
        Adds documents and their pre-computed embeddings to the FAISS store.
        """
        if len(documents) != len(embeddings):
            raise ValueError(f"Mismatch: got {len(documents)} documents but {len(embeddings)} embeddings.")
        
        if len(embeddings) == 0:
            return

        # Ensure embeddings are float32 (required by FAISS)
        embeddings = embeddings.astype('float32')
        
        # L2-normalize embeddings for cosine similarity
        faiss.normalize_L2(embeddings)
        
        # Add to index
        self.index.add(embeddings)
        
        # Add metadata
        self.metadata.extend(documents)
        
        # Save updates to disk
        self.save()

    def similarity_search(self, query_vector: np.ndarray, k: int = 5) -> List[Tuple[Dict[str, Any], float]]:
        """
        Searches the FAISS index for the k most similar documents.
        Returns a list of tuples: (document_metadata, cosine_similarity_score)
        """
        if self.index is None or self.index.ntotal == 0:
            return []

        # Format query vector
        query_vector = np.array([query_vector], dtype='float32')
        faiss.normalize_L2(query_vector)
        
        # Limit k to total items
        k = min(k, self.index.ntotal)
        if k == 0:
            return []
            
        # Search index
        scores, indices = self.index.search(query_vector, k)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx != -1 and idx < len(self.metadata):
                results.append((self.metadata[idx], float(score)))
                
        return results

    def clear(self) -> None:
        """
        Clears the store.
        """
        self.index = faiss.IndexFlatIP(EMBEDDING_DIMENSION)
        self.metadata = []
        self.save()
        
    def get_all_documents(self) -> List[Dict[str, Any]]:
        """
        Returns all stored document metadata.
        """
        return self.metadata
