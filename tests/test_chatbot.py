import unittest
import numpy as np
import os
import sys

# Add project path to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import EMBEDDING_DIMENSION
from embeddings.embedder import Embedder
from vectorstore.store import VectorStore
from utils.helpers import clean_authors
from utils.pdf_processor import PDFProcessor
from visualization.visualizer import ResearchVisualizer
import pandas as pd

class TestArxivAssistant(unittest.TestCase):
    
    def setUp(self):
        # Initialize Embedder (uses cache/singleton)
        self.embedder = Embedder()
        # Initialize an empty vector store in memory or a temp directory
        self.temp_dir = "./tests/temp_test_vectorstore"
        self.vector_store = VectorStore(self.temp_dir)
        self.vector_store.clear()

    def tearDown(self):
        # Cleanup temporary files
        self.vector_store.clear()
        if os.path.exists(os.path.join(self.temp_dir, "index.faiss")):
            os.remove(os.path.join(self.temp_dir, "index.faiss"))
        if os.path.exists(os.path.join(self.temp_dir, "metadata.pkl")):
            os.remove(os.path.join(self.temp_dir, "metadata.pkl"))
        if os.path.exists(self.temp_dir):
            try:
                os.rmdir(self.temp_dir)
            except:
                pass

    def test_embedding_dimensions(self):
        """
        Verify the embedding model produces vectors of correct dimension size (384).
        """
        if self.embedder.model is not None:
            text = "Testing SentenceTransformer embedding outputs."
            embedding = self.embedder.embed_query(text)
            self.assertEqual(embedding.shape[0], EMBEDDING_DIMENSION)
            
    def test_vector_store_operations(self):
        """
        Tests adding documents and performing similarity search in FAISS store.
        """
        docs = [
            {"id": "test.001", "title": "Machine Learning for NLP", "abstract": "Large language models use self-attention mechanics.", "authors": "Author A", "categories": "cs.CL"},
            {"id": "test.002", "title": "Computer Vision Architectures", "abstract": "Residual networks are used for image classification.", "authors": "Author B", "categories": "cs.CV"}
        ]
        
        # Mock embeddings
        embeddings = np.random.rand(2, EMBEDDING_DIMENSION).astype('float32')
        
        # Add docs
        self.vector_store.add_documents(docs, embeddings)
        
        # Check database size
        self.assertEqual(len(self.vector_store.get_all_documents()), 2)
        
        # Query search (returns nearest neighbor)
        query_vector = embeddings[0]
        results = self.vector_store.similarity_search(query_vector, k=1)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0][0]["id"], "test.001")

    def test_vector_store_persistence(self):
        """
        Verify that we can save the vector store and load it back from disk.
        """
        docs = [
            {"id": "test.003", "title": "Model Persistence Test", "abstract": "Saving and loading metadata and embeddings.", "authors": "Author C", "categories": "cs.SE"}
        ]
        embeddings = np.random.rand(1, EMBEDDING_DIMENSION).astype('float32')
        
        # Save documents in vector store
        self.vector_store.add_documents(docs, embeddings)
        
        # Instantiate a new VectorStore instance pointing to the same temp directory and load
        reloaded_store = VectorStore(self.temp_dir)
        reloaded_docs = reloaded_store.get_all_documents()
        
        self.assertEqual(len(reloaded_docs), 1)
        self.assertEqual(reloaded_docs[0]["id"], "test.003")

    def test_text_clean_helpers(self):
        """
        Tests author clean helper utility.
        """
        authors_raw = "Ashish Vaswani[1] (Google), Noam Shazeer (Google)"
        cleaned = clean_authors(authors_raw)
        self.assertEqual(cleaned, "Ashish Vaswani , Noam Shazeer")

    def test_pdf_chunking(self):
        """
        Tests document paragraph chunking logic.
        """
        sample_text = "This is page content. " * 100 # ~ 2200 characters
        chunks = PDFProcessor.chunk_text(sample_text, chunk_size=1000, overlap=100)
        self.assertTrue(len(chunks) >= 2)
        for chunk in chunks:
            self.assertTrue(len(chunk) <= 1100)

    def test_visualizer_citation_network(self):
        """
        Verify that ResearchVisualizer.generate_citation_network handles string citations correctly.
        """
        df = pd.DataFrame([
            {
                "id": "1706.03762",
                "title": "Attention Is All You Need",
                "authors": "Ashish Vaswani",
                "categories": "cs.CL cs.LG",
                "citations": "['1810.04805']"
            },
            {
                "id": "1810.04805",
                "title": "BERT: Pre-training",
                "authors": "Jacob Devlin",
                "categories": "cs.CL cs.LG",
                "citations": "[]"
            }
        ])
        html_content = ResearchVisualizer.generate_citation_network(df)
        self.assertIn("1706.03762", html_content)
        self.assertIn("1810.04805", html_content)

if __name__ == "__main__":
    unittest.main()
