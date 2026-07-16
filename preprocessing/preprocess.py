import json
import os
import sys
import pandas as pd
import numpy as np
from typing import List, Dict, Any

# Add project path to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    SAMPLE_DATA_PATH,
    PROCESSED_DATA_PATH,
    FAISS_INDEX_PATH,
    CS_CATEGORIES
)
from embeddings.embedder import Embedder
from vectorstore.store import VectorStore
from preprocessing.sample_generator import generate_sample_data

def clean_text(text: str) -> str:
    """
    Cleans whitespaces and general formatting artifacts from abstracts and titles.
    """
    if not text:
        return ""
    # Standard clean
    cleaned = text.replace("\n", " ").strip()
    return " ".join(cleaned.split())

def is_cs_paper(categories_str: str) -> bool:
    """
    Checks if any of the paper's categories belong to Computer Science.
    """
    if not categories_str:
        return False
    categories = categories_str.split()
    return any(cat in CS_CATEGORIES for cat in categories)

def load_arxiv_data(file_path: str, limit: int = None) -> List[Dict[str, Any]]:
    """
    Loads JSON Lines arXiv data and filters for CS categories.
    """
    papers = []
    if not os.path.exists(file_path):
        print(f"Data file not found at {file_path}. Generating sample database...")
        generate_sample_data()
        file_path = str(SAMPLE_DATA_PATH)
        
    print(f"Loading and filtering papers from {file_path}...")
    
    count = 0
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                paper = json.loads(line)
                categories = paper.get("categories", "")
                
                if is_cs_paper(categories):
                    # Clean and parse metadata
                    cleaned_paper = {
                        "id": paper.get("id", ""),
                        "title": clean_text(paper.get("title", "")),
                        "authors": clean_text(paper.get("authors", "")),
                        "categories": categories,
                        "abstract": clean_text(paper.get("abstract", "")),
                        "update_date": paper.get("update_date", ""),
                        "citations": paper.get("citations", []),
                        "journal-ref": paper.get("journal-ref", "")
                    }
                    papers.append(cleaned_paper)
                    count += 1
                    
                    if limit and count >= limit:
                        break
            except Exception as e:
                print(f"Error parsing line: {e}")
                continue
                
    print(f"Loaded {len(papers)} Computer Science papers.")
    return papers

def run_preprocessing_pipeline(raw_file_path: str = None, limit: int = None):
    """
    Main preprocessing pipeline that:
    1. Loads and filters CS papers.
    2. Removes duplicates.
    3. Generates combined Title + Abstract texts.
    4. Computes embeddings.
    5. Saves FAISS index and metadata vector store.
    6. Saves a processed parquet data file for the research dashboard.
    """
    if raw_file_path is None:
        raw_file_path = str(SAMPLE_DATA_PATH)
        if not os.path.exists(raw_file_path):
            generate_sample_data()

    # 1. Load data
    papers = load_arxiv_data(raw_file_path, limit)
    if not papers:
        print("No papers loaded. Aborting preprocessing.")
        return

    # Convert to DataFrame for easier duplication handling & dashboards
    df = pd.DataFrame(papers)
    
    # 2. De-duplicate based on Title and ID
    df = df.drop_duplicates(subset=["id"])
    df = df.drop_duplicates(subset=["title"])
    df = df.dropna(subset=["title", "abstract"])
    
    print(f"After de-duplication: {len(df)} papers.")
    
    # 3. Create context search text
    df["search_text"] = "Title: " + df["title"] + " | Abstract: " + df["abstract"]
    
    # 4. Generate Embeddings
    print("Initializing embedding generator...")
    embedder = Embedder()
    
    print("Computing embeddings in batches (this may take a minute)...")
    search_texts = df["search_text"].tolist()
    embeddings = embedder.embed_documents(search_texts)
    
    # 5. Build FAISS index and save vector store
    print("Building FAISS index...")
    vector_store = VectorStore(str(FAISS_INDEX_PATH))
    vector_store.clear()  # Start fresh
    
    # Re-structure dataframe into list of metadata dictionaries
    clean_metadata = df.drop(columns=["search_text"]).to_dict(orient="records")
    vector_store.add_documents(clean_metadata, embeddings)
    
    # 6. Save data frame for dashboard trends
    os.makedirs(os.path.dirname(PROCESSED_DATA_PATH), exist_ok=True)
    df.to_parquet(PROCESSED_DATA_PATH, index=False)
    print(f"Preprocessed DataFrame saved to {PROCESSED_DATA_PATH}")
    print("Preprocessing pipeline completed successfully!")

if __name__ == "__main__":
    import sys
    raw_path = sys.argv[1] if len(sys.argv) > 1 else None
    run_preprocessing_pipeline(raw_path)
