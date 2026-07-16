from typing import List, Dict, Any, Tuple, Optional
from models.llm import LLMEngine
from embeddings.embedder import Embedder
from vectorstore.store import VectorStore

class ChatbotEngine:
    def __init__(self):
        self.llm = LLMEngine()
        
    def format_history(self, history: List[Dict[str, str]], limit: int = 6) -> str:
        """
        Formats conversation history for LLM context window (sliding window of last N exchanges).
        """
        # Keep only last N exchanges
        recent_history = history[-limit:] if len(history) > limit else history
        
        formatted = []
        for msg in recent_history:
            role = "User" if msg["role"] == "user" else "Assistant"
            formatted.append(f"{role}: {msg['content']}")
            
        return "\n".join(formatted)

    def generate_context_from_results(self, search_results: List[Tuple[Dict[str, Any], float]]) -> str:
        """
        Formats search results into a clean text block for context injection.
        """
        context_blocks = []
        for idx, (paper, score) in enumerate(search_results):
            categories = paper.get("categories", "")
            context_blocks.append(
                f"Paper [{idx+1}] (Similarity Score: {score:.3f}):\n"
                f"ID: {paper.get('id', 'N/A')}\n"
                f"Title: {paper.get('title', 'N/A')}\n"
                f"Authors: {paper.get('authors', 'N/A')}\n"
                f"Categories: {categories}\n"
                f"Abstract: {paper.get('abstract', 'N/A')}\n"
            )
        return "\n---\n".join(context_blocks)

    def get_citations(self, search_results: List[Tuple[Dict[str, Any], float]]) -> List[Dict[str, Any]]:
        """
        Extracts citations from search results.
        """
        citations = []
        for paper, _ in search_results:
            citations.append({
                "id": paper.get("id", ""),
                "title": paper.get("title", ""),
                "authors": paper.get("authors", ""),
                "abstract": paper.get("abstract", ""),
                "categories": paper.get("categories", ""),
                "update_date": paper.get("update_date", "")
            })
        return citations

    def query_dataset(
        self,
        query: str,
        history: List[Dict[str, str]],
        vector_store: VectorStore,
        embedder: Embedder,
        k: int = 3
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """
        Queries the arXiv dataset vector store, generates a RAG response, and returns citations.
        """
        # 1. Embed query
        query_vector = embedder.embed_query(query)
        
        # 2. Retrieve top-k documents
        search_results = vector_store.similarity_search(query_vector, k=k)
        
        # 3. Create context string
        context = self.generate_context_from_results(search_results)
        
        # 4. Format history
        formatted_history = self.format_history(history)
        
        # 5. Build prompts
        system_prompt = (
            "You are an expert AI Research Assistant specialized in Computer Science.\n"
            "Your goal is to answer the user's scientific query accurately using the provided paper context.\n"
            "Strictly cite facts, authors, dates, and paper IDs when referencing retrieved studies (e.g. 'He et al., 2015 [1512.03385]').\n"
            "If the provided context does not contain information to answer the query, provide a detailed, "
            "scientifically sound answer from your general knowledge, but clearly state that the dataset context did not cover this question."
        )
        
        user_prompt = (
            f"Paper Context:\n{context}\n\n"
            f"Conversation History:\n{formatted_history}\n\n"
            f"User Query: {query}\n"
        )
        
        # 6. Generate Response
        response = self.llm.generate(user_prompt, system_prompt=system_prompt)
        
        # 7. Collect citations
        citations = self.get_citations(search_results)
        
        return response, citations

    def query_pdf(
        self,
        query: str,
        history: List[Dict[str, str]],
        pdf_chunks: List[str],
        pdf_meta: Dict[str, Any]
    ) -> str:
        """
        Runs RAG query on an uploaded PDF file content.
        """
        # For small PDF contents, we compile all chunks or run a simple local lexical matching
        # If chunks is large, we filter chunks that match query words
        relevant_chunks = []
        words = set(query.lower().split())
        for chunk in pdf_chunks:
            chunk_lower = chunk.lower()
            # Simple scoring based on word matching
            score = sum(1 for w in words if w in chunk_lower)
            if score > 0:
                relevant_chunks.append((chunk, score))
                
        # Sort by score descending and take top 5
        relevant_chunks.sort(key=lambda x: x[1], reverse=True)
        selected_chunks = [c[0] for c in relevant_chunks[:5]]
        
        # If no matching chunks found, just take first 3 chunks as sample context
        if not selected_chunks and pdf_chunks:
            selected_chunks = pdf_chunks[:3]
            
        context = "\n---\nChunk:\n".join(selected_chunks)
        formatted_history = self.format_history(history)
        
        system_prompt = (
            f"You are an expert AI Research Assistant. You are analyzing the uploaded PDF paper titled '{pdf_meta.get('title', 'Uploaded PDF')}' "
            f"by authors '{pdf_meta.get('authors', 'Unknown')}' (if available).\n"
            "Answer the user's questions strictly using context from the document chunks provided. "
            "If the document chunks do not contain enough info, give your best technical estimate but make it clear that it's based on general knowledge."
        )
        
        user_prompt = (
            f"Uploaded PDF Context:\n{context}\n\n"
            f"Conversation History:\n{formatted_history}\n\n"
            f"User Query: {query}\n"
        )
        
        return self.llm.generate(user_prompt, system_prompt=system_prompt)
