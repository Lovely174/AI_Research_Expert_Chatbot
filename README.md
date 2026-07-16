# AI Research Expert Chatbot

A production-grade, domain-expert AI research assistant built from scratch in Python. This chatbot is designed to assist researchers, NLP engineers, and computer scientists in exploring, summarizing, searching, and analyzing landmark Computer Science scientific papers from the arXiv dataset.

---

## 🏗️ System Architecture

The chatbot utilizes a modular, decoupled architecture consisting of a modern Streamlit frontend UI, advanced NLP extraction/summarization processors, a FAISS vector index, and a hybrid LLM engine with zero-config local pipeline fallbacks.

### Architectural Diagram
```mermaid
graph TD
    subgraph UI ["User Interface Layer"]
        App["app.py (Streamlit Dashboard)"]
        CSS["style.css (Dark Theme Layout)"]
    end

    subgraph NLP ["Advanced NLP Processing Layer"]
        ChatEngine["chatbot/engine.py (RAG & PDF QA)"]
        Summarizer["summarization/summarizer.py (Structure Summaries)"]
        Extractor["extraction/extractor.py (Metadata / NER Extractor)"]
        PDFProcessor["utils/pdf_processor.py (pypdf Equation/Table Parser)"]
    end

    subgraph Data ["Data & Embeddings Layer"]
        Embedder["embeddings/embedder.py (SentenceTransformers L6-v2)"]
        VectorStore["vectorstore/store.py (FAISS Cosine Similarity Index)"]
        Preprocess["preprocessing/preprocess.py (CS Category Filter Pipeline)"]
        SampleGen["preprocessing/sample_generator.py (Mock DB Generator)"]
    end

    subgraph LLM ["Local LLM Execution Layer"]
        LLMEngine["models/llm.py (Orchestrator)"]
        Ollama["Local Ollama Service (Primary: llama3)"]
        HF["HuggingFace causalLM (Offline Fallback: Qwen2.5)"]
    end

    App --> ChatEngine
    App --> Summarizer
    App --> Extractor
    App --> PDFProcessor
    
    ChatEngine --> Embedder
    ChatEngine --> VectorStore
    ChatEngine --> LLMEngine
    
    Summarizer --> LLMEngine
    Extractor --> LLMEngine
    
    Preprocess --> Embedder
    Preprocess --> VectorStore
    SampleGen --> Preprocess
    
    LLMEngine --> Ollama
    LLMEngine --> HF
```

---

## 🔄 Data Flow & Pipelines

### Data Preprocessing Pipeline
```mermaid
flowchart LR
    A["Raw Kaggle arXiv JSON"] --> B{"Has CS categories?"}
    B -- No --> C["Discard"]
    B -- Yes --> D["De-duplicate by ID & Title"]
    D --> E["Normalize Abstract & Title Text"]
    E --> F["Combine Title + Abstract text"]
    F --> G["SentenceTransformer Embedder"]
    G --> H["Build FAISS Index FlatIP"]
    H --> I["Serialize Vector Index & pkl Metadata"]
    E --> J["Export to parquet (Dashboard Statistics)"]
```

### RAG Dialogue Data Flow
```mermaid
flowchart TD
    User["User Question"] --> Embed["Embed Query (SentenceTransformer)"]
    Embed --> Search["FAISS Query Search (top-k matches)"]
    Search --> Context["Compile Match Abstracts Context"]
    Context --> History["Merge Dialogue Context (Sliding Window)"]
    History --> SystemPrompt["Inject System Instructions & Rules"]
    SystemPrompt --> Model{"Is Ollama Online?"}
    Model -- Yes --> OllamaCall["Ollama Inference (llama3)"]
    Model -- No --> HFCall["Local HF Pipeline (Qwen2.5)"]
    OllamaCall --> Output["Render Answer + Custom Collapsible Sources Drawer"]
    HFCall --> Output
```

---

## 🛠️ Installation Guide

### Prerequisites
1. **Python 3.9 - 3.11** installed.
2. (Recommended) **Ollama** installed on your system.
   - Download Ollama from: [ollama.com](https://ollama.com)
   - Pull the default model: `ollama pull llama3`

### Step-by-Step Setup
1. **Clone or navigate to the project directory:**
   ```bash
   cd C:\Users\QORAISHA LOVELY\.gemini\antigravity-ide\scratch\AI_Research_Expert_Chatbot
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # On Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   # On Windows (CMD):
   .venv\Scripts\activate.bat
   ```

3. **Install all dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the application:**
   ```bash
   streamlit run app.py
   ```
   > [!NOTE]
   > On the first startup, the app will detect that there is no vector index and automatically run the preprocessing pipeline to initialize the database with 25 landmark Computer Science papers.

---

## 🚀 Usage Instructions & Local Execution

1. **Start Ollama** in the background:
   ```bash
   ollama run llama3
   ```
2. **Access the Web Dashboard** via the local browser link provided by Streamlit (default: `http://localhost:8501`).
3. **💬 AI Research Chat Workspace:**
   - Ask complex research questions.
   - Utilize sliding memory to ask follow-up questions.
   - Click suggested prompts to see immediate answers.
4. **🔍 Search Papers Database:**
   - Choose between **Semantic Vector search** or **Exact search**.
   - Review match abstracts and lock down active chat scope.
   - Expand papers to view AI summarization or NLP extraction.
5. **📁 Upload Research PDF:**
   - Upload any scientific PDF paper.
   - Review extracted tables, references, and LaTeX equations.
   - Generate study notes and download them as markdown files.
6. **📊 Research Dashboard & 🕸️ Networks:**
   - View publication graphs, PCA embeddings projection clusters, word frequency charts, and interactive citation/topic node graphs.

---

## 📝 API & Module Documentation

### `config.py`
Central settings, model declarations (`all-MiniLM-L6-v2`, `Qwen/Qwen2.5-1.5B-Instruct`), file paths, and CS categories mapping dictionary.

### `embeddings/embedder.py`
- **`Embedder` (Singleton)**: Thread-safe class that manages sentence transformer weights.
  - `embed_query(text: str) -> np.ndarray`: Returns a 384-dimensional vector.
  - `embed_documents(texts: List[str]) -> np.ndarray`: Returns batch embeddings.

### `vectorstore/store.py`
- **`VectorStore`**: Integrates with FAISS to save/load index vectors.
  - `add_documents(docs: List[dict], embeddings: np.ndarray)`: Norms vectors and indices document mappings.
  - `similarity_search(query_vector: np.ndarray, k: int) -> List[Tuple[dict, float]]`: Executes cosine metric search.

### `models/llm.py`
- **`LLMEngine` (Singleton)**: Routes text requests.
  - Generates responses via Ollama.
  - Automatically loads local HuggingFace `transformers` causalLM pipeline as zero-config offline fallback.
  - Restores to mock rule response blocks if offline dependencies fail.

### `chatbot/engine.py`
- **`ChatbotEngine`**: Processes prompt compilations.
  - `query_dataset(...)`: Executes global RAG search + prompt framing.
  - `query_pdf(...)`: Runs context-matching against uploaded PDF chunks.

### `summarization/summarizer.py` & `extraction/extractor.py`
Academic parsers framing markdown outputs (Short, detailed, contributions, gap, authors, datasets, limitations, and evaluation metrics).

---

## 📈 Project Report & Technical Evaluation

### Embedding Method Evaluation
We selected `all-MiniLM-L6-v2` because it generates compact 384-dimensional embeddings (compared to 768 or 1536 dimensions in larger models). This provides a **75% reduction in memory footprint** and matches retrieval speeds within milliseconds, making it ideal for local CPU/GPU environments.

### Local RAG Fallback Architecture
Local inference can be brittle if services stop running. This system implements a three-tier model hierarchy:
1. **Tier 1 (Ollama)**: High-speed local model inference with low system overhead.
2. **Tier 2 (HuggingFace Transformers)**: Zero-config fallback. If Ollama is offline, the app programmatically sets up an in-memory LLM (`Qwen2.5-1.5B`).
3. **Tier 3 (Rule/Mock Engine)**: Prevents app crashes, generating structural demo content while printing setup guides.

---

## 🖼️ User Interface Screenshots Placeholders

Below are indicators representing where the major screens of the dashboard render:

#### 💬 Chat Workspace Layout
```
+-------------------------------------------------------------+
| [🔬 ArXiv Research]   💬 Chatbot: Scoped on "GPT-3 Model"   |
|   - Chat Workspace    ------------------------------------- |
|   - Search Engine     👤 USER: Can this outperform BERT?    |
|   - PDF Upload                                              |
|   - Dashboard         🔬 ASSISTANT: Yes, GPT-3's scaling...  |
|                       +----------------------------------+  |
|                       | [V] View Retrieved Sources (1)   |  |
|                       +----------------------------------+  |
+-------------------------------------------------------------+
```

#### 📊 Research Analytics Dashboard
```
+-------------------------------------------------------------+
| [🔬 ArXiv Research]   📊 Analytics Dashboard                |
|                       [25] Papers | [14] Categories         |
|                       ------------------------------------- |
|                       +------------------+---------------+  |
|                       |  Topic Pie Chart | Timeline Plot |  |
|                       +------------------+---------------+  |
|                       |  Word Cloud Frequency Chart      |  |
|                       +----------------------------------+  |
+-------------------------------------------------------------+
```

---
Developed for pairing production AI interfaces with high-performance local NLP stacks.
