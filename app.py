import os
import sys
import requests
import pandas as pd
import numpy as np
import streamlit as st
import streamlit.components.v1 as html_comp

# Add project path to python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import (
    APP_TITLE, APP_ICON, SAMPLE_DATA_PATH, PROCESSED_DATA_PATH,
    FAISS_INDEX_PATH, CS_CATEGORIES, TOP_K_SEARCH_RESULTS
)
from embeddings.embedder import Embedder
from vectorstore.store import VectorStore
from models.llm import LLMEngine
from chatbot.engine import ChatbotEngine
from summarization.summarizer import PaperSummarizer
from extraction.extractor import InformationExtractor
from visualization.visualizer import ResearchVisualizer
from utils.pdf_processor import PDFProcessor
from utils.helpers import clean_authors, format_equation_markdown, generate_study_notes_template

# Page configuration
st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load CSS
def load_css():
    css_path = os.path.join(os.path.dirname(__file__), "assets", "style.css")
    if os.path.exists(css_path):
        with open(css_path, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css()

# Initialization logic (Auto-run preprocessing if missing)
@st.cache_resource
def get_or_create_components():
    """
    Initializes and caches the heavy NLP and vector store components.
    Automatically preprocesses the dataset if the files do not exist yet.
    """
    if not os.path.exists(PROCESSED_DATA_PATH) or not os.path.exists(os.path.join(str(FAISS_INDEX_PATH), "index.faiss")):
        # Preprocessing needed
        with st.status("🚀 First-time Setup: Preprocessing baseline Computer Science dataset...", expanded=True) as status:
            st.write("1. Reading raw papers...")
            from preprocessing.preprocess import run_preprocessing_pipeline
            st.write("2. Cleaning abstracts and generating sentence embeddings...")
            run_preprocessing_pipeline()
            status.update(label="Initialization complete!", state="complete", expanded=False)
            
    # Load components
    embedder = Embedder()
    vector_store = VectorStore(str(FAISS_INDEX_PATH))
    llm = LLMEngine()
    chatbot = ChatbotEngine()
    summarizer = PaperSummarizer()
    extractor = InformationExtractor()
    
    # Load processed dataframe
    df = pd.read_parquet(PROCESSED_DATA_PATH)
    
    return embedder, vector_store, llm, chatbot, summarizer, extractor, df

# Try loading components
try:
    embedder, vector_store, llm, chatbot, summarizer, extractor, df_papers = get_or_create_components()
except Exception as e:
    st.error(f"Failed to initialize system components: {e}")
    st.info("Check logs/app.log for details, or ensure dependencies are installed.")
    st.stop()

# Initialize Session State Variables
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "active_pdf" not in st.session_state:
    st.session_state.active_pdf = None
if "active_paper" not in st.session_state:
    st.session_state.active_paper = None
if "selected_summary" not in st.session_state:
    st.session_state.selected_summary = None
if "selected_summary_paper_id" not in st.session_state:
    st.session_state.selected_summary_paper_id = None
if "selected_extraction" not in st.session_state:
    st.session_state.selected_extraction = None
if "selected_extraction_paper_id" not in st.session_state:
    st.session_state.selected_extraction_paper_id = None
if "top_k" not in st.session_state:
    st.session_state.top_k = TOP_K_SEARCH_RESULTS

# --- SIDEBAR NAVIGATION ---
st.sidebar.markdown(f"<h1 style='text-align: center; margin-bottom: 0px;'>🔬 {APP_TITLE}</h1>", unsafe_allow_html=True)
st.sidebar.markdown("<p style='text-align: center; color: #94a3b8; font-size: 0.85rem; margin-top: 0px;'>Domain-Expert CS Research Assistant</p>", unsafe_allow_html=True)
st.sidebar.markdown("---")

menu = st.sidebar.radio(
    "Navigation Workspace",
    [
        "💬 AI Research Chat",
        "🔍 Search Papers Database",
        "📁 Upload Research PDF",
        "📊 Research Dashboard",
        "🕸️ Interactive Networks",
        "⚙️ Engine Settings",
        "ℹ️ System Info"
    ]
)

st.sidebar.markdown("---")
# LLM Info Badge in Sidebar
st.sidebar.subheader("Active Engine")
engine_mode = llm.active_mode
st.sidebar.info(f"**LLM Model:**\n{engine_mode}\n\n**Embedding Index:**\nFAISS (25 baseline papers)")

if st.sidebar.button("Clear Chat History"):
    st.session_state.chat_history = []
    st.session_state.active_paper = None
    st.success("Chat history wiped.")
    st.rerun()

# --- 1. CHAT WORKSPACE ---
if menu == "💬 AI Research Chat":
    st.title("💬 Research Expert Chatbot")
    
    # Active topic banner
    if st.session_state.active_pdf:
        st.markdown(
            f"<div style='background: rgba(56, 189, 248, 0.1); border: 1px solid rgba(56, 189, 248, 0.3); padding: 10px; border-radius: 8px; margin-bottom: 15px;'>"
            f"🎯 **Active Context:** Analyzing uploaded PDF: <i>{st.session_state.active_pdf['name']}</i> "
            f"(Click 'Upload Research PDF' in sidebar to clear or upload a different file)"
            f"</div>",
            unsafe_allow_html=True
        )
    elif st.session_state.active_paper:
        st.markdown(
            f"<div style='background: rgba(99, 102, 241, 0.1); border: 1px solid rgba(99, 102, 241, 0.3); padding: 10px; border-radius: 8px; margin-bottom: 15px;'>"
            f"🎯 **Active Context:** Focused on paper: <b>{st.session_state.active_paper['title']}</b> "
            f"<span style='color:#94a3b8; font-size:0.8rem; margin-left: 10px;'>(Queries are scoped to this study)</span>"
            f"</div>",
            unsafe_allow_html=True
        )
        
    # Container for conversations
    chat_placeholder = st.container()
    
    with chat_placeholder:
        if len(st.session_state.chat_history) == 0:
            st.markdown(
                """
                ### Welcome to your AI Research Assistant!
                You can ask advanced questions, request paper comparisons, summarize concepts, or extract results from the local computer science literature dataset.
                
                **Try selecting a suggested question to start:**
                """
            )
            # Display suggested questions
            col1, col2 = st.columns(2)
            with col1:
                if st.button("Summarize 'Attention Is All You Need'", use_container_width=True):
                    st.session_state.chat_history.append({"role": "user", "content": "Summarize Attention Is All You Need"})
                    st.rerun()
                if st.button("How do Residual Networks (ResNet) ease deep network training?", use_container_width=True):
                    st.session_state.chat_history.append({"role": "user", "content": "How do Residual Networks (ResNet) ease deep network training?"})
                    st.rerun()
            with col2:
                if st.button("Explain Retrieval-Augmented Generation (RAG) in NLP", use_container_width=True):
                    st.session_state.chat_history.append({"role": "user", "content": "Explain Retrieval-Augmented Generation (RAG) in NLP"})
                    st.rerun()
                if st.button("What is Spanner globally-distributed database architecture?", use_container_width=True):
                    st.session_state.chat_history.append({"role": "user", "content": "What is Spanner globally-distributed database architecture?"})
                    st.rerun()
        else:
            # Render chat messages with custom CSS classes
            for msg in st.session_state.chat_history:
                role_class = "user" if msg["role"] == "user" else "assistant"
                avatar = "👤 USER" if msg["role"] == "user" else "🔬 ASSISTANT"
                
                st.markdown(
                    f"<div class='chat-message {role_class}'>"
                    f"<div class='chat-avatar'>{avatar}</div>"
                    f"<div>{msg['content']}</div>"
                    f"</div>",
                    unsafe_allow_html=True
                )
                
                # If assistant message has citations, show them inside a small collapsible drawer
                if msg.get("citations") and role_class == "assistant":
                    with st.expander("📚 View Retrieved Sources", expanded=False):
                        for c_idx, cite in enumerate(msg["citations"]):
                            st.markdown(
                                f"**[{c_idx+1}] {cite['title']}**\n"
                                f"*{cite['authors']}* — (arXiv:{cite['id']}) | `{cite['categories']}`\n\n"
                                f"> {cite['abstract'][:250]}...\n"
                                f"[Read Abstract](https://arxiv.org/abs/{cite['id']}) | [Download PDF](https://arxiv.org/pdf/{cite['id']}.pdf)\n"
                                f"---"
                            )
                            
    # Chat input
    if prompt := st.chat_input("Enter your research question..."):
        # Append user message to history and rerun to display immediately
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        st.rerun()
        
    # Generate response if the last message is from the user
    if len(st.session_state.chat_history) > 0 and st.session_state.chat_history[-1]["role"] == "user":
        query = st.session_state.chat_history[-1]["content"]
        
        # Render typing indicator animation in a placeholder
        typing_placeholder = st.empty()
        typing_placeholder.markdown(
            "<div class='typing-indicator'><span></span><span></span><span></span></div>",
            unsafe_allow_html=True
        )
        
        # Run query
        citations = []
        if st.session_state.active_pdf:
            # PDF QA Mode
            pdf_data = st.session_state.active_pdf
            response = chatbot.query_pdf(
                query, 
                st.session_state.chat_history[:-1], 
                pdf_data["chunks"], 
                pdf_data["meta"]
            )
        elif st.session_state.active_paper:
            # Scoped Paper RAG Mode
            context = (
                f"Title: {st.session_state.active_paper['title']}\n"
                f"Authors: {st.session_state.active_paper['authors']}\n"
                f"Abstract: {st.session_state.active_paper['abstract']}"
            )
            # Formulate custom template for scoped query
            scoped_prompt = f"Using context only for paper: '{st.session_state.active_paper['title']}'\nContext:\n{context}\n\nQuestion: {query}"
            response = llm.generate(scoped_prompt, system_prompt="You are answering a query focused on a specific paper.")
            citations = [{
                "id": st.session_state.active_paper.get("id", ""),
                "title": st.session_state.active_paper["title"],
                "authors": st.session_state.active_paper["authors"],
                "abstract": st.session_state.active_paper["abstract"],
                "categories": st.session_state.active_paper.get("categories", ""),
            }]
        else:
            # Global RAG Mode
            response, citations = chatbot.query_dataset(
                query,
                st.session_state.chat_history[:-1],
                vector_store,
                embedder,
                k=st.session_state.top_k
            )
            
        # Remove typing indicator
        typing_placeholder.empty()
        
        # Append assistant message and refresh UI
        st.session_state.chat_history.append({
            "role": "assistant",
            "content": response,
            "citations": citations
        })
        st.rerun()


# --- 2. SEARCH ENGINE ---
elif menu == "🔍 Search Papers Database":
    st.title("🔍 ArXiv Search Engine")
    st.markdown("Search CS papers by text keyword match or semantic similarity vectors.")
    
    st.markdown("### Search Configuration")
    search_col1, search_col2, search_col3 = st.columns([3, 2, 2])
    
    with search_col1:
        query = st.text_input("Enter Search Terms (e.g. 'Transformers', 'Convolutional Network', 'Satoshi')")
    with search_col2:
        search_mode = st.selectbox("Search Algorithm", ["Semantic Similarity (Vector)", "Exact Title/Keyword Search"])
    with search_col3:
        category_filter = st.selectbox(
            "Category Filter", 
            ["All Categories"] + list(CS_CATEGORIES.values())
        )

    if query:
        results = []
        if search_mode == "Semantic Similarity (Vector)":
            # Semantic search using FAISS
            query_vector = embedder.embed_query(query)
            search_results = vector_store.similarity_search(query_vector, k=10)
            
            # Map search scores
            for paper, score in search_results:
                paper["similarity_score"] = score
                results.append(paper)
        else:
            # Exact keyword match in dataframe
            query_l = query.lower()
            df_match = df_papers[
                df_papers["title"].str.lower().str.contains(query_l) |
                df_papers["abstract"].str.lower().str.contains(query_l) |
                df_papers["authors"].str.lower().str.contains(query_l)
            ]
            for r in df_match.to_dict(orient="records"):
                r["similarity_score"] = 1.0 # default
                results.append(r)
                
        # Apply category filter
        if category_filter != "All Categories":
            cat_key = [k for k, v in CS_CATEGORIES.items() if v == category_filter][0]
            results = [p for p in results if cat_key in p["categories"]]
            
        st.markdown(f"Found **{len(results)}** papers matching search criteria.")
        
        # Render results
        for idx, paper in enumerate(results):
            score_text = f" | Similarity: **{paper['similarity_score']:.2f}**" if "similarity_score" in paper and search_mode == "Semantic Similarity (Vector)" else ""
            
            with st.container():
                st.markdown(
                    f"<div style='background: rgba(255, 255, 255, 0.02); border: 1px solid rgba(255,255,255,0.06); padding: 15px; border-radius: 8px; margin-bottom:12px;'>"
                    f"<h4>{paper['title']}</h4>"
                    f"<p style='color: #94a3b8; margin: 4px 0;'>Authors: <i>{paper['authors']}</i></p>"
                    f"<span style='background: #334155; padding: 2px 8px; border-radius: 4px; font-size: 0.8rem; color: #f1f5f9;'>{paper['categories']}</span>"
                    f"<span style='color: #94a3b8; font-size: 0.85rem; margin-left: 10px;'>Updated: {paper['update_date']}{score_text}</span>"
                    f"<p style='margin-top: 10px; font-size:0.92rem; line-height:1.5; color:#cbd5e1;'>{paper['abstract']}</p>"
                    f"<a href='https://arxiv.org/abs/{paper['id']}' target='_blank'>View on ArXiv</a> | "
                    f"<a href='https://arxiv.org/pdf/{paper['id']}.pdf' target='_blank'>Download PDF</a>"
                    f"</div>",
                    unsafe_allow_html=True
                )
                
                # Action Buttons
                act_col1, act_col2, act_col3 = st.columns(3)
                with act_col1:
                    if st.button("💬 Set as Active Chat Context", key=f"chat_ctx_{paper['id']}"):
                        st.session_state.active_paper = paper
                        st.session_state.active_pdf = None
                        st.success(f"Context locked on: {paper['title']}")
                        st.rerun()
                with act_col2:
                    if st.button("📝 Generate Deep Summary", key=f"sum_{paper['id']}"):
                        with st.spinner("Generating structured summaries..."):
                            st.session_state.selected_summary = summarizer.summarize_paper(paper["title"], paper["abstract"])
                            st.session_state.selected_summary_paper_id = paper["id"]
                            st.session_state.selected_extraction = None # reset
                            st.session_state.selected_extraction_paper_id = None
                with act_col3:
                    if st.button("🔍 Extract Entities & Methods", key=f"ext_{paper['id']}"):
                        with st.spinner("Extracting technical details..."):
                            st.session_state.selected_extraction = extractor.extract_info(paper["title"], paper["abstract"], authors_meta=paper["authors"])
                            st.session_state.selected_extraction_paper_id = paper["id"]
                            st.session_state.selected_summary = None # reset
                            st.session_state.selected_summary_paper_id = None
                            
                # Summary renderer
                if st.session_state.selected_summary and st.session_state.get("selected_summary_paper_id") == paper["id"]:
                    # Ensure matching summary is shown
                    summary = st.session_state.selected_summary
                    st.markdown("---")
                    st.markdown("### 📝 Structured Summary")
                    sum_tab1, sum_tab2, sum_tab3, sum_tab4 = st.tabs(["Overview", "Contributions & Gap", "Applications", "Limitations"])
                    
                    with sum_tab1:
                        st.write(f"**Brief:** {summary['short_summary']}")
                        st.write(f"**Detail:** {summary['detailed_summary']}")
                    with sum_tab2:
                        st.write(f"**Key Contributions:**\n{summary['key_contributions']}")
                        st.write(f"**Research Gap:**\n{summary['research_gap']}")
                    with sum_tab3:
                        st.write(f"**Real-world Applications:**\n{summary['applications']}")
                        st.write(f"**Future Scope:**\n{summary['future_work']}")
                    with sum_tab4:
                        st.write(f"**Limitations & Scope boundaries:**\n{summary['limitations']}")
                        
                # Extraction renderer
                if st.session_state.selected_extraction and st.session_state.get("selected_extraction_paper_id") == paper["id"]:
                    ext = st.session_state.selected_extraction
                    st.markdown("---")
                    st.markdown("### 🔍 Extracted Information")
                    ext_col1, ext_col2 = st.columns(2)
                    with ext_col1:
                        st.write(f"**Authors:** {', '.join(ext['authors'])}")
                        st.write(f"**Institutions:** {', '.join(ext['institutions'])}")
                        st.write(f"**Models Used:** {', '.join(ext['models'])}")
                        st.write(f"**Algorithms:** {', '.join(ext['algorithms'])}")
                    with ext_col2:
                        st.write(f"**Datasets:** {', '.join(ext['datasets'])}")
                        st.write(f"**Metrics:** {', '.join(ext['metrics'])}")
                        st.write(f"**Numerical/Qualitative Results:**\n{ext['results']}")
                        st.write(f"**Future Work/Gaps:**\n{ext['future_work']}")
                        
                st.markdown("<br><br>", unsafe_allow_html=True)
    else:
        st.info("Enter keywords above to query the collection of landmark computer science papers.")

# --- 3. PDF UPLOADER & ANALYSIS ---
elif menu == "📁 Upload Research PDF":
    st.title("📁 Research Paper PDF Analyzer")
    st.markdown("Upload any scientific paper PDF to extract text, tables, equations, references, and ask target questions.")
    
    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])
    
    if uploaded_file:
        # Check if already processed to prevent duplicate processing loop
        if st.session_state.active_pdf and st.session_state.active_pdf["name"] == uploaded_file.name:
            pdf_data = st.session_state.active_pdf
        else:
            with st.spinner("Processing PDF: Extracting text segments, references and mathematical equations..."):
                full_text, page_texts = PDFProcessor.extract_text_from_pdf(uploaded_file)
                chunks = PDFProcessor.chunk_text(full_text)
                
                # Parse entities
                equations = PDFProcessor.extract_equations(full_text)
                tables = PDFProcessor.extract_tables(full_text)
                references = PDFProcessor.extract_references(full_text)
                
                # Mock metadata parsing (heurisitc)
                lines = full_text.split("\n")
                title = lines[0].strip() if len(lines) > 0 else uploaded_file.name
                authors = lines[1].strip() if len(lines) > 1 else "Unknown"
                
                pdf_data = {
                    "name": uploaded_file.name,
                    "full_text": full_text,
                    "page_count": len(page_texts),
                    "chunks": chunks,
                    "equations": equations,
                    "tables": tables,
                    "references": references,
                    "meta": {
                        "title": title,
                        "authors": authors
                    }
                }
                
                # Set as active context
                st.session_state.active_pdf = pdf_data
                st.session_state.active_paper = None # reset
                st.success("PDF processing complete! Scoped Chat context updated.")
                
        # Render analysis sections
        st.markdown(f"### PDF Summary: `{pdf_data['name']}` ({pdf_data['page_count']} Pages)")
        
        pdf_tab1, pdf_tab2, pdf_tab3, pdf_tab4, pdf_tab5 = st.tabs([
            "📚 Read / Scoped Chat", 
            "🧮 Equations", 
            "📊 Tables", 
            "🔗 References",
            "📝 Generate Study Notes"
        ])
        
        with pdf_tab1:
            st.markdown("#### Scoped PDF Chat")
            st.write("Ask any questions relating specifically to the uploaded PDF. The chatbot will only use text context from this document.")
            
            # Simple in-tab chat widget
            pdf_query = st.text_input("Ask question about this PDF:", key="pdf_q")
            if pdf_query:
                with st.spinner("Searching document context and generating answer..."):
                    pdf_ans = chatbot.query_pdf(
                        pdf_query, 
                        st.session_state.chat_history, 
                        pdf_data["chunks"], 
                        pdf_data["meta"]
                    )
                    st.markdown(f"**Answer:**\n{pdf_ans}")
                    
        with pdf_tab2:
            st.markdown("#### Extracted Mathematical Formulations")
            if pdf_data["equations"]:
                for idx, eq in enumerate(pdf_data["equations"]):
                    st.markdown(f"**Equation [{idx+1}]:**")
                    try:
                        st.latex(eq.replace("$", ""))
                    except Exception:
                        st.code(eq, language="latex")
            else:
                st.info("No explicit LaTeX block formations detected.")
                
        with pdf_tab3:
            st.markdown("#### Extracted Structured Table Grids")
            if pdf_data["tables"]:
                for idx, table in enumerate(pdf_data["tables"]):
                    st.markdown(f"**Table Context [{idx+1}]:**")
                    st.code(table)
            else:
                st.info("No tables detected using character spacing matrices.")
                
        with pdf_tab4:
            st.markdown("#### Extracted Bibliographic References")
            if pdf_data["references"]:
                for idx, ref in enumerate(pdf_data["references"]):
                    st.markdown(f"**[{idx+1}]** {ref}")
            else:
                st.info("Bibliography section not resolved automatically.")
                
        with pdf_tab5:
            st.markdown("#### Generate Consolidated Study Notes")
            if st.button("Generate Markdown Study Notes"):
                with st.spinner("Analyzing text chunks and summarizing..."):
                    # Generate short summary + detailed via LLM
                    summary_dict = summarizer.summarize_paper(pdf_data["meta"]["title"], pdf_data["full_text"][:4000])
                    notes_content = generate_study_notes_template(pdf_data["meta"]["title"], summary_dict)
                    
                    st.markdown("---")
                    st.markdown(notes_content)
                    
                    # Add download button
                    st.download_button(
                        "Download Notes (.md)",
                        data=notes_content,
                        file_name=f"{pdf_data['name']}_study_notes.md",
                        mime="text/markdown"
                    )

# --- 4. RESEARCH DASHBOARD ---
elif menu == "📊 Research Dashboard":
    st.title("📊 Research Dashboard")
    st.markdown("High-level analytics, trend charts, and keyword maps of processed arXiv computer science papers.")
    
    # Metrics row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(
            f"<div class='metric-card'><h3>{len(df_papers)}</h3><p>Total Papers</p></div>",
            unsafe_allow_html=True
        )
    with col2:
        cat_set = set()
        for c in df_papers["categories"]:
            cat_set.update(c.split())
        st.markdown(
            f"<div class='metric-card'><h3>{len(cat_set)}</h3><p>CS Subcategories</p></div>",
            unsafe_allow_html=True
        )
    with col3:
        st.markdown(
            f"<div class='metric-card'><h3>2004-2023</h3><p>Time Span</p></div>",
            unsafe_allow_html=True
        )
    with col4:
        st.markdown(
            f"<div class='metric-card'><h3>all-MiniLM</h3><p>Embedding Dimension (384)</p></div>",
            unsafe_allow_html=True
        )
        
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Plotly Charts
    dash_col1, dash_col2 = st.columns(2)
    with dash_col1:
        fig_topic = ResearchVisualizer.plot_topic_distribution(df_papers)
        st.plotly_chart(fig_topic, use_container_width=True)
        
    with dash_col2:
        fig_timeline = ResearchVisualizer.plot_publication_timeline(df_papers)
        st.plotly_chart(fig_timeline, use_container_width=True)
        
    # Word Cloud
    st.markdown("### Abstract Key Term Frequencies")
    fig_cloud = ResearchVisualizer.plot_word_cloud(df_papers)
    st.pyplot(fig_cloud)

# --- 5. INTERACTIVE NETWORKS ---
elif menu == "🕸️ Interactive Networks":
    st.title("🕸️ Research Concept Networks")
    st.markdown("Explore semantic relationships between papers, keywords, topics, and citation linkages.")
    
    viz_mode = st.selectbox(
        "Select Network Graph View",
        ["Knowledge Graph (Papers, Authors, Topics)", "Citation / Similarity Network", "Embedding Space Projection"]
    )
    
    if viz_mode == "Knowledge Graph (Papers, Authors, Topics)":
        st.write("Showing an interactive relationship graph. Green nodes represent main categories, orange nodes represent key authors, and blue nodes represent papers. Zoom, drag and click nodes to view details.")
        with st.spinner("Constructing Knowledge Graph..."):
            html_graph = ResearchVisualizer.generate_knowledge_graph(df_papers)
            html_comp.html(html_graph, height=520, scrolling=True)
            
    elif viz_mode == "Citation / Similarity Network":
        st.write("Showing linkages between papers based on explicit citations or high category semantic overlaps. Purple edges represent category links, and pink arrows represent citation directions.")
        with st.spinner("Constructing Citation Network..."):
            html_citations = ResearchVisualizer.generate_citation_network(df_papers)
            html_comp.html(html_citations, height=520, scrolling=True)
            
    elif viz_mode == "Embedding Space Projection":
        st.write("2D Dimensional reduction (PCA) showing semantic clustering of research papers. Hover over scatter points to inspect study abstracts.")
        with st.spinner("Computing dimensional reduction..."):
            # Load embeddings for projection
            all_docs = vector_store.get_all_documents()
            # Recreate vector stack
            if all_docs:
                # Retrieve document embedding vectors from FAISS index by re-encoding search text in batch
                search_texts = ["Title: " + doc["title"] + " | Abstract: " + doc["abstract"] for doc in all_docs]
                embeddings_arr = embedder.embed_documents(search_texts)
                
                fig_embed = ResearchVisualizer.plot_embeddings_space(all_docs, embeddings_arr)
                st.plotly_chart(fig_embed, use_container_width=True)
            else:
                st.info("Vector Database index is empty.")

# --- 6. SETTINGS ---
elif menu == "⚙️ Engine Settings":
    st.title("⚙️ Engine Configurations")
    st.markdown("Manage models, database size, and LLM fallbacks.")
    
    st.markdown("### Retrieval Settings")
    st.session_state.top_k = st.slider(
        "Top-K Search Matches to Retrieve (RAG Context)", 
        min_value=1, max_value=8, value=st.session_state.top_k
    )
    
    st.markdown("### local LLM Configurations (Ollama)")
    ollama_url = st.text_input("Ollama API URL", value=llm.ollama_url)
    ollama_model = st.text_input("Preferred Model Name", value=llm.ollama_model)
    
    # Sync immediately with LLM engine
    llm.ollama_url = ollama_url
    llm.ollama_model = ollama_model
    
    if st.button("Test Connection"):
        try:
            r = requests.post(
                ollama_url, 
                json={"model": ollama_model, "prompt": "Hello", "stream": False},
                timeout=5
            )
            if r.status_code == 200:
                st.success(f"Connection Successful! Verified model '{ollama_model}' on {ollama_url}.")
            else:
                st.warning(f"Ollama connected but model returned status code {r.status_code}. Make sure to run `ollama pull {ollama_model}`.")
        except Exception as ex:
            st.error(f"Failed to connect to local Ollama server: {ex}. Ensure Ollama app is running locally on port 11434.")
            
    st.markdown("### Offline Hugging Face Fallback")
    fallback_enabled = st.checkbox("Enable local HuggingFace CausalLM Fallback", value=llm.use_hf)
    llm.use_hf = fallback_enabled
    st.info("When enabled, the app will lazy-load and run a local Hugging Face transformer model on CPU/GPU if the Ollama server is unreachable.")


# --- 7. INFO ---
elif menu == "ℹ️ System Info":
    st.title("ℹ️ System Architecture & About")
    
    st.markdown(
        """
        ### About the ArXiv Research Expert
        This chatbot operates as a production-grade domain-expert assistant for Computer Science literature. It leverages a local RAG stack:
        
        #### Core Pipeline:
        1. **Data Preprocessing Pipeline:** Filters Kaggle arXiv data for computer science tags (`cs.*`), removes duplicates, cleans text, and constructs vector search embeddings using `all-MiniLM-L6-v2`.
        2. **FAISS Vector Store:** Houses paper coordinates for fast cosine-similarity searches.
        3. **LLM Orchestration:** Automatically connects to local **Ollama** models. If Ollama is unavailable, it spins up an offline local HuggingFace tokenizer pipeline (`Qwen/Qwen2.5-1.5B-Instruct`), guaranteeing continuous service.
        4. **Advanced NLP Extractions:** Parses LaTeX formulas, extracts tabular text structures, maps citation networks, and executes structured multi-level summary templates.
        
        ---
        Developed by Antigravity AI Assistant.
        """
    )
