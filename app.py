import streamlit as st
import pandas as pd
import numpy as np
import os
import re
import datetime
from io import BytesIO
from dotenv import load_dotenv

from utils.text_extractor import extract_text
from utils.preprocessor import clean_text, chunk_text, get_text_stats
from utils.embedder import embed_chunks, embed_query
from utils.vector_store import VectorStore
from utils.generator import generate_grounded_answer, summarize_document, compare_documents

load_dotenv()

# -----------------------------------------------------------------------------
# Configuration & Setup
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="DocuQuery AI v2",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# -----------------------------------------------------------------------------
# Custom CSS for Premium UI
# -----------------------------------------------------------------------------
def inject_custom_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Outfit:wght@400;500;600;700&display=swap');

    /* Global Typography & Spacing */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Outfit', sans-serif;
        font-weight: 600;
        letter-spacing: -0.5px;
    }
    
    .block-container {
        padding-top: 2rem !important;
        padding-bottom: 3rem !important;
        max-width: 1200px;
    }
    
    /* Glassmorphism Cards */
    .result-card, .stat-box, .report-card {
        background: rgba(150, 150, 150, 0.08);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(150, 150, 150, 0.2);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.05);
        transition: all 0.3s ease;
    }
    
    .result-card:hover, .stat-box:hover {
        transform: translateY(-4px);
        box-shadow: 0 12px 40px rgba(0, 0, 0, 0.1);
        border: 1px solid rgba(150, 150, 150, 0.3);
    }
    
    /* Typography inside Cards */
    .doc-title {
        font-family: 'Outfit', sans-serif;
        font-size: 1.2rem;
        font-weight: 600;
        margin-bottom: 8px;
        background: linear-gradient(90deg, #fb923c, #f97316);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        display: inline-block;
    }
    
    .chunk-meta {
        font-size: 0.8rem;
        color: #888;
        margin-bottom: 12px;
        display: flex;
        align-items: center;
        gap: 8px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .badge {
        background: rgba(249, 115, 22, 0.15);
        color: #f97316;
        padding: 3px 8px;
        border-radius: 12px;
        font-size: 0.7rem;
        font-weight: 700;
    }
    
    .chunk-text {
        font-size: 0.95rem;
        line-height: 1.6;
        color: inherit;
        opacity: 0.9;
        font-weight: 400;
        background: rgba(0,0,0,0.03);
        padding: 12px;
        border-radius: 8px;
        border-left: 3px solid #f97316;
    }

    /* Highlight */
    .highlight {
        background: linear-gradient(120deg, rgba(255, 213, 79, 0.4) 0%, rgba(255, 193, 7, 0.4) 100%);
        padding: 2px 4px;
        border-radius: 4px;
        font-weight: 600;
        color: inherit;
    }
    
    /* Animated Progress Bar */
    .score-container {
        width: 100%;
        background-color: rgba(150, 150, 150, 0.15);
        border-radius: 8px;
        margin-top: 8px;
        margin-bottom: 12px;
        overflow: hidden;
        height: 6px;
    }
    
    .score-bar {
        height: 100%;
        border-radius: 8px;
        background: linear-gradient(90deg, #fb923c 0%, #f97316 100%);
        position: relative;
        overflow: hidden;
    }
    
    /* Stat Box Polish */
    .stat-box {
        text-align: center;
        border-top: 4px solid #f97316;
    }
    .stat-box h3 {
        font-size: 2.2rem;
        margin: 0 0 4px 0;
        background: linear-gradient(90deg, #fb923c, #f97316);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .stat-box p {
        font-size: 0.95rem;
        margin: 0;
        opacity: 0.8;
        font-weight: 500;
    }
    
    /* Title Styling */
    .main-title {
        background: linear-gradient(to right, #fb923c, #f97316, #ea580c);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-family: 'Outfit', sans-serif;
        font-size: 3rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    .sub-title {
        font-size: 1.1rem;
        color: #666;
        margin-bottom: 2rem;
        font-weight: 400;
    }
    
    /* Streamlit Chat UI Overrides */
    div[data-testid="stChatMessage"] {
        background: rgba(150, 150, 150, 0.05);
        border-radius: 12px;
        padding: 1rem;
        margin-bottom: 1rem;
        border: 1px solid rgba(150, 150, 150, 0.1);
    }
    </style>
    """, unsafe_allow_html=True)

inject_custom_css()

# -----------------------------------------------------------------------------
# Session State Initialization
# -----------------------------------------------------------------------------
def init_session_state():
    if "store" not in st.session_state:
        store = VectorStore()
        store.load()
        st.session_state.store = store
        
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
        
    if "search_history" not in st.session_state:
        st.session_state.search_history = []
        
    if "analytics" not in st.session_state:
        st.session_state.analytics = {
            "searches_performed": 0,
            "total_documents_processed": 0,
            "chat_interactions": 0
        }
        
    if "gemini_api_key" not in st.session_state:
        # Read the shared key from Streamlit Cloud Secrets (never hard-code it).
        try:
            configured_key = st.secrets.get("GEMINI_API_KEY", os.getenv("GEMINI_API_KEY", ""))
        except Exception:
            # st.secrets may be unavailable when running locally without secrets.toml.
            configured_key = os.getenv("GEMINI_API_KEY", "")
        st.session_state.gemini_api_key = configured_key.strip()

    if "gemini_model" not in st.session_state:
        st.session_state.gemini_model = "gemini-2.5-flash"
        
init_session_state()
store = st.session_state.store

# -----------------------------------------------------------------------------
# Helper Functions
# -----------------------------------------------------------------------------
def process_uploaded_files(uploaded_files):
    """Processes newly uploaded files and adds them to the vector store."""
    if not uploaded_files:
        return
    
    with st.spinner(f"Processing {len(uploaded_files)} document(s)..."):
        progress_bar = st.progress(0)
        new_docs = 0
        
        for i, file in enumerate(uploaded_files):
            doc_name = file.name
            file_type = os.path.splitext(doc_name)[1].lower()
            
            if doc_name in store.unique_documents:
                st.warning(f"⚠️ '{doc_name}' is already in the database. Skipped.")
                continue
                
            file_bytes = file.read()
            text = extract_text(file_bytes, doc_name)
            
            if not text:
                st.error(f"❌ Failed to extract text from {doc_name}.")
                continue
                
            cleaned_text = clean_text(text)
            chunks = chunk_text(cleaned_text)
            
            if not chunks:
                st.warning(f"⚠️ '{doc_name}' contained no usable text.")
                continue
                
            embeddings = embed_chunks(chunks)
            store.add_document(doc_name, file_type, chunks, embeddings)
            new_docs += 1
            st.session_state.analytics["total_documents_processed"] += 1
            
            progress_bar.progress((i + 1) / len(uploaded_files))
            
        if new_docs > 0:
            store.save()
            st.success(f"✅ Successfully processed and indexed {new_docs} document(s)!")

# -----------------------------------------------------------------------------
# Sidebar: Navigation & Actions
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("<h2 style='text-align: center; font-family: Outfit; font-weight: 700; color: #f97316;'>DocuQuery AI <span style='color: #fb923c;'>v2</span></h2>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #888; margin-top: -10px;'>Intelligent Document Assistant</p>", unsafe_allow_html=True)
    
    st.divider()
    
    # Gemini Configuration
    st.markdown("### 🔑 Gemini API")
    if st.session_state.gemini_api_key:
        st.success("Gemini API key securely loaded from app settings.")
    else:
        st.warning("Gemini API key is not configured. Add GEMINI_API_KEY in Streamlit Cloud → Manage app → Settings → Secrets.")

    model_input = st.selectbox("Select Gemini Model", ["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"], index=["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"].index(st.session_state.gemini_model if st.session_state.gemini_model in ["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"] else "gemini-2.5-flash"))
    if model_input != st.session_state.gemini_model:
        st.session_state.gemini_model = model_input
        st.rerun()
        
    if not st.session_state.gemini_api_key:
        st.markdown("<div style='background-color:#ffffcc; padding: 10px; border-radius: 5px; color: black; font-weight: 500;'>Please enter your Gemini API Key to enable AI features.</div>", unsafe_allow_html=True)
        
    st.divider()
    
    app_mode = st.radio("Navigation", ["💬 Chat & Search", "📝 Summarize Document", "⚖️ Compare Documents", "📊 Analytics Dashboard"])
    
    st.divider()
    
    st.markdown("### 📄 Document Upload")
    uploaded_files = st.file_uploader(
        "Upload PDFs, DOCXs, or TXTs",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        label_visibility="collapsed"
    )
    if st.button("Process Documents", use_container_width=True, type="primary"):
        process_uploaded_files(uploaded_files)
        
    st.divider()
    
    st.markdown("### ⚙️ Database Actions")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Rebuild Index", help="Reload the FAISS index from disk", use_container_width=True):
            if store.load():
                st.success("Index reloaded!")
            else:
                st.error("No index found on disk.")
    with col2:
        if st.button("Clear DB", help="Wipe all data", use_container_width=True):
            store.clear()
            st.session_state.chat_history = []
            st.success("Database cleared.")
            st.rerun()

# -----------------------------------------------------------------------------
# Main Area: Chat & Search
# -----------------------------------------------------------------------------
if app_mode == "💬 Chat & Search":
    st.markdown("<div class='main-title'>Chat with your Documents</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-title'>Ask questions and get grounded answers based on your knowledge base via local AI.</div>", unsafe_allow_html=True)
    
    if not st.session_state.gemini_api_key:
        st.warning("⚠️ Please specify a Gemini API key in the sidebar.")
    
    # Display chat history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "sources" in msg and msg["sources"]:
                with st.expander("📚 Sources Used"):
                    for idx, res in enumerate(msg["sources"]):
                        score_pct = max(0, min(100, int(res["score"] * 100)))
                        card_html = f"""
                        <div class="result-card" style="padding: 12px; margin-bottom: 12px;">
                            <div class="doc-title" style="font-size: 1rem;">{res['doc_name']}</div>
                            <div class="chunk-meta" style="margin-bottom: 4px;">
                                <span class="badge">{res['file_type'].upper()}</span>
                                <span>CHUNK {res['chunk_idx']}</span>
                                <span>•</span>
                                <span>SCORE: {res['score']:.3f}</span>
                            </div>
                            <div class="chunk-text" style="font-size: 0.85rem; padding: 8px;">
                                {res['text']}
                            </div>
                        </div>
                        """
                        st.markdown(card_html, unsafe_allow_html=True)
                        
    # Chat Input
    if query := st.chat_input("Ask a question about your documents..."):
        if store.total_chunks == 0:
            st.error("Your document database is empty. Please upload some documents first.")
        else:
            # User Message
            st.chat_message("user").markdown(query)
            st.session_state.chat_history.append({"role": "user", "content": query})
            
            with st.chat_message("assistant"):
                with st.spinner(f"Searching and generating answer with Gemini..."):
                    # 1. Semantic Search
                    query_embedding = embed_query(query)
                    results = store.search(query_embedding, top_k=5)
                    st.session_state.analytics["searches_performed"] += 1
                    st.session_state.analytics["chat_interactions"] += 1
                    
                    st.session_state.search_history.insert(0, {
                        "query": query, 
                        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "results_count": len(results)
                    })
                    st.session_state.search_history = st.session_state.search_history[:50]
                    
                    # 2. Generate Answer
                    if st.session_state.gemini_api_key:
                        answer = generate_grounded_answer(query, results, st.session_state.gemini_api_key, st.session_state.gemini_model)
                        st.markdown(answer)
                        
                        # Display sources visually right away
                        if results:
                            with st.expander("📚 Sources Used"):
                                for idx, res in enumerate(results):
                                    score_pct = max(0, min(100, int(res["score"] * 100)))
                                    card_html = f"""
                                    <div class="result-card" style="padding: 12px; margin-bottom: 12px;">
                                        <div class="doc-title" style="font-size: 1rem;">{res['doc_name']}</div>
                                        <div class="chunk-meta" style="margin-bottom: 4px;">
                                            <span class="badge">{res['file_type'].upper()}</span>
                                            <span>CHUNK {res['chunk_idx']}</span>
                                            <span>•</span>
                                            <span>SCORE: {res['score']:.3f}</span>
                                        </div>
                                        <div class="chunk-text" style="font-size: 0.85rem; padding: 8px;">
                                            {res['text']}
                                        </div>
                                    </div>
                                    """
                                    st.markdown(card_html, unsafe_allow_html=True)
                                    
                        st.session_state.chat_history.append({"role": "assistant", "content": answer, "sources": results})
                    else:
                        st.error("Please configure an Ollama model name.")
                        # Fallback to just showing results
                        st.markdown("**Semantic Search Results:**")
                        for idx, res in enumerate(results):
                            st.write(f"- **{res['doc_name']}**: {res['text'][:150]}...")
                        st.session_state.chat_history.append({"role": "assistant", "content": "Here are the top results (Model not specified).", "sources": results})

# -----------------------------------------------------------------------------
# Main Area: Summarize Document
# -----------------------------------------------------------------------------
elif app_mode == "📝 Summarize Document":
    st.markdown("<div class='main-title'>Document Summarization</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-title'>Generate a comprehensive AI summary of any indexed document using Ollama.</div>", unsafe_allow_html=True)
    
    if not st.session_state.gemini_api_key:
        st.warning("⚠️ Please specify a Gemini API key in the sidebar.")
        
    all_docs = store.unique_documents
    if not all_docs:
        st.info("No documents available. Upload documents first.")
    else:
        selected_doc = st.selectbox("Select a document to summarize:", all_docs)
        if st.button("Generate Summary", type="primary") and st.session_state.gemini_api_key:
            with st.spinner(f"Analyzing and summarizing '{selected_doc}' with Gemini..."):
                doc_text = store.get_document_text(selected_doc)
                summary = summarize_document(selected_doc, doc_text, st.session_state.gemini_api_key, st.session_state.gemini_model)
                
                st.markdown(f"""
                <div class="report-card">
                    <h3 style="margin-top: 0; color: #f97316;">Summary: {selected_doc}</h3>
                    <hr style="opacity: 0.2;">
                    <div style="font-size: 1.05rem; line-height: 1.7;">
                        {summary}
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                st.download_button(
                    label="📥 Download Summary (TXT)",
                    data=summary.encode('utf-8'),
                    file_name=f"summary_{selected_doc}.txt",
                    mime="text/plain"
                )

# -----------------------------------------------------------------------------
# Main Area: Compare Documents
# -----------------------------------------------------------------------------
elif app_mode == "⚖️ Compare Documents":
    st.markdown("<div class='main-title'>Compare Documents</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-title'>Analyze similarities and differences between two documents using Ollama.</div>", unsafe_allow_html=True)
    
    if not st.session_state.gemini_api_key:
        st.warning("⚠️ Please specify a Gemini API key in the sidebar.")
        
    all_docs = store.unique_documents
    if len(all_docs) < 2:
        st.info("You need at least two documents in the database to use the comparison feature.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            doc1 = st.selectbox("Select First Document (Doc A):", all_docs, index=0)
        with col2:
            doc2 = st.selectbox("Select Second Document (Doc B):", all_docs, index=min(1, len(all_docs)-1))
            
        if doc1 == doc2:
            st.warning("Please select two different documents to compare.")
        else:
            if st.button("Generate Comparison Report", type="primary") and st.session_state.gemini_api_key:
                with st.spinner(f"Analyzing documents for comparison with Gemini..."):
                    text1 = store.get_document_text(doc1)
                    text2 = store.get_document_text(doc2)
                    
                    comparison_report = compare_documents(doc1, text1, doc2, text2, st.session_state.gemini_api_key, st.session_state.gemini_model)
                    
                    st.markdown(f"""
                    <div class="report-card">
                        <h3 style="margin-top: 0; color: #f97316;">Comparison Report</h3>
                        <p style="color: #666; font-size: 0.9rem;"><strong>Doc A:</strong> {doc1} | <strong>Doc B:</strong> {doc2}</p>
                        <hr style="opacity: 0.2;">
                        <div style="font-size: 1.05rem; line-height: 1.7;">
                            {comparison_report}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    st.download_button(
                        label="📥 Download Comparison Report (TXT)",
                        data=comparison_report.encode('utf-8'),
                        file_name=f"comparison_report.txt",
                        mime="text/plain"
                    )

# -----------------------------------------------------------------------------
# Main Area: Analytics Dashboard
# -----------------------------------------------------------------------------
elif app_mode == "📊 Analytics Dashboard":
    st.markdown("<div class='main-title'>System Analytics</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-title'>Overview of your knowledge base and usage metrics.</div>", unsafe_allow_html=True)
    
    # Key Metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
        <div class="stat-box">
            <h3>{len(store.unique_documents)}</h3>
            <p>Documents Indexed</p>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="stat-box">
            <h3>{store.total_chunks}</h3>
            <p>Semantic Chunks</p>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="stat-box">
            <h3>{st.session_state.analytics['searches_performed']}</h3>
            <p>Total Searches</p>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown(f"""
        <div class="stat-box">
            <h3>{st.session_state.analytics['chat_interactions']}</h3>
            <p>Chat Interactions</p>
        </div>
        """, unsafe_allow_html=True)
        
    st.divider()
    
    col_docs, col_hist = st.columns(2)
    
    with col_docs:
        # Document Inventory
        st.markdown("### 📑 Indexed Documents")
        if store.unique_documents:
            inventory_data = [{"Document Name": d, "File Type": os.path.splitext(d)[1]} for d in store.unique_documents]
            df_inv = pd.DataFrame(inventory_data)
            st.dataframe(df_inv, use_container_width=True)
        else:
            st.info("No documents have been uploaded yet.")
            
    with col_hist:
        # Search History
        st.markdown("### 🕒 Recent Activity")
        if st.session_state.search_history:
            history_df = pd.DataFrame(st.session_state.search_history)
            st.dataframe(history_df, use_container_width=True)
            
            csv_data = history_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Export Chat & Search History (CSV)",
                data=csv_data,
                file_name="activity_history.csv",
                mime="text/csv",
            )
        else:
            st.info("No searches performed yet.")
