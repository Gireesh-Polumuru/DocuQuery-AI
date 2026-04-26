import streamlit as st
import pandas as pd
import numpy as np
import os
import re
import datetime
import json
from io import BytesIO

from utils.text_extractor import extract_text
from utils.preprocessor import clean_text, chunk_text, get_text_stats
from utils.embedder import embed_chunks, embed_query
from utils.vector_store import VectorStore
from utils.llm import configure_llm, generate_rag_answer, summarize_document, compare_documents

# -----------------------------------------------------------------------------
# Configuration & Setup
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="DocuQuery AI v2",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------------------------------------------------------
# Custom CSS for Premium UI
# -----------------------------------------------------------------------------
def inject_custom_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Outfit:wght@400;500;600;700;800&display=swap');

    /* Hide Streamlit Defaults */
    #MainMenu {visibility: hidden;}
    header {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Animated Gradient Background for the main app */
    .stApp {
        background: linear-gradient(120deg, #fdfbfb 0%, #ebedee 100%);
        background-size: 200% 200%;
        animation: gradientBG 15s ease infinite;
        color: #2c3e50;
    }
    
    @keyframes gradientBG {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }

    /* Global Typography & Spacing */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Outfit', sans-serif;
        font-weight: 700;
        letter-spacing: -0.5px;
        color: #1a252f;
    }
    
    .block-container {
        padding-top: 1rem !important;
        padding-bottom: 3rem !important;
        max-width: 1200px;
    }
    
    /* Glassmorphism Cards (Light Mode) */
    .result-card, .stat-box {
        background: rgba(255, 255, 255, 0.7);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border: 1px solid rgba(255, 255, 255, 0.8);
        border-radius: 20px;
        padding: 28px;
        margin-bottom: 24px;
        box-shadow: 0 10px 40px rgba(0, 0, 0, 0.05);
        transition: all 0.4s cubic-bezier(0.25, 0.8, 0.25, 1);
        color: #2c3e50;
    }
    
    .result-card:hover, .stat-box:hover {
        transform: translateY(-5px);
        box-shadow: 0 15px 50px rgba(0, 0, 0, 0.1);
        border: 1px solid rgba(255, 255, 255, 1);
    }
    
    /* Typography inside Cards */
    .doc-title {
        font-family: 'Outfit', sans-serif;
        font-size: 1.4rem;
        font-weight: 700;
        margin-bottom: 12px;
        background: linear-gradient(90deg, #0052D4, #4364F7, #6FB1FC);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        display: inline-block;
    }
    
    .chunk-meta {
        font-size: 0.85rem;
        color: #7f8c8d;
        margin-bottom: 14px;
        display: flex;
        align-items: center;
        gap: 10px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .badge {
        background: rgba(67, 100, 247, 0.1);
        color: #4364F7;
        padding: 4px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 800;
    }
    
    .chunk-text {
        font-size: 1.05rem;
        line-height: 1.7;
        color: #34495e;
        font-weight: 400;
    }
    
    /* Stat Box Polish */
    .stat-box {
        text-align: center;
        border-top: 5px solid #4364F7;
    }
    .stat-box h3 {
        font-size: 2.5rem;
        margin: 0 0 8px 0;
        background: linear-gradient(90deg, #0052D4, #4364F7);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
    }
    .stat-box p {
        font-size: 0.95rem;
        margin: 0;
        color: #7f8c8d;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    /* Streamlit Chat Adjustments */
    .stChatMessage {
        background: rgba(255, 255, 255, 0.8) !important;
        border-radius: 16px !important;
        padding: 1.5rem !important;
        border: 1px solid rgba(255, 255, 255, 0.9);
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.03);
    }
    
    /* Premium Button Override */
    div.stButton > button {
        background: linear-gradient(90deg, #0052D4, #4364F7, #6FB1FC);
        color: white;
        border: none;
        border-radius: 30px;
        font-weight: 600;
        padding: 0.6rem 1.5rem;
        box-shadow: 0 4px 15px rgba(67, 100, 247, 0.3);
        transition: all 0.3s ease;
    }
    div.stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(67, 100, 247, 0.4);
        color: white;
        border: none;
    }
    
    /* Sidebar styling tweaks */
    [data-testid="stSidebar"] {
        background: rgba(245, 247, 250, 0.95);
        border-right: 1px solid rgba(0,0,0,0.05);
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
        
    if "search_history" not in st.session_state:
        st.session_state.search_history = []
        
    if "messages" not in st.session_state:
        st.session_state.messages = []
        
    if "analytics" not in st.session_state:
        st.session_state.analytics = {
            "searches_performed": 0,
            "total_documents_processed": 0
        }
        
    if "gemini_api_key" not in st.session_state:
        st.session_state.gemini_api_key = ""

init_session_state()
store = st.session_state.store

# Ensure API Key is passed to the LLM module
if st.session_state.gemini_api_key:
    configure_llm(st.session_state.gemini_api_key)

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
    st.title("✨ DocuQuery AI v2")
    st.markdown("Intelligent Document Assistant")
    
    api_key_input = st.text_input("Gemini API Key", type="password", value=st.session_state.gemini_api_key, placeholder="Enter Google Gemini API Key")
    api_key = api_key_input.strip() if api_key_input else ""
    if api_key != st.session_state.gemini_api_key:
        st.session_state.gemini_api_key = api_key
        if api_key:
            configure_llm(api_key)
        st.rerun()
    
    if not st.session_state.gemini_api_key:
        st.warning("Please enter your Gemini API Key to enable AI features.")

    st.divider()
    
    app_mode = st.radio("Navigation", [
        "💬 Chat with Documents", 
        "📝 Summarize", 
        "⚖️ Compare", 
        "📊 Analytics & History"
    ])
    
    st.divider()
    
    st.subheader("📄 Document Upload")
    uploaded_files = st.file_uploader(
        "Upload PDFs, DOCXs, or TXTs",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True
    )
    if st.button("Process Documents", use_container_width=True, type="primary"):
        process_uploaded_files(uploaded_files)
        
    st.divider()
    
    st.subheader("⚙️ Database Actions")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Rebuild Index", help="Reload the FAISS index", use_container_width=True):
            if store.load():
                st.success("Index reloaded!")
            else:
                st.error("No index found.")
    with col2:
        if st.button("Clear DB", help="Wipe all data", use_container_width=True):
            store.clear()
            st.session_state.messages = []
            st.success("Cleared.")
            st.rerun()

# -----------------------------------------------------------------------------
# Main Area: Chat with Documents
# -----------------------------------------------------------------------------
if app_mode == "💬 Chat with Documents":
    st.title("💬 Chat with your Documents")
    st.markdown("Ask questions and get AI answers grounded in your indexed documents.")
    
    if store.total_chunks == 0:
        st.info("👋 Welcome! Please upload some documents in the sidebar to start chatting.")
    else:
        # Display chat messages
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if "sources" in message and message["sources"]:
                    with st.expander("🔍 View Sources"):
                        for res in message["sources"]:
                            st.markdown(f"**{res['doc_name']}** (Chunk {res['chunk_idx']}, Score: {res['score']:.2f})")
                            st.caption(res["text"])
        
        # Chat Input
        if prompt := st.chat_input("Ask a question about your documents..."):
            # Add user message to state
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
                
            # Generate AI response
            with st.chat_message("assistant"):
                with st.spinner("Searching and generating answer..."):
                    # 1. Semantic Search
                    query_embedding = embed_query(prompt)
                    results = store.search(query_embedding, top_k=5)
                    st.session_state.analytics["searches_performed"] += 1
                    
                    st.session_state.search_history.insert(0, {
                        "query": prompt, 
                        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "results_count": len(results)
                    })
                    st.session_state.search_history = st.session_state.search_history[:50]
                    
                    # 2. Generate RAG Answer
                    answer = generate_rag_answer(prompt, results)
                    
                    st.markdown(answer)
                    if results:
                        with st.expander("🔍 View Sources"):
                            for res in results:
                                st.markdown(f"**{res['doc_name']}** (Chunk {res['chunk_idx']}, Score: {res['score']:.2f})")
                                st.caption(res["text"])
                                
            # Add assistant message to state
            st.session_state.messages.append({
                "role": "assistant", 
                "content": answer,
                "sources": results
            })

# -----------------------------------------------------------------------------
# Main Area: Summarize
# -----------------------------------------------------------------------------
elif app_mode == "📝 Summarize":
    st.title("📝 Document Summarization")
    st.markdown("Generate concise AI summaries of your uploaded documents.")
    
    all_docs = store.unique_documents
    if not all_docs:
        st.info("No documents available. Upload documents first.")
    else:
        selected_doc = st.selectbox("Select a document to summarize:", all_docs)
        if st.button("Generate Summary", type="primary"):
            with st.spinner(f"Summarizing {selected_doc}..."):
                doc_text = store.get_document_text(selected_doc)
                summary = summarize_document(doc_text)
                st.markdown("### Summary")
                st.write(summary)
                
                # Export option
                st.download_button(
                    label="📥 Download Summary",
                    data=summary.encode("utf-8"),
                    file_name=f"summary_{selected_doc}.txt",
                    mime="text/plain"
                )

# -----------------------------------------------------------------------------
# Main Area: Compare
# -----------------------------------------------------------------------------
elif app_mode == "⚖️ Compare":
    st.title("⚖️ Document Comparison")
    st.markdown("Select two documents to compare their similarities, differences, and key insights.")
    
    all_docs = store.unique_documents
    if len(all_docs) < 2:
        st.info("Please upload at least TWO documents to use the compare feature.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            doc1 = st.selectbox("Select Document 1:", all_docs, index=0)
        with col2:
            doc2 = st.selectbox("Select Document 2:", all_docs, index=1 if len(all_docs) > 1 else 0)
            
        if st.button("Compare Documents", type="primary"):
            if doc1 == doc2:
                st.warning("Please select two different documents to compare.")
            else:
                with st.spinner("Analyzing and comparing documents..."):
                    text1 = store.get_document_text(doc1)
                    text2 = store.get_document_text(doc2)
                    
                    comparison = compare_documents(doc1, text1, doc2, text2)
                    st.markdown("### Comparison Report")
                    st.write(comparison)
                    
                    # Export option
                    st.download_button(
                        label="📥 Download Comparison",
                        data=comparison.encode("utf-8"),
                        file_name=f"comparison_{doc1}_vs_{doc2}.txt",
                        mime="text/plain"
                    )

# -----------------------------------------------------------------------------
# Main Area: Analytics & History
# -----------------------------------------------------------------------------
elif app_mode == "📊 Analytics & History":
    st.title("📊 System Analytics & History")
    
    # Key Metrics
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"""
        <div class="stat-box">
            <h3>{len(store.unique_documents)}</h3>
            <p>Total Documents</p>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="stat-box">
            <h3>{store.total_chunks}</h3>
            <p>Total Chunks Indexed</p>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="stat-box">
            <h3>{st.session_state.analytics['searches_performed']}</h3>
            <p>RAG Queries Performed</p>
        </div>
        """, unsafe_allow_html=True)
        
    st.divider()
    
    st.subheader("📑 Indexed Documents")
    if store.unique_documents:
        inventory_data = [{"Document Name": d, "File Type": os.path.splitext(d)[1].upper()} for d in store.unique_documents]
        df_inv = pd.DataFrame(inventory_data)
        st.dataframe(df_inv, use_container_width=True)
    else:
        st.info("No documents have been uploaded yet.")
        
    st.subheader("🕒 Chat / Search History")
    if st.session_state.search_history:
        history_df = pd.DataFrame(st.session_state.search_history)
        st.dataframe(history_df, use_container_width=True)
        
        # Export Analytics
        csv_data = history_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download History as CSV",
            data=csv_data,
            file_name="search_history.csv",
            mime="text/csv",
        )
    else:
        st.info("No queries performed yet.")
    
    # Export Chat Session
    st.subheader("💬 Export Current Chat Session")
    if st.session_state.messages:
        chat_text = "DocuQuery AI v2 - Chat Session\n" + "="*40 + "\n\n"
        for m in st.session_state.messages:
            role = "User" if m["role"] == "user" else "AI"
            chat_text += f"{role}:\n{m['content']}\n\n"
            
        st.download_button(
            label="📥 Download Chat Session (TXT)",
            data=chat_text.encode("utf-8"),
            file_name="chat_session.txt",
            mime="text/plain"
        )
    else:
        st.info("No active chat to export.")
