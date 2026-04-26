"""
llm.py
------
Integrates with Google Gemini for RAG, Summarization, and Comparison.
"""

import google.generativeai as genai
import logging
import streamlit as st
import os

logger = logging.getLogger(__name__)

# Default model
MODEL_NAME = "gemini-2.5-flash"

def configure_llm(api_key: str):
    """Configures the Gemini API client with the given key."""
    clean_key = api_key.strip()
    os.environ["GOOGLE_API_KEY"] = clean_key
    genai.configure(api_key=clean_key)

def is_configured() -> bool:
    """Checks if the API key is configured."""
    return bool(st.session_state.get("gemini_api_key"))

def get_model():
    return genai.GenerativeModel(MODEL_NAME)

def generate_rag_answer(query: str, context_chunks: list) -> str:
    """
    Generates an answer to the query using the provided context chunks.
    """
    if not is_configured():
        return "⚠️ Please enter your Gemini API Key in the sidebar to enable AI answers."
        
    if not context_chunks:
        return "I could not find relevant information in the uploaded documents to answer your query."
        
    context_text = "\n\n---\n\n".join(
        [f"Document: {chunk['doc_name']} (Chunk {chunk['chunk_idx']})\nText: {chunk['text']}" for chunk in context_chunks]
    )
    
    prompt = f"""You are DocuQuery AI, an intelligent document assistant.
Please answer the user's question using ONLY the provided document context below. 
If the answer is not contained in the context, politely state that you cannot answer based on the current documents.
Always cite the source document name and chunk number when providing facts.

CONTEXT:
{context_text}

USER QUESTION: {query}
"""
    
    try:
        model = get_model()
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        logger.error(f"Error generating RAG answer: {e}")
        return f"❌ Error communicating with LLM: {str(e)}"

def summarize_document(text: str) -> str:
    """Generates a summary of the provided text."""
    if not is_configured():
        return "⚠️ Please enter your Gemini API Key in the sidebar to enable summarization."
        
    prompt = f"""You are DocuQuery AI. Please provide a comprehensive and structured summary of the following document text.
Include key takeaways, main topics discussed, and any notable conclusions.
Use Markdown formatting (bullet points, bold text, headers) to make it easy to read.

DOCUMENT TEXT:
{text[:30000]}
"""
    try:
        model = get_model()
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        logger.error(f"Error summarizing document: {e}")
        return f"❌ Error communicating with LLM: {str(e)}"

def compare_documents(doc1_name: str, doc1_text: str, doc2_name: str, doc2_text: str) -> str:
    """Compares two documents and highlights similarities and differences."""
    if not is_configured():
        return "⚠️ Please enter your Gemini API Key in the sidebar to enable document comparison."
        
    prompt = f"""You are DocuQuery AI. Please compare and contrast the following two documents.
Highlight the similarities, differences, and unique points of each document.
Use Markdown formatting (tables, bullet points, headers) for a clear comparison.

DOCUMENT 1: {doc1_name}
{doc1_text[:15000]}

DOCUMENT 2: {doc2_name}
{doc2_text[:15000]}
"""
    try:
        model = get_model()
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        logger.error(f"Error comparing documents: {e}")
        return f"❌ Error communicating with LLM: {str(e)}"
