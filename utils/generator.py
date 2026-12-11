"""
generator.py
-------------
Compatibility layer between app.py and the existing Gemini functions in llm.py.

Keeps the existing LLM implementation and adapts the function names and
arguments expected by app.py.
"""

from utils import llm as llm_module


def _configure(api_key: str, model_name: str) -> None:
    """Configure Gemini for the current request."""
    if not api_key or not api_key.strip():
        raise ValueError("Please enter your Gemini API key in the sidebar.")

    llm_module.configure_llm(api_key)
    if model_name and model_name.strip():
        llm_module.MODEL_NAME = model_name.strip()


def generate_grounded_answer(
    query: str,
    context_chunks: list,
    api_key: str,
    model_name: str = "gemini-2.5-flash",
) -> str:
    """Generate a document-grounded answer from retrieved chunks."""
    _configure(api_key, model_name)
    return llm_module.generate_rag_answer(query, context_chunks)


def summarize_document(
    document_name: str,
    document_text: str,
    api_key: str,
    model_name: str = "gemini-2.5-flash",
) -> str:
    """Summarize the supplied document text."""
    _configure(api_key, model_name)
    return llm_module.summarize_document(document_text)


def compare_documents(
    doc1_name: str,
    doc1_text: str,
    doc2_name: str,
    doc2_text: str,
    api_key: str,
    model_name: str = "gemini-2.5-flash",
) -> str:
    """Compare the contents of two documents."""
    _configure(api_key, model_name)
    return llm_module.compare_documents(
        doc1_name, doc1_text, doc2_name, doc2_text
    )
