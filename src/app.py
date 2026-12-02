import streamlit as st
import os
import sys
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import glob
import json

# Add current directory to path to allow imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from extract_text import extract_text_from_paper
from chunk_text import chunk_text
from embed_text import embed_chunks
from store_embeddings import store_embeddings
from search import search_query
from build_dataset import clean_paper_text
from config import DATA_DIR, MODEL_NAME, FINE_TUNED_MODEL_DIR

# Use the fine-tuned model when it has been trained locally (python src/finetune.py).
ACTIVE_MODEL = FINE_TUNED_MODEL_DIR if os.path.isdir(FINE_TUNED_MODEL_DIR) else MODEL_NAME


def paper_titles():
    """Map PDF file name -> paper title, using data/papers.json when it exists."""
    manifest = os.path.join(DATA_DIR, 'papers.json')
    if not os.path.exists(manifest):
        return {}
    with open(manifest) as f:
        return {p['pdf_file']: p['title'] for p in json.load(f)}

@st.cache_resource
def initialize_system():
    """
    Loads data, processes PDFs, and builds the search index.
    Cached to avoid reloading on every interaction.
    """
    # base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # data_dir = os.path.join(base_dir, 'data')
    
    pdf_files = glob.glob(os.path.join(DATA_DIR, '*.pdf'))
    if not pdf_files:
        st.error(f"No PDF files found in {DATA_DIR}!")
        return None, None, None, None

    all_chunks = []   # chunk texts
    sources = []      # paper title (or file name) for each chunk
    titles = paper_titles()

    # Process all PDFs with the same cleaning as the benchmark (drop references, fix hyphenation)
    with st.spinner('Processing PDFs...'):
        for pdf_path in sorted(pdf_files):
            text = extract_text_from_paper(pdf_path)
            if text:
                file_chunks = chunk_text(clean_paper_text(text))
                all_chunks.extend(file_chunks)
                name = os.path.basename(pdf_path)
                sources.extend([titles.get(name, name)] * len(file_chunks))
    
    if not all_chunks:
        st.error("No text extracted from PDFs.")
        return None, None, None, None

    with st.spinner('Loading Model and Creating Index...'):
        # Use the modular functions
        embeddings = embed_chunks(all_chunks, model_name=ACTIVE_MODEL)
        index = store_embeddings(embeddings)
        
        # We need the model for the search query encoding later
        # Since embed_chunks loads it internally, we might want to load it here or return it.
        # However, search_query expects 'model' to be passed. 
        # Let's instantiate the model here to pass it back, or refactor search_query.
        # For now, let's just load it here to keep the signature consistent.
        model = SentenceTransformer(ACTIVE_MODEL)
        
    return model, index, all_chunks, sources

def main():
    st.title("AI Research Assistant – Semantic Search for Computer Vision Papers")
    st.write("Ask a question and get the most relevant passages from your computer vision papers.")

    # File Upload Section
    with st.sidebar:
        st.header("Upload Papers")
        uploaded_files = st.file_uploader("Upload PDF", type=['pdf'], accept_multiple_files=True)
        if uploaded_files:
            if st.button("Process & Index"):
                with st.spinner("Processing uploaded files..."):
                    for uploaded_file in uploaded_files:
                        # Save file to data directory
                        save_path = os.path.join(DATA_DIR, uploaded_file.name)
                        with open(save_path, "wb") as f:
                            f.write(uploaded_file.getbuffer())
                    st.success(f"Uploaded {len(uploaded_files)} files!")
                    # Clear cache to force re-indexing on next reload
                    st.cache_resource.clear()
                    st.rerun()

    model, index, chunks, sources = initialize_system()

    if model and index and chunks:
        query = st.text_input("Ask a question:")

        if query:
            # Perform search
            distances, indices = search_query(query, model, index)
            
            st.subheader("Top Matching Results:")
            for i, idx in enumerate(indices[0]):
                if idx < len(chunks):
                    # Embeddings are unit-normalized, so squared L2 distance d gives cosine = 1 - d/2
                    similarity = 1 - distances[0][i] / 2
                    st.markdown(f"**Result {i+1}** · {sources[idx]} · similarity {similarity:.2f}")
                    st.info(chunks[idx])
                else:
                    st.warning("Index out of bounds.")

if __name__ == "__main__":
    main()
