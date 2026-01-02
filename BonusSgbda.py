# =========================
# IMPORTS
# =========================
import os
import fitz  # PyMuPDF
import chromadb
from sentence_transformers import SentenceTransformer
from transformers import BartTokenizer, BartForConditionalGeneration, T5Tokenizer, T5ForConditionalGeneration
import torch
import streamlit as st

# =========================
# CONFIG STREAMLIT
# =========================
st.set_page_config(page_title="RAG Chat", page_icon="💬", layout="wide")
st.title("Chat Vector Database (RAG + BART + T5)")
st.markdown("---")

if "messages" not in st.session_state:
    st.session_state.messages = []

# =========================
# CONFIG FICHIERS / BASE
# =========================
PDF_FOLDER = r"C:\Users\LENOVO T14S\Downloads\bonus_pdf"
PERSIST_DIR = r"C:\Users\LENOVO T14S\Downloads\chromadb_data"
COLLECTION_NAME = "bonus_documents"

# =========================
# CHARGEMENT DES MODELES
# =========================
@st.cache_resource(show_spinner=True)
def load_models():
    # Embeddings
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")

    # BART
    bart_tokenizer = BartTokenizer.from_pretrained("facebook/bart-large-cnn")
    bart_model = BartForConditionalGeneration.from_pretrained("facebook/bart-large-cnn")

    # T5 pour paraphrase
    t5_tokenizer = T5Tokenizer.from_pretrained("Vamsi/T5_Paraphrase_Paws")
    t5_model = T5ForConditionalGeneration.from_pretrained("Vamsi/T5_Paraphrase_Paws")

    # ChromaDB
    client = chromadb.PersistentClient(path=PERSIST_DIR)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    return embed_model, bart_tokenizer, bart_model, t5_tokenizer, t5_model, collection

embed_model, bart_tokenizer, bart_model, t5_tokenizer, t5_model, collection = load_models()

# =========================
# CHUNKING
# =========================
def chunk_text(text, max_length=600, overlap=50):
    paragraphs = [p.strip() for p in text.split("\n") if len(p.strip()) > 50]
    chunks = []
    current_chunk = ""
    for p in paragraphs:
        if len(current_chunk) + len(p) < max_length:
            current_chunk += " " + p
        else:
            chunks.append(current_chunk.strip())
            current_chunk = p
    if current_chunk:
        chunks.append(current_chunk.strip())
    # Ajouter overlap
    final_chunks = []
    for i, c in enumerate(chunks):
        if i > 0:
            c = chunks[i-1][-overlap:] + " " + c
        final_chunks.append(c)
    return final_chunks

# =========================
# FILTRAGE DES CHUNKS
# =========================
def is_informative(chunk):
    bad_keywords = ["table of contents","contents","abstract","keywords","introduction","references","bibliography"]
    if len(chunk) < 200:
        return False
    chunk_lower = chunk.lower()
    return not any(k in chunk_lower for k in bad_keywords)

# =========================
# REFORMULATION AUTOMATIQUE
# =========================
def paraphrase_question(question):
    input_text = "paraphrase: " + question + " </s>"
    inputs = t5_tokenizer.encode(input_text, return_tensors="pt", max_length=128, truncation=True)
    outputs = t5_model.generate(inputs, max_length=128, num_beams=5, num_return_sequences=1, temperature=1.5)
    return t5_tokenizer.decode(outputs[0], skip_special_tokens=True)

# =========================
# INDEXATION DES PDF
# =========================
def index_pdfs():
    all_texts = []
    all_ids = []
    counter = 0
    for filename in os.listdir(PDF_FOLDER):
        if filename.lower().endswith(".pdf"):
            path = os.path.join(PDF_FOLDER, filename)
            doc = fitz.open(path)
            text = "".join(page.get_text() for page in doc)
            chunks = chunk_text(text)
            for chunk in chunks:
                if is_informative(chunk):
                    all_texts.append(chunk)
                    all_ids.append(f"{filename}_{counter}")
