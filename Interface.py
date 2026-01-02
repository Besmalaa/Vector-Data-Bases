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
st.title("Chat Vector Database")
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
# CHARGEMENT DES MODELES (cache Streamlit pour ne pas recharger à chaque run)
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
                    counter += 1

    embeddings = embed_model.encode(all_texts, show_progress_bar=True)

    collection.add(
        documents=all_texts,
        ids=all_ids,
        embeddings=embeddings.tolist()
    )

# =========================
# RECHERCHE / RAG LOCAL
# =========================
def ask_question_local(query, n_chunks=8, top_k=4):
    # Reformuler question pour mieux récupérer
    paraphrased = paraphrase_question(query)

    # Encode
    query_emb = embed_model.encode([paraphrased])
    results = collection.query(query_embeddings=query_emb.tolist(), n_results=n_chunks)
    docs = results["documents"][0]
    docs = sorted(docs, key=lambda x: (len(x)+x.count(".")), reverse=True)[:top_k]
    context = "\n".join(docs)

    # Prompt BART
    prompt = f"""
Tu es un assistant académique.
Réponds uniquement avec des informations explicatives tirées du contexte.
Ignore les titres, sommaires et listes.
Si le contexte est insuffisant, dis : "Information insuffisante".

CONTEXTE :
{context}

QUESTION :
{query}
"""
    inputs = bart_tokenizer.encode(prompt, return_tensors="pt", max_length=1024, truncation=True)
    outputs = bart_model.generate(inputs, max_length=250, min_length=80, num_beams=5, length_penalty=1.2, early_stopping=True)
    answer = bart_tokenizer.decode(outputs[0], skip_special_tokens=True)
    return answer

# =========================
# INTERFACE STREAMLIT
# =========================
chat_container = st.container()

input_col, button_col = st.columns([5,1], vertical_alignment="bottom")
with input_col:
    user_input = st.text_input("", placeholder="Pose ta question ici...", key="user_input", label_visibility="collapsed")
with button_col:
    send_clicked = st.button("Envoyer", use_container_width=True)

if send_clicked and user_input.strip():
    st.session_state.messages.append({"role":"user","content":user_input.strip()})
    
    with st.spinner("Recherche et génération de réponse..."):
        answer = ask_question_local(user_input)
    
    st.session_state.messages.append({"role":"assistant","content":answer})
    st.rerun()

# Affichage du chat
with chat_container:
    for message in st.session_state.messages:
        if message["role"]=="user":
            st.markdown(f"""
                <div style="display:flex; justify-content:flex-end; margin-bottom:10px;">
                    <div style="background-color:#4caf50; color:white; padding:10px 15px; border-radius:15px; max-width:60%; word-wrap:break-word;">
                        {message['content']}
                    </div>
                </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
                <div style="display:flex; justify-content:flex-start; margin-bottom:10px;">
                    <div style="background-color:#e5e5ea; color:black; padding:10px 15px; border-radius:15px; max-width:60%; word-wrap:break-word;">
                        {message['content']}
                    </div>
                </div>
            """, unsafe_allow_html=True)

# Bouton effacer
st.markdown("---")
if st.button("Effacer le chat", use_container_width=False):
    st.session_state.messages=[]
    st.rerun()
