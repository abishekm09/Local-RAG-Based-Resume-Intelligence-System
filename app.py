import os
import streamlit as st
from pypdf import PdfReader
from ctransformers import AutoModelForCausalLM
import chromadb
from chromadb.utils import embedding_functions

# --- 1. Persistence & Directory Setup ---
CHROMA_PATH = "./chroma_db"
if not os.path.exists(CHROMA_PATH):
    os.makedirs(CHROMA_PATH)

# --- 2. Initialize ChromaDB & Local Embeddings ---
# This creates a 384-dimensional vector map of your text
default_ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = client.get_or_create_collection(name="resume_vault", embedding_function=default_ef)

# --- 3. Model Loader (TinyLlama - 100% Offline) ---
@st.cache_resource
def load_llm():
    return AutoModelForCausalLM.from_pretrained(
        "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf", 
        model_type="llama",
        temperature=0.0,
        context_length=2048
    )

llm = load_llm()

# --- 4. Helper Functions ---
def get_chunks(text, size=700):
    """Chunks the text to fit into the model's memory safely."""
    return [text[i:i+size] for i in range(0, len(text), size)]

# --- 5. Streamlit UI: Sidebar & Vault Management ---
st.set_page_config(page_title="Local RAG-Based Resume Intelligence System", page_icon="⚖️")
st.title("Local RAG-Based Resume Intelligence System")

with st.sidebar:
    st.header("📂 Document Ingestion")
    uploaded_file = st.file_uploader("Upload a Resume (PDF)", type="pdf")
    
    if uploaded_file:
        with st.spinner("Processing PDF and creating vectors..."):
            reader = PdfReader(uploaded_file)
            full_text = " ".join([p.extract_text() for p in reader.pages if p.extract_text()])
            chunks = get_chunks(full_text)
            
            # Add to ChromaDB
            collection.add(
                documents=chunks,
                ids=[f"{uploaded_file.name}_{i}" for i in range(len(chunks))],
                metadatas=[{"source": uploaded_file.name}] * len(chunks)
            )
            st.success(f"Indexed: {uploaded_file.name}")
            st.rerun()

    st.markdown("---")
    st.header("🗄️ Vault Inventory")
    
    # Logic to see what is already in the DB
    existing_data = collection.get(include=['metadatas'])
    if existing_data['metadatas']:
        unique_sources = sorted(list(set([m['source'] for m in existing_data['metadatas']])))
        for source in unique_sources:
            col1, col2 = st.columns([4, 1])
            col1.write(f"📄 {source}")
            # Delete specific file
            if col2.button("🗑️", key=source):
                collection.delete(where={"source": source})
                st.rerun()
    else:
        st.info("The vault is currently empty.")

    if st.button("🚨 Wipe Entire Database"):
        client.delete_collection("resume_vault")
        st.rerun()

# --- 6. Main Interaction: Semantic Search & RAG ---
st.subheader("💬 Comparative Analysis")
user_query = st.text_input("Ask about the candidates (e.g., 'Who has more Python experience?'):")

if user_query:
    # STEP 1: Semantic Retrieval
    # We pull the 4 most relevant chunks from the database
    results = collection.query(query_texts=[user_query], n_results=4)
    
    if not results['documents'] or not results['documents'][0]:
        st.warning("⚠️ No relevant matches found in the resumes.")
    else:
        # STEP 2: Context Construction
        context = ""
        found_sources = set()
        for doc, meta in zip(results['documents'][0], results['metadatas'][0]):
            context += f"\n[SOURCE: {meta['source']}]\n{doc}\n"
            found_sources.add(meta['source'])

        # STEP 3: Deterministic Generation
        prompt = f"""<|system|>
You are an expert recruiter. Use ONLY the Context provided below.
If the information is not in the context, say "I cannot find this in the resumes."
Context:
{context}</s>
<|user|>
{user_query}</s>
<|assistant|>
Based on the resumes for {', '.join(found_sources)}, """

        with st.spinner("🤖 Analyzing candidates..."):
            response = llm(prompt)
            st.markdown("### **AI Insight:**")
            st.write(response.strip())

# --- 7. Technical Debug (Optional) ---
with st.expander("🛠️ View Vector Matches (Debug)"):
    if user_query and results:
        st.json(results)