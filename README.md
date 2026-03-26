RAG-Based Resume Analyzer ⚖️
A privacy-first, 100% offline Retrieval-Augmented Generation (RAG) tool designed to help recruiters and hiring managers query and compare resumes using natural language. This application processes PDF documents locally, stores them in a vector database, and uses a lightweight Large Language Model (LLM) to provide insights without any data leaving your machine.

🚀 Key Features
1. Local PDF Ingestion: Upload and parse resumes directly through a Streamlit interface.
2. Vector Vault: Utilizes ChromaDB for persistent storage of document embeddings.
3. Semantic Search: Finds relevant candidates based on meaning rather than just keywords.
4. Privacy-Centric: Powered by TinyLlama-1.1B (GGUF); all inference happens on your CPU.
5. Vault Management: Easily view, delete, or wipe indexed documents from the sidebar.

🛠️ Tech Stack
1. Frontend: Streamlit
2. Vector DB: ChromaDB
3. LLM: TinyLlama-1.1B-Chat via ctransformers
4. Embeddings: all-MiniLM-L6-v2 (Sentence-Transformers)
5. PDF Parsing: pypdf

📥 Installation
1. Clone the repository:
   Bash
   git clone https://github.com/your-username/resume-rag-analyzer.git
   cd resume-rag-analyzer
2. Install dependencies:
   Bash
   pip install streamlit pypdf ctransformers chromadb sentence-transformers
3. Download the Model:
   Download the tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf file from Hugging Face and place it in the project root directory.

🖥️ Usage
1. Run the application:
   Bash
   streamlit run app.py
2. Upload Resumes: Use the sidebar to upload PDF resumes to the "Vault".
3. Ask Questions: Use the main chat input to ask things like:
  "Which candidates have experience with Kubernetes?"
  "Compare the Python skills of all applicants."
  "Who has worked at a FinTech company?"

⚙️ How it Works
1. Chunking: Resumes are broken into 700-character segments to fit the model's context window.
2. Embedding: Text chunks are converted into 384-dimensional vectors.
3. Retrieval: When you ask a question, the top 4 most relevant chunks are retrieved from ChromaDB.
4. Generation: The LLM receives the chunks as context and generates a deterministic response based only on the provided resumes.
