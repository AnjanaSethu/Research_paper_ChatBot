# Research Paper Chatbot (RAG-based)

This project is a **research paper question–answering chatbot** built using **Retrieval-Augmented Generation (RAG)**.  
The chatbot answers user questions **strictly based on the content of a single research paper PDF**, without hallucinating external information.

The system was developed as part of my applied AI learning, using locally available computational resources.

---

## 📄 Research Paper Used

**Title:**  
*On the higher-order smallest ring-star network of Chialvo neurons under diffusive couplings*

This paper was part of my **final semester research work during my Master’s degree**, and the chatbot is designed to help users explore its concepts interactively.

---

## 🚀 What This Project Does

- Allows users to ask questions about the research paper
- Retrieves relevant sections from the PDF
- Generates clear, academic-style answers based only on the paper
- Displays answers in a clean chat-style interface
- Responds politely to greetings (e.g., “Hi”, “Hello”)

---

## 🛠️ Technologies Used

- **Streamlit** – Web interface
- **LangChain** – RAG pipeline
- **FAISS** – Vector database for semantic search
- **HuggingFace Transformers**
  - `google/flan-t5-base` (LLM)
  - `sentence-transformers/all-mpnet-base-v2` (Embeddings)
- **PyMuPDF (fitz)** – PDF text extraction

---

## 🧠 Model Choice & Limitations

Due to **local system constraints (CPU-based execution)**, the project uses:

- **FLAN-T5 Base** instead of Large models

### This introduces some limitations:
- Answers may be shorter and less detailed
- Complex mathematical explanations may be simplified
- Some abstract concepts may return partial or conservative responses
- The model may occasionally say information is “not explicitly stated” even when it is indirectly discussed

These limitations are **intentional design trade-offs** to ensure:
- Faster response time
- Stable execution on personal systems
- Reproducibility without high-end GPUs

---


