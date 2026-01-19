import os
import re
import fitz
import streamlit as st

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import HuggingFacePipeline
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

# --------------------------------------------------
# Page config
# --------------------------------------------------
st.set_page_config(
    page_title="Research Paper Chatbot",
    page_icon="📄",
    layout="wide"
)

# --------------------------------------------------
# UI styling (BLUE + GREEN)
# --------------------------------------------------
st.markdown("""
<style>
.qa-question {
    background-color: #eef2ff;
    border-left: 5px solid #1e3a8a;
    padding: 12px 16px;
    margin-bottom: 8px;
    border-radius: 6px;
    font-weight: 500;
}

.qa-answer {
    background-color: #f0fdf4;
    border-left: 5px solid #16a34a;
    padding: 12px 16px;
    margin-bottom: 20px;
    border-radius: 6px;
}

.stApp {
    background-color: #f9fafb;
}

h1 {
    color: #0f172a;
    font-weight: 700;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# Title
# --------------------------------------------------
st.title("📄 Research Paper Question Answering System")
st.caption(
    "Based on the paper: "
    "On the higher-order smallest ring-star network of Chialvo neurons under diffusive couplings"
)

# --------------------------------------------------
# Paths
# --------------------------------------------------
PDF_PATH = "data/research_article.pdf"
VECTOR_DB_PATH = "vector_db"

# --------------------------------------------------
# Session state
# --------------------------------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# --------------------------------------------------
# Greeting handler
# --------------------------------------------------
def handle_greeting(question: str):
    greetings = ["hi", "hello", "hey", "good morning", "good afternoon", "good evening"]
    q = question.lower().strip()

    if any(q == g or q.startswith(g) for g in greetings):
        return (
            "Hello! 👋\n\n"
            "You can ask me questions about the research paper."
        )
    return None

# --------------------------------------------------
# Text cleaning
# --------------------------------------------------
def clean_text(text: str) -> str:
    text = re.sub(r"-\s*\n\s*", "", text)
    text = re.sub(r"(?<=[a-zA-Z])\d+(?:,\d+)*", "", text)
    text = re.sub(r"\[\d+(?:,\s*\d+)*\]", "", text)
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def postprocess_answer(text: str) -> str:
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())

    seen = set()
    final_sentences = []

    for s in sentences:
        s_clean = s.lower().strip()
        if len(s_clean) < 12:
            continue
        if s_clean not in seen:
            seen.add(s_clean)
            final_sentences.append(s.strip())

    final_sentences = final_sentences[:4]
    answer = " ".join(final_sentences)

    if answer and answer[-1] not in ".!?":
        answer += "."

    return answer

# --------------------------------------------------
# PDF extraction
# --------------------------------------------------
def extract_text_from_pdf(path):
    doc = fitz.open(path)
    text = ""
    for page in doc:
        text += clean_text(page.get_text()) + "\n\n"
    return text

# --------------------------------------------------
# Vector DB
# --------------------------------------------------
@st.cache_resource
def build_vector_db():
    text = extract_text_from_pdf(PDF_PATH)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=100
    )

    chunks = splitter.split_text(text)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-mpnet-base-v2"
    )

    db = FAISS.from_texts(chunks, embeddings)
    db.save_local(VECTOR_DB_PATH)
    return db

@st.cache_resource
def load_vector_db():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-mpnet-base-v2"
    )
    return FAISS.load_local(
        VECTOR_DB_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

# --------------------------------------------------
# LLM (FAST)
# --------------------------------------------------
@st.cache_resource
def load_llm():
    model_name = "google/flan-t5-base"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    pipe = pipeline(
        "text2text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=180,
        do_sample=False,
        repetition_penalty=1.1
    )

    return HuggingFacePipeline(pipeline=pipe)

# --------------------------------------------------
# Load components
# --------------------------------------------------
if not os.path.exists(VECTOR_DB_PATH):
    with st.spinner("Indexing research paper (one-time)..."):
        db = build_vector_db()
else:
    db = load_vector_db()

llm = load_llm()

# --------------------------------------------------
# Prompt
# --------------------------------------------------
prompt = ChatPromptTemplate.from_template(
"""
You are an academic assistant answering questions about a research paper.

VERY IMPORTANT RULES:
- Base your answer primarily on the provided context.
- If a concept is not explicitly defined but is clearly USED in the paper,explain it in the way it is applied in the document.
- Write a COMPLETE answer.
- DO NOT stop mid-sentence.
- DO NOT repeat sentences.
- Start the sentence in capital letter
- Ensure the final sentence is logically complete.
- If unsure, give a concise but complete explanation.
- Do NOT include references or equation numbers.
- Keep the answer concise.
- If the answer is not present, say:
  "This information is not explicitly stated in the document."

Context:
{context}

Question:
{question}

Answer:
"""
)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {
        "context": db.as_retriever(search_kwargs={"k": 3}) | format_docs,
        "question": RunnablePassthrough(),
    }
    | prompt
    | llm
)

# --------------------------------------------------
# Display chat history
# --------------------------------------------------
for msg in st.session_state.chat_history:
    st.markdown(
        f"<div class='qa-question'><b>Q:</b> {msg['q']}</div>",
        unsafe_allow_html=True
    )
    st.markdown(
        f"<div class='qa-answer'><b>Answer:</b><br>{msg['a']}</div>",
        unsafe_allow_html=True
    )

# --------------------------------------------------
# Chat input (FIXED thinking behavior)
# --------------------------------------------------
question = st.chat_input("Ask a question about the paper")

if question:
    st.markdown(
        f"<div class='qa-question'><b>Q:</b> {question}</div>",
        unsafe_allow_html=True
    )

    answer_box = st.empty()

    answer_box.markdown(
        "<div class='qa-answer'><b>Answer:</b><br>⏳ Thinking...</div>",
        unsafe_allow_html=True
    )

    greeting = handle_greeting(question)

    if greeting:
        answer = greeting
    else:
        raw = rag_chain.invoke(question)
        answer = postprocess_answer(raw)

    answer_box.markdown(
        f"<div class='qa-answer'><b>Answer:</b><br>{answer}</div>",
        unsafe_allow_html=True
    )

    st.session_state.chat_history.append({
        "q": question,
        "a": answer
    })
