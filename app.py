import streamlit as st
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import google.generativeai as genai
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()
os.getenv("GOOGLE_API_KEY")
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))


def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            text += page.extract_text()
    return text


def get_text_chunks(text):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=200)
    chunks = text_splitter.split_text(text)
    return chunks


def get_vector_store(text_chunks):
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vector_store = FAISS.from_texts(text_chunks, embedding=embeddings)
    vector_store.save_local("faiss_index")


def get_prompt_template():
    prompt_template = """
    Answer the question as detailed as possible from the provided context, make sure to provide all the details, if the answer is not in
    provided context just say, "answer is not available in the context", don't provide the wrong answer.

    You will also be given the recent conversation history. Use it ONLY to resolve references like
    "it", "that", "the second one", or follow-up questions that depend on what was discussed before.
    Do not let history override the actual document context.

    Conversation History:\n {history}\n

    Context:\n {context}\n

    Question: \n{question}\n

    Answer:
    """
    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["history", "context", "question"]
    )
    return prompt


def format_history(chat_history, max_turns=4):
    """Turn the last few Q&A pairs into a plain-text block for the prompt."""
    if not chat_history:
        return "No previous conversation."

    recent = chat_history[-max_turns:]
    lines = []
    for turn in recent:
        lines.append(f"Q: {turn['question']}\nA: {turn['answer']}")
    return "\n\n".join(lines)


def user_input(user_question):
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

    new_db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
    docs = new_db.similarity_search(user_question, k=4)
    context_text = "\n\n".join([doc.page_content for doc in docs])

    history_text = format_history(st.session_state.chat_history)

    prompt = get_prompt_template()
    final_prompt = prompt.format(
        history=history_text,
        context=context_text,
        question=user_question
    )

    model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=0.3)

    # ---- Streaming output ----
    st.markdown('<span class="answer-tag">Answer</span>', unsafe_allow_html=True)
    placeholder = st.empty()
    streamed_text = ""

    for chunk in model.stream(final_prompt):
        streamed_text += chunk.content
        placeholder.markdown(
            f'<div class="answer-card">{streamed_text}▌</div>',
            unsafe_allow_html=True
        )

    # final render without the cursor character once streaming finishes
    placeholder.markdown(
        f'<div class="answer-card">{streamed_text}</div>',
        unsafe_allow_html=True
    )

    # Save this turn into session history for future follow-up questions
    st.session_state.chat_history.append({
        "question": user_question,
        "answer": streamed_text
    })


def inject_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;500;600;700&family=Inter:wght@400;500;600&display=swap');

    :root {
        --bg-deep: #0b1220;
        --bg-panel: #111a2c;
        --bg-panel-light: #16213a;
        --border: #223150;
        --text-primary: #eef2f8;
        --text-muted: #8c9bb5;
        --accent: #2dd4bf;
        --accent-soft: rgba(45, 212, 191, 0.12);
        --accent-deep: #14534d;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: linear-gradient(180deg, var(--bg-deep) 0%, #0d1626 100%);
        color: var(--text-primary);
    }

    /* Hide default Streamlit chrome that clashes with custom header */
    header[data-testid="stHeader"] { background: transparent; }

    /* ---------- Hero header ---------- */
    .app-header {
        display: flex;
        align-items: center;
        gap: 14px;
        padding: 28px 0 10px 0;
        border-bottom: 1px solid var(--border);
        margin-bottom: 28px;
    }

    .app-badge {
        width: 44px;
        height: 44px;
        border-radius: 10px;
        background: var(--accent-soft);
        border: 1px solid var(--accent);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 20px;
        flex-shrink: 0;
    }

    .app-title {
        font-family: 'Sora', sans-serif;
        font-size: 1.7rem;
        font-weight: 700;
        color: var(--text-primary);
        margin: 0;
        line-height: 1.1;
    }

    .app-subtitle {
        font-size: 0.88rem;
        color: var(--text-muted);
        margin-top: 2px;
    }

    /* ---------- Sidebar ---------- */
    section[data-testid="stSidebar"] {
        background: var(--bg-panel);
        border-right: 1px solid var(--border);
    }

    section[data-testid="stSidebar"] .block-container {
        padding-top: 2rem;
    }

    .sidebar-eyebrow {
        font-family: 'Sora', sans-serif;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 1.6px;
        text-transform: uppercase;
        color: var(--accent);
        margin-bottom: 4px;
    }

    .sidebar-heading {
        font-family: 'Sora', sans-serif;
        font-size: 1.15rem;
        font-weight: 600;
        color: var(--text-primary);
        margin-bottom: 18px;
    }

    .sidebar-hint {
        font-size: 0.8rem;
        color: var(--text-muted);
        line-height: 1.5;
        margin-bottom: 20px;
    }

    div[data-testid="stFileUploaderDropzone"] {
        background: var(--bg-panel-light) !important;
        border: 1.5px dashed var(--border) !important;
        border-radius: 8px !important;
    }

    div[data-testid="stFileUploaderDropzone"]:hover {
        border-color: var(--accent) !important;
    }

    /* ---------- Buttons ---------- */
    .stButton > button {
        background: var(--accent) !important;
        color: #06201d !important;
        border: none !important;
        border-radius: 7px !important;
        font-family: 'Sora', sans-serif !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
        padding: 0.6rem 1.4rem !important;
        width: 100%;
        transition: all 0.15s ease;
        box-shadow: 0 2px 12px rgba(45, 212, 191, 0.18);
    }

    .stButton > button:hover {
        background: #4eebd6 !important;
        box-shadow: 0 4px 18px rgba(45, 212, 191, 0.32);
        transform: translateY(-1px);
    }

    .stButton > button:active {
        transform: translateY(0px);
    }

    /* ---------- Question input ---------- */
    .stTextInput input {
        background: var(--bg-panel-light) !important;
        color: var(--text-primary) !important;
        border: 1.5px solid var(--border) !important;
        border-radius: 8px !important;
        padding: 0.85rem 1rem !important;
        font-size: 0.96rem !important;
    }

    .stTextInput input:focus {
        border-color: var(--accent) !important;
        box-shadow: 0 0 0 3px var(--accent-soft) !important;
    }

    .stTextInput input::placeholder {
        color: var(--text-muted) !important;
    }

    /* ---------- Answer card ---------- */
    .answer-card {
        background: var(--bg-panel);
        border: 1px solid var(--border);
        border-left: 3px solid var(--accent);
        border-radius: 10px;
        padding: 22px 24px;
        margin-top: 18px;
        line-height: 1.7;
        font-size: 0.97rem;
        color: var(--text-primary);
        animation: fadeIn 0.4s ease;
    }

    .answer-tag {
        display: block;
        font-family: 'Sora', sans-serif;
        font-size: 0.7rem;
        font-weight: 600;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        color: var(--accent);
        margin-bottom: 10px;
    }

    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(6px); }
        to { opacity: 1; transform: translateY(0); }
    }

    /* ---------- Success / status ---------- */
    div[data-testid="stAlertContainer"] {
        background: var(--accent-soft) !important;
        border: 1px solid var(--accent-deep) !important;
        border-radius: 8px !important;
        color: var(--text-primary) !important;
    }

    /* ---------- Spinner text ---------- */
    .stSpinner > div {
        border-top-color: var(--accent) !important;
    }

    /* ---------- Scrollbar ---------- */
    ::-webkit-scrollbar { width: 8px; }
    ::-webkit-scrollbar-track { background: var(--bg-deep); }
    ::-webkit-scrollbar-thumb { background: var(--border); border-radius: 4px; }
    ::-webkit-scrollbar-thumb:hover { background: var(--accent-deep); }

    /* ---------- Footer note ---------- */
    .footer-note {
        margin-top: 40px;
        padding-top: 16px;
        border-top: 1px solid var(--border);
        font-size: 0.76rem;
        color: var(--text-muted);
        text-align: center;
    }
    </style>
    """, unsafe_allow_html=True)


def main():
    st.set_page_config(page_title="Chat PDF", page_icon="📄", layout="wide")
    inject_css()

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    st.markdown("""
        <div class="app-header">
            <div class="app-badge">📄</div>
            <div>
                <p class="app-title">Chat with PDF</p>
                <p class="app-subtitle">Powered by Gemini · Ask questions, get answers grounded in your documents</p>
            </div>
        </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([2, 1])
    with col1:
        user_question = st.text_input(
            "",
            placeholder="Ask a question about your uploaded PDFs...",
            label_visibility="collapsed"
        )
    with col2:
        if st.button("Clear conversation"):
            st.session_state.chat_history = []
            st.rerun()

    if user_question:
        user_input(user_question)

    # ---- Render past conversation (most recent first), skipping the
    # turn we just streamed above so it isn't shown twice ----
    if len(st.session_state.chat_history) > 1:
        st.markdown(
            '<p class="sidebar-eyebrow" style="margin-top:32px;">Previous in this session</p>',
            unsafe_allow_html=True
        )
        for turn in reversed(st.session_state.chat_history[:-1]):
            st.markdown(f"**You asked:** {turn['question']}")
            st.markdown(
                f'<div class="answer-card">{turn["answer"]}</div>',
                unsafe_allow_html=True
            )
            st.markdown("<br>", unsafe_allow_html=True)

    with st.sidebar:
        st.markdown('<p class="sidebar-eyebrow">Document Library</p>', unsafe_allow_html=True)
        st.markdown('<p class="sidebar-heading">Upload &amp; Process</p>', unsafe_allow_html=True)
        st.markdown(
            '<p class="sidebar-hint">Add one or more PDFs, then index them so Gemini can search across all of them when answering.</p>',
            unsafe_allow_html=True
        )

        pdf_docs = st.file_uploader(
            "Upload PDF files",
            accept_multiple_files=True,
            label_visibility="collapsed"
        )

        if st.button("Process Documents"):
            with st.spinner("Processing..."):
                raw_text = get_pdf_text(pdf_docs)
                text_chunks = get_text_chunks(raw_text)
                get_vector_store(text_chunks)
                st.session_state.chat_history = []
                st.success("Documents indexed and ready.")

        st.markdown(
            '<div class="footer-note">Built with LangChain &amp; Google Gemini</div>',
            unsafe_allow_html=True
        )


if __name__ == "__main__":
    main()