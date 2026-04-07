import streamlit as st
import requests

API_URL = "http://localhost:8000"

st.set_page_config(
    page_title="PDF RAG Chatbot",
    page_icon="📄",
    layout="wide"
)

# ── Styles ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0f1117; }
    .stChatMessage { border-radius: 12px; padding: 8px; }
    .source-tag {
        background: #1e2130;
        border-left: 3px solid #4f8ef7;
        padding: 6px 12px;
        border-radius: 4px;
        font-size: 0.8em;
        color: #8ab4f8;
        margin-top: 6px;
    }
    .status-ok  { color: #3ddc84; font-weight: bold; }
    .status-err { color: #ff6b6b; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

# ── Header ───────────────────────────────────────────────────────────────────
st.title("📄 PDF RAG Chatbot")
st.caption("Powered by Gemini 1.5 Flash · ChromaDB · LangChain")

# ── Backend health check ─────────────────────────────────────────────────────
def check_backend() -> bool:
    try:
        r = requests.get(f"{API_URL}/health", timeout=3)
        return r.status_code == 200 and r.json().get("rag_ready", False)
    except Exception:
        return False

backend_ok = check_backend()
if backend_ok:
    st.sidebar.markdown('<span class="status-ok">🟢 Backend connected</span>', unsafe_allow_html=True)
else:
    st.sidebar.markdown('<span class="status-err">🔴 Backend offline</span>', unsafe_allow_html=True)
    st.error("⚠️ Cannot reach the FastAPI backend on port 8000. Make sure it is running.", icon="🔴")

# ── Session state ────────────────────────────────────────────────────────────
if "chat" not in st.session_state:
    st.session_state.chat = []

# ── Sidebar: Upload PDFs ─────────────────────────────────────────────────────
with st.sidebar:
    st.header("📂 Upload Documents")
    uploaded_files = st.file_uploader(
        "Select one or more PDFs",
        type="pdf",
        accept_multiple_files=True
    )

    if st.button("⚙️ Process PDFs", disabled=not uploaded_files or not backend_ok):
        with st.spinner("Uploading and indexing…"):
            try:
                res = requests.post(
                    f"{API_URL}/upload/",
                    files=[("files", (f.name, f, "application/pdf")) for f in uploaded_files],
                    timeout=120
                )
                if res.status_code == 200:
                    st.success(res.json()["message"])
                else:
                    detail = res.json().get("detail", res.text)
                    st.error(f"Upload failed: {detail}")
            except requests.exceptions.ConnectionError:
                st.error("Cannot connect to backend. Is it running?")
            except Exception as e:
                st.error(f"Unexpected error: {e}")

    if st.button("🗑️ Clear Chat"):
        st.session_state.chat = []
        st.rerun()

# ── Chat area ────────────────────────────────────────────────────────────────
for role, msg, sources in st.session_state.chat:
    with st.chat_message(role):
        st.write(msg)
        if sources:
            src_text = " · ".join(sources)
            st.markdown(f'<div class="source-tag">📄 {src_text}</div>', unsafe_allow_html=True)

# ── Input ────────────────────────────────────────────────────────────────────
query = st.chat_input("Ask something about your PDFs…", disabled=not backend_ok)

if query:
    st.session_state.chat.append(("user", query, []))
    with st.chat_message("user"):
        st.write(query)

    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            try:
                res = requests.get(
                    f"{API_URL}/ask/",
                    params={"question": query},
                    timeout=60
                )
                if res.status_code == 200:
                    data = res.json()
                    answer = data.get("answer", "No answer returned.")
                    sources = data.get("sources", [])
                else:
                    detail = res.json().get("detail", res.text) if res.content else "Empty response from server."
                    answer = f"❌ Error {res.status_code}: {detail}"
                    sources = []
            except requests.exceptions.ConnectionError:
                answer = "❌ Cannot connect to backend. Is it running?"
                sources = []
            except Exception as e:
                answer = f"❌ Unexpected error: {e}"
                sources = []

        st.write(answer)
        if sources:
            src_text = " · ".join(sources)
            st.markdown(f'<div class="source-tag">📄 {src_text}</div>', unsafe_allow_html=True)

    st.session_state.chat.append(("assistant", answer, sources))