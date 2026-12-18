"""Streamlit front end for Conditional_RAG.py (LangGraph college assistant).

Conditional_RAG.py is NOT modified. It ends with a blocking CLI loop (input()),
so this app loads only the part of the file above the "step 6" marker (the
RAG setup, State, nodes and compiled graph) and reuses `app` from there.
Run from the folder that contains Conditional_RAG.py and the data/ folder:

    streamlit run app.py
"""
from pathlib import Path

import streamlit as st

BACKEND_FILE = Path(__file__).parent / "Conditional_RAG.py"
CLI_MARKER = "#step 6 - Run the code"

PROGRAMMES = {"BCA": "💻", "BBA": "📊", "B.Com (H)": "🧾"}
ROUTE_META = {
    "academic": ("📚 Academics Handbook", "#6366f1"),
    "fee": ("💳 Fee Structure", "#10b981"),
    "general": ("💬 General Chat", "#f59e0b"),
}
SUGGESTIONS = [
    "What is the minimum attendance required?",
    "How is the grading system structured?",
    "What are the late fee charges?",
    "Are there any scholarships available?",
]

st.set_page_config(page_title="College Assistant", page_icon="🎓", layout="centered")

st.markdown(
    """
    <style>
    #MainMenu, footer {visibility: hidden;}
    .block-container {padding-top: 1.5rem; max-width: 820px;}
    .hero {
        padding: 1.6rem 1.8rem; border-radius: 18px; color: #fff; margin-bottom: 1rem;
        background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 55%, #db2777 100%);
        box-shadow: 0 10px 30px rgba(79,70,229,.25);
    }
    .hero h1 {margin: 0; font-size: 1.9rem; color: #fff;}
    .hero p {margin: .3rem 0 0; opacity: .9;}
    .badge {
        display: inline-block; padding: 2px 12px; border-radius: 999px;
        font-size: .75rem; font-weight: 600; color: #fff; margin-bottom: .4rem;
    }
    .chip-note {color: #94a3b8; font-size: .85rem; margin: .2rem 0 .4rem;}
    div[data-testid="stChatMessage"] {border-radius: 14px; padding: .6rem .8rem;}
    section[data-testid="stSidebar"] {border-right: 1px solid rgba(148,163,184,.25);}
    .stButton > button {border-radius: 12px; text-align: left;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Indexing college documents (first run only)...")
def load_graph():
    """Exec the backend up to the CLI section and return the compiled graph."""
    source = BACKEND_FILE.read_text(encoding="utf-8")
    cut = source.find(CLI_MARKER)
    if cut == -1:
        raise RuntimeError(
            f'Marker "{CLI_MARKER}" not found in {BACKEND_FILE.name}; '
            "cannot separate the graph from the CLI loop."
        )
    namespace = {"__name__": "conditional_rag_backend", "__file__": str(BACKEND_FILE)}
    exec(compile(source[:cut], str(BACKEND_FILE), "exec"), namespace)
    return namespace["app"]


def badge(route: str) -> str:
    label, color = ROUTE_META.get(route, ROUTE_META["general"])
    return f'<span class="badge" style="background:{color}">{label}</span>'


# ---------- session state ----------
if "programme" not in st.session_state:
    st.session_state.programme = None
if "history" not in st.session_state:
    st.session_state.history = []  # {"role", "content", "route", "context"}
if "pending" not in st.session_state:
    st.session_state.pending = None

# ---------- sidebar ----------
with st.sidebar:
    st.markdown("### 🎓 College Assistant")
    st.caption("Powered by LangGraph · FAISS · Groq")
    st.divider()

    options = list(PROGRAMMES)
    current = st.session_state.programme
    selected = st.radio(
        "Your programme",
        options,
        index=options.index(current) if current in options else None,
        format_func=lambda p: f"{PROGRAMMES[p]}  {p}",
    )
    if selected and selected != current:
        st.session_state.programme = selected
        st.session_state.history = []
        st.rerun()

    st.divider()
    show_sources = st.toggle("Show retrieved sources", value=False)
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.history = []
        st.rerun()

    st.divider()
    st.caption("Routing")
    for route in ROUTE_META:
        st.markdown(badge(route), unsafe_allow_html=True)

# ---------- header ----------
st.markdown(
    """
    <div class="hero">
      <h1>🎓 College Assistant</h1>
      <p>Ask about academics, attendance, exams and fees — answers come from the official documents.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------- programme gate ----------
if not st.session_state.programme:
    st.info("👈 Choose your programme in the sidebar to get started.")
    st.stop()

# ---------- load backend ----------
try:
    graph = load_graph()
except Exception as exc:  # surface setup problems clearly
    st.error("Could not load the backend graph.")
    st.exception(exc)
    st.stop()

programme = st.session_state.programme

# ---------- history ----------
if not st.session_state.history:
    with st.chat_message("assistant", avatar="🎓"):
        st.markdown(
            f"Hi! I'm set up for **{PROGRAMMES[programme]} {programme}**. "
            "Ask me anything about academics or fees."
        )
    st.markdown('<div class="chip-note">Try one of these:</div>', unsafe_allow_html=True)
    cols = st.columns(2)
    for i, text in enumerate(SUGGESTIONS):
        if cols[i % 2].button(text, key=f"sug_{i}", use_container_width=True):
            st.session_state.pending = text
            st.rerun()

for msg in st.session_state.history:
    avatar = "🧑‍🎓" if msg["role"] == "user" else "🎓"
    with st.chat_message(msg["role"], avatar=avatar):
        if msg["role"] == "assistant" and msg.get("route"):
            st.markdown(badge(msg["route"]), unsafe_allow_html=True)
        st.markdown(msg["content"])
        if show_sources and msg.get("context") not in (None, "", "NO_RETRIEVAL_NEEDED"):
            with st.expander("📄 Retrieved context"):
                st.text(msg["context"])

# ---------- input ----------
typed = st.chat_input(f"Ask a question as a {programme} student...")
query = st.session_state.pending or typed
st.session_state.pending = None

if query:
    st.session_state.history.append({"role": "user", "content": query})
    with st.chat_message("user", avatar="🧑‍🎓"):
        st.markdown(query)

    with st.chat_message("assistant", avatar="🎓"):
        try:
            with st.spinner("Classifying your question and searching documents..."):
                # Same invocation shape as the CLI loop in Conditional_RAG.py
                result = graph.invoke(
                    {"programme": programme, "messages": [("human", query)]}
                )
            answer = result["messages"][-1].content
            route = result.get("query_type", "general")
            context = result.get("retrieved_context") or result.get("retrived_context")
            st.markdown(badge(route), unsafe_allow_html=True)
            st.markdown(answer)
            if show_sources and context not in (None, "", "NO_RETRIEVAL_NEEDED"):
                with st.expander("📄 Retrieved context"):
                    st.text(context)
            st.session_state.history.append(
                {"role": "assistant", "content": answer, "route": route, "context": context}
            )
        except Exception as exc:
            st.error("Something went wrong while generating the answer.")
            st.exception(exc)
