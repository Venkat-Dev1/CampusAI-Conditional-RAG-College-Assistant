# Conditional RAG College Assistant (LangGraph)

A **Conditional Retrieval-Augmented Generation (RAG)** college assistant built with **LangGraph**, **LangChain**, **Groq**, **Ollama**, and **FAISS**. It classifies incoming student queries into `academic`, `fee`, or `general` categories and dynamically routes each query to the appropriate knowledge base (or skips retrieval altogether for casual/general questions), personalizing responses for **BCA**, **BBA**, and **B.Com (H)** students.

The project includes:
- **`Conditional_RAG.py`**: The core LangGraph workflow, RAG pipeline, and interactive CLI interface.
- **`app.py`**: A Streamlit web UI that reuses the compiled LangGraph `app` from `Conditional_RAG.py`.

---

## Architecture Diagram

```mermaid
flowchart TD
    User["User (CLI or Streamlit UI)"] -->|"Query + Programme"| Start(("START"))
    Start --> Classifier["classifier_node<br/>(ChatGroq: openai/gpt-oss-20b)"]
    Classifier -->|"query_type"| Router{"route_query<br/>(Conditional Edge)"}

    Router -->|"academic"| AcademicRAG["academic_rag_node<br/>(FAISS Retriever)"]
    Router -->|"fee"| FeeRAG["fee_rag_node<br/>(FAISS Retriever)"]
    Router -->|"general"| GeneralNode["general_node<br/>(No Retrieval)"]

    AcademicPDF[("data/academics_handbook.pdf")] -.->|"PyPDFLoader +<br/>RecursiveCharacterTextSplitter +<br/>OllamaEmbeddings"| AcademicRAG
    FeePDF[("data/fee_structure.pdf")] -.->|"PyPDFLoader +<br/>RecursiveCharacterTextSplitter +<br/>OllamaEmbeddings"| FeeRAG

    AcademicRAG -->|"retrieved_context"| Response["response_node<br/>(ChatGroq: openai/gpt-oss-20b)"]
    FeeRAG -->|"retrieved_context"| Response
    GeneralNode -->|"NO_RETRIEVAL_NEEDED"| Response

    Response -->|"Final AI Answer"| End(("END"))
    End --> User
```

### Architecture Explanation
1. **Document Ingestion & Indexing (Startup)**:
   - Two PDFs (`data/academics_handbook.pdf` and `data/fee_structure.pdf`) are loaded, split into overlapping text chunks, embedded locally using Ollama's `nomic-embed-text` model, and stored in separate in-memory **FAISS** vector stores.
2. **StateGraph Orchestration**:
   - A shared `State` dictionary tracks `programme`, `messages`, `query_type`, and `retrieved_context` across all nodes.
3. **Classification & Conditional Routing**:
   - `classifier_node` uses `ChatGroq` to label the user's latest message as `academic`, `fee`, or `general`.
   - `route_query` inspects `state["query_type"]` and directs execution to one of three branches: `academic_rag`, `fee_rag`, or `general`.
4. **Context-Aware Response Generation**:
   - `response_node` combines the student's `programme` (e.g., `BCA`, `BBA`, `B.Com (H)`), the retrieved document context (if any), and the user query to generate a tailored answer via `ChatGroq`.

---

## Data Flow Diagram

```mermaid
sequenceDiagram
    actor Student
    participant UI as CLI / Streamlit (app.py)
    participant Graph as LangGraph (StateGraph)
    participant LLM as ChatGroq (openai/gpt-oss-20b)
    participant Vec as FAISS + OllamaEmbeddings

    Student->>UI: Select programme & enter query
    UI->>Graph: app.invoke({programme, messages})
    Graph->>LLM: classifier_node(last_message)
    LLM-->>Graph: "academic" | "fee" | "general"

    alt query_type == "academic"
        Graph->>Vec: academic_retriever.invoke(query)
        Vec-->>Graph: Top-4 chunks from academics_handbook.pdf
    else query_type == "fee"
        Graph->>Vec: fee_structure_retriever.invoke(query)
        Vec-->>Graph: Top-4 chunks from fee_structure.pdf
    else query_type == "general"
        Graph->>Graph: general_node -> "NO_RETRIEVAL_NEEDED"
    end

    Graph->>LLM: response_node(programme, context, query)
    LLM-->>Graph: Personalized answer
    Graph-->>UI: Updated State (messages[-1])
    UI-->>Student: Display Assistant response
```

### Data Flow Summary
1. **Input**: The user provides their `programme` and a `messages` list containing `("human", user_query)`.
2. **Classification**: `classifier_node` extracts `state['messages'][-1].content`, sends a classification prompt to `ChatGroq`, and writes `query_type` into `State`.
3. **Routing**: `route_query` reads `query_type` and returns `"academic_rag"`, `"fee_rag"`, or `"general"`.
4. **Retrieval / Bypass**:
   - `academic_rag_node` or `fee_rag_node` queries its respective FAISS retriever (`k=4`) and joins the 4 chunks into `retrieved_context`.
   - `general_node` sets `retrieved_context` to `"NO_RETRIEVAL_NEEDED"`.
5. **Generation**: `response_node` builds either a general-knowledge prompt or a context-grounded prompt (highlighting details relevant to `programme`), invokes `ChatGroq`, and appends `("ai", response.content.strip())` to `messages`.

---

## Libraries Used & Why

Every library imported in `Conditional_RAG.py` serves a specific role in the pipeline:

| Library / Symbol | Purpose in `Conditional_RAG.py` |
| :--- | :--- |
| `os` | Standard library module imported for environment/OS-level operations. |
| `typing.TypedDict`, `typing.Annotated` | `TypedDict` defines the strongly-typed `State` schema for LangGraph. `Annotated` attaches metadata (`add_messages`) to `messages` so LangGraph knows how to merge updates. |
| `langgraph.graph.message.add_messages` | A built-in reducer function that appends new messages to the existing `messages` list instead of overwriting it. |
| `langgraph.graph` (`START`, `END`, `StateGraph`, `Graph`) | Core LangGraph primitives used to construct the stateful workflow (`StateGraph(State)`), define entry/exit points (`START`, `END`), add nodes, and wire conditional/static edges. |
| `langchain_groq.ChatGroq` | Connects to Groq's ultra-fast inference API using the `openai/gpt-oss-20b` model (`temperature=0.3`) for both query classification and final response generation. |
| `langchain_community.document_loaders.PyPDFLoader` | Parses local PDF files (`academics_handbook.pdf`, `fee_structure.pdf`) into LangChain `Document` objects, page by page. |
| `langchain_text_splitter.RecursiveCharacterTextSplitter` | Splits loaded PDF pages into manageable chunks (`chunk_size=1000`, `chunk_overlap=100`) while preserving semantic boundaries (paragraphs/sentences) so embeddings and retrieval stay accurate. |
| `langchain_ollama.OllamaEmbeddings` | Generates local vector embeddings using Ollama's `nomic-embed-text` model, avoiding external embedding API costs and keeping document indexing local. |
| `langchain_community.vectorstores.FAISS` | Facebook AI Similarity Search—an efficient, in-memory vector database used to index document chunks and retrieve the top `k=4` most relevant chunks per query. |
| `dotenv.load_dotenv` | Loads environment variables (such as `GROQ_API_KEY`) from a `.env` file into `os.environ` at startup. |

---

## Code Walkthrough (`Conditional_RAG.py`)

1. **Environment & Embeddings Setup (Lines 1–16)**:
   - Loads `.env` via `load_dotenv()` and initializes `OllamaEmbeddings(model="nomic-embed-text")`.
2. **Retriever Builder (Lines 18–29)**:
   - `build_retriever(pdf_path)` loads a PDF with `PyPDFLoader`, splits it with `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)`, indexes it in `FAISS`, and returns a retriever configured for `k=4`.
   - Instantiates `academic_retriever` (`data/academics_handbook.pdf`) and `fee_structure_retriever` (`data/fee_structure.pdf`).
3. **LLM Initialization (Lines 31–34)**:
   - Initializes `ChatGroq(model="openai/gpt-oss-20b", temperature=0.3)`.
4. **State Definition (Lines 38–42)**:
   - `State` holds `programme`, `messages` (with `add_messages` reducer), `query_type`, and `retrived_context`.
5. **Graph Nodes (Lines 45–118)**:
   - `classifier_node`: Prompts `llm` to classify the latest message as `academic`, `fee`, or `general`, normalizing the output into `{"query_type": category}`.
   - `academic_rag_node` & `fee_rag_node`: Invoke their respective retrievers with the latest user message and return `{"retrieved_context": context}`.
   - `general_node`: Returns `{"retrieved_context": "NO_RETRIEVAL_NEEDED"}`.
   - `response_node`: Uses `programme` and `retrieved_context` to construct the final prompt, calls `llm.invoke(prompt)`, and returns `{"messages": [("ai", response.content.strip())]}`.
6. **Router & Graph Compilation (Lines 123–156)**:
   - `route_query(state)` maps `query_type` to `"academic_rag"`, `"fee_rag"`, or `"general"`.
   - `StateGraph(State)` wires `START -> classifier -> (conditional) -> [academic_rag | fee_rag | general] -> response -> END`, then compiles into `app`.
7. **CLI Loop (Lines 159–188)**:
   - Prompts the user to select `1. BCA`, `2. BBA`, or `3. B.com (H)`, then runs an interactive `while True` loop invoking `app.invoke(...)` until the user types `exit` or `quit`.

---

## Setup & Usage

### Prerequisites
1. **Python 3.10+**
2. **Ollama** installed and running locally with the `nomic-embed-text` model pulled:
   ```bash
   ollama pull nomic-embed-text
   ```
3. **Groq API Key** (get one from [console.groq.com](https://console.groq.com/)).
4. **PDF Data Files** placed in a `data/` directory inside `Conditional_workFlow_LangGraph/`:
   - `data/academics_handbook.pdf`
   - `data/fee_structure.pdf`

### Installation
```bash
pip install -r requirements.txt
```

Copy `.env_example` to `.env` and add your Groq API key:
```bash
cp .env_example .env
```

### Running the Application
- **CLI Mode**:
  ```bash
  python Conditional_RAG.py
  ```
- **Streamlit Web UI**:
  ```bash
  streamlit run app.py
  ```
