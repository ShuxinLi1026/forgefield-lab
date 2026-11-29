"""Gradio upload, retrieval, and agent workflows for IDOCA."""

import logging
from dataclasses import dataclass, field
from pathlib import Path

import gradio as gr
from langchain_core.documents import Document
from PIL import Image

from .agent import DocumentAgent
from .documents import DOCUMENT_EXTENSIONS, IMAGE_EXTENSIONS, DocumentProcessor
from .rag import DEFAULT_CHAT_MODEL, DEFAULT_EMBEDDING, DocumentRAG, VectorSettings, format_answer, model_choices

logger = logging.getLogger(__name__)


@dataclass
class Session:
    processed_paths: set[str] = field(default_factory=set)
    pending_chunks: list[Document] = field(default_factory=list)
    indexed_chunks: list[Document] = field(default_factory=list)
    rag: DocumentRAG | None = None
    agent: DocumentAgent | None = None


def process_uploads(files, session: Session, processor: DocumentProcessor):
    rows = []
    pending = []
    last_image, last_description = None, None
    for filename in files or []:
        path = Path(filename)
        extension = path.suffix.lower()
        kind = "Img" if extension in IMAGE_EXTENSIONS else "Doc"
        if str(path) in session.processed_paths:
            rows.append([path.name, "N/A", "⏭️", "Already processed in this session"])
            continue
        try:
            if extension in DOCUMENT_EXTENSIONS:
                chunks = processor.process_document(path)
                pending.extend(chunks)
                details = f"{len(chunks)} chunks"
            elif extension in IMAGE_EXTENSIONS:
                description = processor.process_image(path)
                pending.append(description)
                details = "Description OK"
                try:
                    with Image.open(path) as image:
                        last_image = image.copy()
                    last_description = description.page_content
                except (OSError, ValueError) as error:
                    details += f". Preview unavailable: {error}"
            else:
                rows.append([path.name, extension, "⚠️", "Unsupported file type"])
                continue
            session.processed_paths.add(str(path))
            rows.append([path.name, kind, "✅", details])
        except Exception as error:
            logger.exception("Could not process %s", path.name)
            rows.append([path.name, kind, "❌", str(error)])

    # The original hands off the latest batch when Initialize is clicked.
    session.pending_chunks = pending
    if not files:
        status = "No files selected for processing."
    elif pending:
        status = f"{len(pending)} new doc(s)/chunk(s) processed. Ready for initialization."
    else:
        status = "No new files processed. See the file log."
    return status, rows, last_image, last_description, session


def initialize(embedding: str, model: str, settings: VectorSettings, session: Session) -> str:
    session.indexed_chunks.extend(session.pending_chunks)
    session.pending_chunks = []
    if not session.indexed_chunks:
        return "❌ No documents available. Process files first."

    session.rag = None
    session.agent = None
    try:
        rag = DocumentRAG(embedding, model, settings)
        rag.build(session.indexed_chunks)
    except Exception as error:
        logger.exception("Could not initialize %s", settings.backend)
        return f"❌ {settings.backend.upper()} initialization failed: {error}"
    session.rag = rag

    status = f"✅ {settings.backend.upper()}: {len(session.indexed_chunks)} indexed chunks. Simple RAG ready."
    try:
        session.agent = DocumentAgent(rag)
    except Exception as error:
        logger.exception("Could not start the document agent")
        return f"{status}\n❌ Agent initialization failed: {error}"
    return f"{status}\n✅ Agentic RAG ready."


def chat(question: str, history: list[dict], session: Session, use_agent: bool = False):
    history = list(history or [])
    if not question.strip():
        yield history + [{"role": "assistant", "content": "Enter a question."}]
        return

    history.append({"role": "user", "content": question})
    yield history + [{"role": "assistant", "content": "Thinking…"}]
    if use_agent:
        if session.agent is None:
            yield history + [{"role": "assistant", "content": "⚠️ Agent system not ready."}]
            return
        events = []
        for event in session.agent.stream(question):
            events.append(event)
            yield history + events
        if not events:
            yield history + [{"role": "assistant", "content": "Agent produced no answer."}]
        return

    response = (format_answer(session.rag.query(question)) if session.rag is not None
                else "⚠️ RAG system not initialized.")
    yield history + [{"role": "assistant", "content": response}]


def create_interface(device: str = "auto") -> gr.Blocks:
    processor = DocumentProcessor(device=device)
    embedding_models, chat_models = model_choices()
    theme = gr.themes.Soft(primary_hue="teal", secondary_hue="slate")
    with gr.Blocks(title="Industrial Documents Analysis Agent", theme=theme) as demo:
        session = gr.State(Session())
        gr.Markdown("# Industrial Documents Analysis Agent")
        with gr.Tabs():
            with gr.Tab("Upload & Initialize Data"), gr.Row():
                with gr.Column(scale=1, min_width=330):
                    files = gr.File(
                        label="Select documents and images", file_count="multiple", type="filepath",
                        file_types=[*DOCUMENT_EXTENSIONS, *IMAGE_EXTENSIONS],
                    )
                    with gr.Row():
                        embedding = gr.Dropdown(embedding_models, value=DEFAULT_EMBEDDING, label="Embedding model")
                        model = gr.Dropdown(chat_models, value=DEFAULT_CHAT_MODEL, label="Question-answering model")
                    backend = gr.Dropdown(["chroma", "faiss", "milvus"], value="chroma", label="Vector database")
                    with gr.Tabs() as vector_options:
                        with gr.Tab("Chroma", id="chroma"):
                            chroma_dir = gr.Textbox("./chroma_db", label="Persistence directory",
                                                    info="Leave blank for an in-memory index.")
                        with gr.Tab("FAISS", id="faiss"):
                            faiss_dir = gr.Textbox("./faiss_indexes", label="Save directory")
                            faiss_index = gr.Textbox("industrial_data", label="Index name")
                        with gr.Tab("Milvus", id="milvus"):
                            with gr.Row():
                                milvus_host = gr.Textbox("localhost", label="Host")
                                milvus_port = gr.Textbox("19530", label="Port")
                            milvus_collection = gr.Textbox("industrial_docs", label="Collection name")
                            milvus_drop = gr.Checkbox(value=False, label="Drop existing collection")
                    with gr.Row():
                        process_button = gr.Button("Process New Files")
                        init_button = gr.Button("Initialize / Re-initialize", variant="primary")
                    clear_button = gr.Button("Clear Session", variant="stop")
                    status = gr.Textbox(label="System Status", lines=2, interactive=False)

                with gr.Column(scale=2):
                    table = gr.Dataframe(
                        headers=["File", "Type", "Status", "Details"], datatype="str", interactive=False,
                        label="File Processing Log · Last Batch",
                    )
                    with gr.Row():
                        preview = gr.Image(label="Last Image", type="pil", height=220, interactive=False)
                        description = gr.Textbox(label="Image Description", lines=8, interactive=False)

            with gr.Tab("Simple RAG"):
                simple_history = gr.Chatbot(label="Document question and answer", type="messages", height=480,
                                            show_copy_button=True)
                with gr.Row():
                    simple_question = gr.Textbox(label="Question", lines=2, scale=4)
                    simple_ask = gr.Button("Ask", variant="primary", scale=1)
                gr.Examples([
                    "What is the maximum operational temperature for the electric arc furnace?",
                    "List the personal protective equipment required in the furnace area.",
                    "What are the chemical composition requirements for High Carbon Ferromanganese?",
                    "Summarize the emergency procedures for a chemical spill, including contact numbers.",
                ], simple_question)

            with gr.Tab("Agentic RAG"):
                agent_history = gr.Chatbot(label="Question, tools, and answer", type="messages", height=480,
                                           show_copy_button=True)
                with gr.Row():
                    agent_question = gr.Textbox(label="Question", lines=2, scale=4)
                    agent_ask = gr.Button("Ask Agent", variant="primary", scale=1)
                gr.Examples([
                    "Convert the documented EAF temperature limit to Fahrenheit. Is it typical for manganese alloy production?",
                    "If cooling water reaches 38°C, is it within the stated limits, and what action does the SOP require?",
                    "What backup pump problems and repairs appear in the maintenance logs?",
                    "Compare the gas cleaning system diagram against the pressure and emissions limits in the safety manual.",
                ], agent_question)
                gr.Markdown("Available tools · Knowledge base, simulated general search, and numerical analysis.")

        def process(files, session):
            return process_uploads(files, session, processor)

        def initialize_from_ui(embedding, model, backend, chroma_dir, faiss_dir, faiss_index,
                               host, port, collection, drop, session):
            settings = VectorSettings(backend, chroma_dir, faiss_dir, faiss_index, host, port, collection, drop)
            return initialize(embedding, model, settings, session), session

        def clear():
            return "All data and session state cleared.", [], None, None, [], [], None, Session()

        def ask_agent(question, history, session):
            yield from chat(question, history, session, use_agent=True)

        backend.change(lambda selected: gr.Tabs(selected=selected), backend, vector_options, api_name=False)
        process_button.click(process, [files, session], [status, table, preview, description, session],
                             api_name="process_files")
        init_button.click(initialize_from_ui, [
            embedding, model, backend, chroma_dir, faiss_dir, faiss_index,
            milvus_host, milvus_port, milvus_collection, milvus_drop, session,
        ], [status, session], api_name="initialize")
        clear_button.click(clear, None, [
            status, table, preview, description, simple_history, agent_history, files, session,
        ], api_name="clear_session")
        for submit, button, question, history, callback, api in (
            (simple_question.submit, simple_ask, simple_question, simple_history, chat, "ask_document"),
            (agent_question.submit, agent_ask, agent_question, agent_history, ask_agent, "ask_agent"),
        ):
            # The button and Enter use the same chat callback and session history.
            button.click(callback, [question, history, session], history, api_name=api).then(
                lambda: "", None, question, api_name=False,
            )
            submit(callback, [question, history, session], history, api_name=False).then(
                lambda: "", None, question, api_name=False,
            )
    return demo
