"""Manual Desk catalog and answer workspaces in Gradio."""

import logging
from dataclasses import dataclass, field
from pathlib import Path

import gradio as gr
from langchain_core.documents import Document
from PIL import Image

from . import APP_NAME
from .documents import DOCUMENT_EXTENSIONS, IMAGE_EXTENSIONS, DocumentProcessor
from .guided_answers import DocumentAgent
from .manual_index import (
    DEFAULT_CHAT_MODEL, DEFAULT_EMBEDDING, DEFAULT_VECTOR_SETTINGS,
    DocumentRAG, VectorSettings, format_answer, model_choices,
)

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

    # Building the catalog consumes the most recently extracted batch.
    session.pending_chunks = pending
    if not files:
        status = "Select files to extract."
    elif pending:
        status = f"{len(pending)} new passages staged. Ready to build the manual catalog."
    else:
        status = "No new passages staged. See the extraction log."
    return status, rows, last_image, last_description, session


def initialize(embedding: str, model: str, settings: VectorSettings, session: Session) -> str:
    session.indexed_chunks.extend(session.pending_chunks)
    session.pending_chunks = []
    if not session.indexed_chunks:
        return "❌ No documents available. Extract files first."

    session.rag = None
    session.agent = None
    try:
        rag = DocumentRAG(embedding, model, settings)
        rag.build(session.indexed_chunks)
    except Exception as error:
        logger.exception("Could not build the catalog in %s", settings.backend)
        return f"❌ {settings.backend.upper()} catalog build failed: {error}"
    session.rag = rag

    status = f"✅ {settings.backend.upper()}: {len(session.indexed_chunks)} indexed passages. Source Answers ready."
    try:
        session.agent = DocumentAgent(rag)
    except Exception as error:
        logger.exception("Could not start Tool-Guided Answers")
        return f"{status}\n❌ Tool-Guided Answers could not start: {error}"
    return f"{status}\n✅ Tool-Guided Answers ready."


def chat(question: str, history: list[dict], session: Session, use_agent: bool = False):
    history = list(history or [])
    if not question.strip():
        yield history + [{"role": "assistant", "content": "Enter a question."}]
        return

    history.append({"role": "user", "content": question})
    yield history + [{"role": "assistant", "content": "Thinking…"}]
    if use_agent:
        if session.agent is None:
            yield history + [{"role": "assistant", "content": "⚠️ Build the manual catalog to use guided queries."}]
            return
        events = []
        for event in session.agent.stream(question):
            events.append(event)
            yield history + events
        if not events:
            yield history + [{"role": "assistant", "content": "The guided query returned no answer."}]
        return

    response = (format_answer(session.rag.answer_from_index(question)) if session.rag is not None
                else "⚠️ Build the manual catalog first.")
    yield history + [{"role": "assistant", "content": response}]


def build_manual_workspace(device: str = "auto") -> gr.Blocks:
    processor = DocumentProcessor(device=device)
    embedding_models, chat_models = model_choices()
    theme = gr.themes.Soft(primary_hue="teal", secondary_hue="slate")
    defaults = DEFAULT_VECTOR_SETTINGS
    with gr.Blocks(title=APP_NAME, theme=theme) as demo:
        session = gr.State(Session())
        gr.Markdown(f"# {APP_NAME}")
        with gr.Tabs():
            with gr.Tab("Manual Catalog"), gr.Row():
                with gr.Column(scale=1, min_width=330):
                    files = gr.File(
                        label="Files to catalog", file_count="multiple", type="filepath",
                        file_types=[*DOCUMENT_EXTENSIONS, *IMAGE_EXTENSIONS],
                    )
                    with gr.Row():
                        embedding = gr.Dropdown(embedding_models, value=DEFAULT_EMBEDDING, label="Embedding model")
                        model = gr.Dropdown(chat_models, value=DEFAULT_CHAT_MODEL, label="Answer model")
                    backend = gr.Dropdown(["chroma", "faiss", "milvus"], value=defaults.backend, label="Catalog storage")
                    with gr.Tabs() as vector_options:
                        with gr.Tab("Chroma", id="chroma"):
                            chroma_dir = gr.Textbox(defaults.chroma_directory, label="Chroma folder",
                                                    info="Leave blank for an in-memory index.")
                        with gr.Tab("FAISS", id="faiss"):
                            faiss_dir = gr.Textbox(defaults.faiss_directory, label="FAISS folder")
                            faiss_index = gr.Textbox(defaults.faiss_index, label="FAISS index file stem")
                        with gr.Tab("Milvus", id="milvus"):
                            with gr.Row():
                                milvus_host = gr.Textbox(defaults.milvus_host, label="Milvus server")
                                milvus_port = gr.Textbox(defaults.milvus_port, label="Milvus service port")
                            milvus_collection = gr.Textbox(defaults.milvus_collection, label="Milvus collection")
                            milvus_drop = gr.Checkbox(value=defaults.milvus_drop_old, label="Replace the selected collection")
                    with gr.Row():
                        process_button = gr.Button("Extract Files")
                        init_button = gr.Button("Build Manual Catalog", variant="primary")
                    clear_button = gr.Button("Reset Desk", variant="stop")
                    status = gr.Textbox(label="Catalog status", lines=2, interactive=False)

                with gr.Column(scale=2):
                    table = gr.Dataframe(
                        headers=["File", "Kind", "Outcome", "Notes"], datatype="str", interactive=False,
                        label="Extraction Log · Latest Batch",
                    )
                    with gr.Row():
                        preview = gr.Image(label="Latest Image", type="pil", height=220, interactive=False)
                        description = gr.Textbox(label="Extracted Image Text", lines=8, interactive=False)

            with gr.Tab("Source Answers"):
                simple_history = gr.Chatbot(label="Manual answers and sources", type="messages", height=480,
                                            show_copy_button=True)
                with gr.Row():
                    simple_question = gr.Textbox(label="Manual question", lines=2, scale=4)
                    simple_ask = gr.Button("Find Answer", variant="primary", scale=1)
                gr.Examples([
                    "What is the maximum operational temperature for the electric arc furnace?",
                    "List the personal protective equipment required in the furnace area.",
                    "What are the chemical composition requirements for High Carbon Ferromanganese?",
                    "Summarize the emergency procedures for a chemical spill, including contact numbers.",
                ], simple_question, api_name="select_manual_example")

            with gr.Tab("Tool-Guided Answers"):
                agent_history = gr.Chatbot(label="Guided answers and tool activity", type="messages", height=480,
                                           show_copy_button=True)
                with gr.Row():
                    agent_question = gr.Textbox(label="Guided question", lines=2, scale=4)
                    agent_ask = gr.Button("Run Guided Query", variant="primary", scale=1)
                gr.Examples([
                    "Convert the documented EAF temperature limit to Fahrenheit. Is it typical for manganese alloy production?",
                    "If cooling water reaches 38°C, is it within the stated limits, and what action does the SOP require?",
                    "What backup pump problems and repairs appear in the maintenance logs?",
                    "Compare the gas cleaning system diagram against the pressure and emissions limits in the safety manual.",
                ], agent_question, api_name="select_guided_example")
                gr.Markdown("Tools available · Manual lookup, simulated training reference, and unit conversion.")

        def process(files, session):
            return process_uploads(files, session, processor)

        def initialize_from_ui(embedding, model, backend, chroma_dir, faiss_dir, faiss_index,
                               host, port, collection, drop, session):
            settings = VectorSettings(backend, chroma_dir, faiss_dir, faiss_index, host, port, collection, drop)
            return initialize(embedding, model, settings, session), session

        def clear():
            return "Manual Desk session reset.", [], None, None, [], [], None, Session()

        def ask_agent(question, history, session):
            yield from chat(question, history, session, use_agent=True)

        backend.change(lambda selected: gr.Tabs(selected=selected), backend, vector_options, api_name=False)
        process_button.click(process, [files, session], [status, table, preview, description, session],
                             api_name="stage_manual_files")
        init_button.click(initialize_from_ui, [
            embedding, model, backend, chroma_dir, faiss_dir, faiss_index,
            milvus_host, milvus_port, milvus_collection, milvus_drop, session,
        ], [status, session], api_name="build_manual_catalog")
        clear_button.click(clear, None, [
            status, table, preview, description, simple_history, agent_history, files, session,
        ], api_name="reset_manual_desk")
        for submit, button, question, history, callback, api in (
            (simple_question.submit, simple_ask, simple_question, simple_history, chat, "read_manual_answer"),
            (agent_question.submit, agent_ask, agent_question, agent_history, ask_agent, "trace_manual_answer"),
        ):
            # The button and Enter use the same chat callback and session history.
            button.click(callback, [question, history, session], history, api_name=api).then(
                lambda: "", None, question, api_name=False,
            )
            submit(callback, [question, history, session], history, api_name=False).then(
                lambda: "", None, question, api_name=False,
            )
    return demo
