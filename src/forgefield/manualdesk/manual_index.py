"""Build one of the three vector indexes and answer from its retrieved chunks."""

import logging
from dataclasses import dataclass
from pathlib import Path

import ollama
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings

from .catalog_storage import SavedCatalog, load_faiss_catalog, managed_catalog_name, save_faiss_catalog

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING = "nomic-embed-text"
DEFAULT_CHAT_MODEL = "qwen3:0.6b"
CHROMA_COLLECTION = "forgefield_manualdesk_chunks"

QA_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Answer only from the supplied passages. Require evidence for the exact item and parameter asked for. "
     "A value for a different parameter or item does not answer the question. Preserve the stated value and unit. "
     "If that exact answer is missing, say it is not present in the uploaded material. "
     "Keep the answer concise and reply in the language of the question."),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])


def model_choices() -> tuple[list[str], list[str]]:
    try:
        available = sorted(model.model for model in ollama.list().models if model.model)
    except Exception as error:
        logger.warning("Could not list Ollama models: %s", error)
        available = ["llama3", "qwen3:8b", "mistral"]
    embeddings = [name for name in available if any(
        token in name.lower() for token in ("embed", "nomic", "mxbai")
    )]
    if DEFAULT_EMBEDDING not in embeddings:
        embeddings.insert(0, DEFAULT_EMBEDDING)
    if DEFAULT_CHAT_MODEL not in available:
        available.insert(0, DEFAULT_CHAT_MODEL)
    return embeddings, available


@dataclass(frozen=True)
class VectorSettings:
    backend: str = "chroma"
    chroma_directory: str = "./forgefield-manual-index/chroma"
    faiss_directory: str = "./forgefield-manual-index/faiss"
    faiss_index: str = "manualdesk_catalog"
    milvus_host: str = "localhost"
    milvus_port: str = "19530"
    milvus_collection: str = "forgefield_manualdesk"

    def selected_catalog(self, name: str) -> SavedCatalog:
        """Resolve the exact backend, storage location, and name selected in the workspace."""
        if self.backend == "faiss":
            path = self.faiss_directory.strip() or DEFAULT_VECTOR_SETTINGS.faiss_directory
            location = str(Path(path).expanduser().resolve())
        elif self.backend == "chroma":
            if not self.chroma_directory.strip():
                raise ValueError("In-memory Chroma catalogs have no saved index to delete.")
            location = str(Path(self.chroma_directory.strip()).expanduser().resolve())
        elif self.backend == "milvus":
            location = self.milvus_uri()
        else:
            raise ValueError(f"Unknown vector database: {self.backend}")
        return SavedCatalog(self.backend, location, name.strip())

    def milvus_uri(self) -> str:
        host = self.milvus_host.strip() or DEFAULT_VECTOR_SETTINGS.milvus_host
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        port = int(self.milvus_port.strip() or DEFAULT_VECTOR_SETTINGS.milvus_port)
        if not 1 <= port <= 65535:
            raise ValueError("Milvus port must be between 1 and 65535.")
        return f"http://{host}:{port}"


DEFAULT_VECTOR_SETTINGS = VectorSettings()


def final_answer_text(text: str) -> str:
    """Keep the model's answer when a local server sends think markers as text."""
    return text.rsplit("</think>", 1)[-1].partition("<think>")[0].strip()


class DocumentRAG:
    def __init__(
        self,
        embedding_model: str = DEFAULT_EMBEDDING,
        chat_model: str = DEFAULT_CHAT_MODEL,
        settings: VectorSettings = DEFAULT_VECTOR_SETTINGS,
    ):
        self.embedding_model = embedding_model
        self.chat_model = chat_model
        self.settings = settings
        self.embeddings = OllamaEmbeddings(model=embedding_model)
        self.answer_chain = QA_PROMPT | ChatOllama(model=chat_model, temperature=0, reasoning=False) | StrOutputParser()
        self.vector_store = None
        self.saved_catalog: SavedCatalog | None = None
        self.catalog_chunks: list[Document] = []

    def build(self, chunks: list[Document]) -> None:
        if not chunks or any(not chunk.page_content.strip() for chunk in chunks):
            raise ValueError("Extract files before building the manual catalog.")
        settings = self.settings
        saved = None
        if settings.backend == "chroma":
            from langchain_chroma import Chroma

            name = managed_catalog_name(CHROMA_COLLECTION)
            if settings.chroma_directory.strip():
                saved = settings.selected_catalog(name)
            index = Chroma(
                collection_name=name, embedding_function=self.embeddings,
                persist_directory=saved.location if saved else None,
            )
            try:
                index.add_documents(chunks)
            except Exception:
                try:
                    index.delete_collection()
                except Exception:
                    logger.exception("Could not discard incomplete Chroma catalog %s", name)
                raise
        elif settings.backend == "faiss":
            name = managed_catalog_name(settings.faiss_index.strip() or DEFAULT_VECTOR_SETTINGS.faiss_index)
            saved = settings.selected_catalog(name)
            vectors = self.embeddings.embed_documents([chunk.page_content for chunk in chunks])
            index = self._make_faiss(chunks, vectors)
            save_faiss_catalog(saved, self.embedding_model, self.chat_model, chunks, vectors)
        elif settings.backend == "milvus":
            from langchain_milvus import Milvus

            name = managed_catalog_name(
                settings.milvus_collection.strip() or DEFAULT_VECTOR_SETTINGS.milvus_collection, milvus=True,
            )
            saved = settings.selected_catalog(name)
            index = Milvus(
                self.embeddings, collection_name=name,
                connection_args={"uri": saved.location, "timeout": 8}, enable_dynamic_field=True, auto_id=True,
            )
            try:
                index.add_documents(chunks)
            except Exception:
                try:
                    if index.client.has_collection(name, timeout=8):
                        index.client.drop_collection(name, timeout=8)
                except Exception:
                    logger.exception("Could not discard incomplete Milvus catalog %s", name)
                raise
        else:
            raise ValueError(f"Unknown vector database: {settings.backend}")
        self.vector_store = index
        self.saved_catalog = saved
        self.catalog_chunks = list(chunks)

    def _make_faiss(self, chunks, vectors):
        from langchain_community.vectorstores import FAISS

        return FAISS.from_embeddings(
            zip((chunk.page_content for chunk in chunks), vectors, strict=True), self.embeddings,
            metadatas=[chunk.metadata for chunk in chunks],
        )

    @classmethod
    def reopen_faiss(cls, directory: str, name: str, chat_model: str | None = None) -> "DocumentRAG":
        """Reopen a selected catalog with the exact embedding model saved at build time."""
        settings = VectorSettings(backend="faiss", faiss_directory=directory)
        saved = settings.selected_catalog(name)
        embedding_model, saved_chat_model, chunks, vectors = load_faiss_catalog(saved)
        rag = cls(embedding_model, chat_model or saved_chat_model, settings)
        rag.vector_store = rag._make_faiss(chunks, vectors)
        rag.saved_catalog = saved
        rag.catalog_chunks = chunks
        return rag

    def retrieve(self, question: str, k: int = 3) -> list[Document]:
        if not question.strip():
            raise ValueError("Enter a question.")
        if self.vector_store is None:
            raise RuntimeError("Build the manual catalog first.")
        return self.vector_store.similarity_search(question, k=k)

    def answer_from_index(self, question: str) -> dict:
        try:
            sources = self.retrieve(question, k=5)
            if not sources:
                return {"error": "No matching passages in the manual catalog."}
            context = "\n\n".join(
                f"Source: {Path(chunk.metadata.get('source', '?')).name}\n{chunk.page_content}"
                for chunk in sources
            )
            answer = final_answer_text(self.answer_chain.invoke({"context": context, "question": question}))
            if not answer:
                raise RuntimeError("The model returned no final answer.")
            return {
                "query": question, "result": answer, "source_documents": sources,
                "citations": [citation_for(chunk) for chunk in sources],
            }
        except Exception as error:
            logger.exception("RAG query failed")
            return {"error": str(error)}


def citation_for(chunk: Document) -> dict:
    metadata = chunk.metadata
    raw_pages = metadata.get("pages", metadata.get("page", ""))
    page_values = raw_pages if isinstance(raw_pages, (list, tuple)) else str(raw_pages).split(",")
    pages = sorted({int(value) for value in page_values if str(value).strip().isdigit() and int(value) > 0})
    citation = {
        "file": Path(metadata.get("image_file") or metadata.get("source") or "Unknown file").name,
        "pages": pages,
        "section": metadata.get("section"),
        "paragraph": metadata.get("paragraph"),
        "passage": metadata.get("chunk"),
        "quote": metadata.get("quote") or chunk.page_content,
    }
    if "paragraph_end" in metadata:
        citation["paragraph_end"] = metadata["paragraph_end"]
    return citation


def format_answer(result: dict) -> str:
    if "error" in result:
        return f"❌ {result['error']}"
    answer = final_answer_text(result["result"])
    sources = []
    citations = result.get("citations")
    if citations is None:
        citations = [citation_for(chunk) for chunk in result.get("source_documents", [])]
    for rank, source in enumerate(citations, start=1):
        location = []
        if source["pages"]:
            word = "Page" if len(source["pages"]) == 1 else "Pages"
            location.append(f"{word} {', '.join(map(str, source['pages']))}")
        if source["section"]:
            location.append(f"Section {source['section']}")
        if source.get("paragraph_end"):
            location.append(f"Paragraphs {source['paragraph']}–{source['paragraph_end']}")
        elif source["paragraph"]:
            location.append(f"Paragraph {source['paragraph']}")
        if not location and source.get("passage"):
            location.append(f"Passage {source['passage']}")
        detail = f" · {' · '.join(location)}" if location else ""
        quote = "\n".join(f"> {line}" for line in source["quote"].splitlines())
        sources.append(f"{rank}. **{source['file']}**{detail}\n\n{quote}")
    if sources:
        answer += "\n\n**Sources:**\n\n" + "\n\n".join(sources)
    return answer.strip() or "No answer was returned."
