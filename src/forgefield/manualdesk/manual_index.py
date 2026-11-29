"""Build one of the three vector indexes and answer from its retrieved chunks."""

import logging
from dataclasses import dataclass
from pathlib import Path

import ollama
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING = "nomic-embed-text"
DEFAULT_CHAT_MODEL = "qwen3:0.6b"
CHROMA_COLLECTION = "forgefield_manualdesk_chunks"

QA_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Answer only from the supplied context. Use the exact values and units where applicable. "
     "If the answer is missing, say it is not present in the uploaded material. Keep the answer concise. "
     "Reply in the language of the question."),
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
    milvus_drop_old: bool = False


DEFAULT_VECTOR_SETTINGS = VectorSettings()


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

    def build(self, chunks: list[Document]) -> None:
        if not chunks:
            raise ValueError("Extract files before building the manual catalog.")
        settings = self.settings
        if settings.backend == "chroma":
            from langchain_chroma import Chroma

            index = Chroma.from_documents(
                chunks, self.embeddings, collection_name=CHROMA_COLLECTION,
                persist_directory=settings.chroma_directory.strip() or None,
            )
        elif settings.backend == "faiss":
            from langchain_community.vectorstores import FAISS

            index = FAISS.from_documents(chunks, self.embeddings)
            index.save_local(
                settings.faiss_directory.strip() or DEFAULT_VECTOR_SETTINGS.faiss_directory,
                settings.faiss_index.strip() or DEFAULT_VECTOR_SETTINGS.faiss_index,
            )
        elif settings.backend == "milvus":
            from langchain_milvus import Milvus

            host = settings.milvus_host.strip() or DEFAULT_VECTOR_SETTINGS.milvus_host
            if ":" in host and not host.startswith("["):
                host = f"[{host}]"
            port = int(settings.milvus_port.strip() or DEFAULT_VECTOR_SETTINGS.milvus_port)
            index = Milvus.from_documents(
                chunks, self.embeddings,
                collection_name=settings.milvus_collection.strip() or DEFAULT_VECTOR_SETTINGS.milvus_collection,
                connection_args={
                    "uri": f"http://{host}:{port}",
                    "timeout": 8,
                },
                drop_old=settings.milvus_drop_old,
                enable_dynamic_field=True,
            )
        else:
            raise ValueError(f"Unknown vector database: {settings.backend}")
        self.vector_store = index

    def retrieve(self, question: str) -> list[Document]:
        if not question.strip():
            raise ValueError("Enter a question.")
        if self.vector_store is None:
            raise RuntimeError("Build the manual catalog first.")
        return self.vector_store.similarity_search(question, k=3)

    def answer_from_index(self, question: str) -> dict:
        try:
            sources = self.retrieve(question)
            if not sources:
                return {"error": "No matching passages in the manual catalog."}
            context = "\n\n".join(
                f"Source: {Path(chunk.metadata.get('source', '?')).name}\n{chunk.page_content}"
                for chunk in sources
            )
            answer = self.answer_chain.invoke({"context": context, "question": question}).strip()
            return {"query": question, "result": answer, "source_documents": sources}
        except Exception as error:
            logger.exception("RAG query failed")
            return {"error": str(error)}


def format_answer(result: dict) -> str:
    if "error" in result:
        return f"❌ {result['error']}"
    answer = result["result"].replace("<think>", "").replace("</think>", "").strip()
    sources = []
    for rank, chunk in enumerate(result["source_documents"][:2], start=1):
        is_image = chunk.metadata.get("type") == "image_description"
        filename = Path(chunk.metadata.get("source", "?")).name
        if is_image:
            filename = chunk.metadata.get("image_file", filename)
        kind = "Img" if is_image else "Doc"
        sources.append(f"- {kind} *{filename}* (match {rank}): _{chunk.page_content[:70]}..._")
    if sources:
        answer += "\n\n**Sources:**\n" + "\n".join(sources)
    return answer.strip() or "No answer was returned."
