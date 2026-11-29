"""Document extraction, catalog settings, tools, and Manual Desk sessions."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

try:
    from langchain_core.documents import Document
    from langchain_core.embeddings import Embeddings
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
    from langchain_core.runnables import RunnableLambda

    from forgefield.manualdesk.desk_ui import Session, build_manual_workspace, chat, initialize, process_uploads
    from forgefield.manualdesk.documents import DocumentProcessor, clean_description
    from forgefield.manualdesk.guided_answers import (
        DocumentAgent, consult_training_reference, convert_engineering_reading,
    )
    from forgefield.manualdesk.manual_index import DocumentRAG, VectorSettings, format_answer
except ModuleNotFoundError as error:
    if error.name not in {"gradio", "langchain_core", "langchain_ollama", "langgraph", "PIL", "ollama"}:
        raise
    raise unittest.SkipTest("Install the manuals extra to run the Manual Desk tests.") from error


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "documents"


class EquipmentEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text):
        return [float(token in text) for token in ("P-101", "P-102", "P-103", "P-104")]


class MultiStepModel:
    def __init__(self):
        self.tool_names = []
        self.questions = []

    def bind_tools(self, tools):
        self.tool_names = [tool.name for tool in tools]
        return self

    def invoke(self, messages):
        question = next(message.content for message in messages if isinstance(message, HumanMessage))
        self.questions.append(question)
        results = [message for message in messages if isinstance(message, ToolMessage)]
        if not results:
            return AIMessage(content="", tool_calls=[{
                "name": "lookup_manual_sections", "args": {"question": "P-101 limit"}, "id": "kb",
            }])
        if len(results) == 1:
            assert "80°C" in results[0].content
            return AIMessage(content="", tool_calls=[{
                "name": "convert_engineering_reading", "args": {"reading": "80°C to F"}, "id": "convert",
            }])
        return AIMessage(content=results[1].content)


class DocumentsTest(unittest.TestCase):
    def test_image_fallback_and_tag_cleaning(self):
        self.assertEqual(clean_description("<text>  P-101 \n80°C </text>"), "P-101 80°C")
        processor = DocumentProcessor()
        with patch.object(processor, "_image_text", return_value=""):
            result = processor.process_image(FIXTURES / "blank.png")
        self.assertIn("blank.png", result.page_content)
        self.assertIn("Placeholder description", result.metadata["note"])
        self.assertEqual(result.metadata["vision_model"], "SmolDocling")

    def test_processing_batches_and_preview(self):
        processor = Mock(spec=DocumentProcessor)
        processor.process_document.side_effect = lambda path: [Document(
            page_content=path.name, metadata={"source": path.name},
        )]
        processor.process_image.return_value = Document(page_content="diagram")
        session = Session()
        status, rows, preview, description, session = process_uploads(
            [FIXTURES / "sop-a.md", FIXTURES / "sop-a.png"], session, processor,
        )
        self.assertIn("2 new", status)
        self.assertEqual([row[2] for row in rows], ["✅", "✅"])
        self.assertIsNotNone(preview)
        self.assertEqual(description, "diagram")
        status, rows, _, _, session = process_uploads(
            [FIXTURES / "sop-a.md", FIXTURES / "sop-b.md"], session, processor,
        )
        self.assertIn("1 new", status)
        self.assertIn("Already processed", rows[0][3])
        self.assertEqual([chunk.page_content for chunk in session.pending_chunks], ["sop-b.md"])

    def test_two_real_local_stores_and_source_preview(self):
        chunks = [Document(
            page_content=(f"P-10{number} 80°C " + "x" * 100),
            metadata={"source": f"sop-{number}.md", "type": "document"},
        ) for number in range(1, 5)]
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            for backend in ("chroma", "faiss"):
                with self.subTest(backend=backend):
                    rag = DocumentRAG(settings=VectorSettings(
                        backend=backend, chroma_directory=directory, faiss_directory=directory,
                    ))
                    rag.embeddings = EquipmentEmbeddings()
                    rag.answer_chain = RunnableLambda(lambda payload: "80°C" if "sop-1.md" in payload["context"] else "Unknown")
                    rag.build(chunks)
                    result = rag.answer_from_index("P-101")
                    self.assertEqual(result["result"], "80°C")
                    self.assertEqual(len(result["source_documents"]), 3)
                    self.assertEqual(result["source_documents"][0].metadata["source"], "sop-1.md")
                    answer = format_answer(result)
                    self.assertEqual(answer.count("(match "), 2)
                    self.assertIn(chunks[0].page_content[:70], answer)
                    self.assertNotIn(chunks[0].page_content[:71], answer)

            self.assertTrue((Path(directory) / "chroma.sqlite3").is_file())
            self.assertTrue((Path(directory) / "manualdesk_catalog.faiss").is_file())
            self.assertTrue((Path(directory) / "manualdesk_catalog.pkl").is_file())

    def test_tool_results_and_current_question_only(self):
        model = MultiStepModel()
        rag = Mock(spec=DocumentRAG)
        rag.answer_from_index.return_value = {
            "result": "80°C", "source_documents": [Document(page_content="80°C", metadata={"source": "sop-a.md"})],
        }
        agent = DocumentAgent(rag, model)
        question = "Look up P-101's limit and convert it to Fahrenheit."
        prior = [{"role": "user", "content": "Prior question"}]
        history = list(chat(question, prior, Session(agent=agent), use_agent=True))[-1]
        self.assertEqual(model.questions, [question, question, question])
        self.assertEqual(model.tool_names, [
            "lookup_manual_sections", "consult_training_reference", "convert_engineering_reading",
        ])
        self.assertEqual(history[0], prior[0])
        self.assertEqual(history[-1]["content"], "80.0°C is 176.0°F.")
        self.assertIn("sop-a.md", history[3]["content"])
        self.assertIn("176.0°F", history[5]["content"])
        self.assertIn("200.0kPa", convert_engineering_reading.invoke({"reading": "2 bar"}))
        self.assertIn("1.0kPa", convert_engineering_reading.invoke({"reading": "-10 mbar"}))
        self.assertNotIn("-1.0kPa", convert_engineering_reading.invoke({"reading": "-10 mbar"}))
        self.assertIn("1400-1600°C", consult_training_reference.invoke({"topic": "EAF temperature"}))
        self.assertIn("General info", consult_training_reference.invoke({"topic": "unknown query"}))

    def test_milvus_receives_the_selected_endpoint_and_collection(self):
        rag = DocumentRAG(settings=VectorSettings(
            backend="milvus", milvus_host="127.0.0.1", milvus_port="19539",
            milvus_collection="verification_sops", milvus_drop_old=True,
        ))
        with patch("langchain_milvus.Milvus.from_documents") as build:
            rag.build([Document(page_content="P-101 test instructions")])
        self.assertEqual(build.call_args.kwargs["connection_args"]["uri"], "http://127.0.0.1:19539")
        self.assertEqual(build.call_args.kwargs["collection_name"], "verification_sops")
        self.assertTrue(build.call_args.kwargs["drop_old"])

    def test_validation_and_gradio_callback_registration(self):
        self.assertIn("Enter a question", list(chat(" ", [], Session()))[-1][-1]["content"])
        self.assertIn("Build the manual catalog first", list(chat("Hello", [], Session()))[-1][-1]["content"])
        self.assertIn("No documents", initialize("embed", "model", VectorSettings(), Session()))
        failing_session = Session(pending_chunks=[Document(page_content="sop")])
        with patch.object(DocumentRAG, "build", side_effect=RuntimeError("Connection refused")):
            error = initialize("embed", "model", VectorSettings(backend="milvus"), failing_session)
        self.assertIn("MILVUS catalog build failed", error)
        self.assertIsNone(failing_session.rag)

        with patch("forgefield.manualdesk.desk_ui.model_choices", return_value=(["nomic-embed-text"], ["qwen3:0.6b"])):
            demo = build_manual_workspace()
        endpoints = {dependency["api_name"] for dependency in demo.config["dependencies"]}
        self.assertEqual(demo.title, "ForgeField Manual Desk")
        self.assertTrue({
            "stage_manual_files", "build_manual_catalog", "reset_manual_desk", "read_manual_answer", "trace_manual_answer",
        } <= endpoints)
