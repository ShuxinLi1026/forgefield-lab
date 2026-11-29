"""Document extraction, catalog settings, tools, and Manual Desk sessions."""

import json
import tempfile
import unittest
from pathlib import Path
from shutil import copyfile
from types import SimpleNamespace
from unittest.mock import Mock, patch

try:
    from langchain_core.documents import Document
    from langchain_core.embeddings import Embeddings
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
    from langchain_core.runnables import RunnableLambda

    from forgefield.manualdesk.desk_ui import (
        Session, build_manual_workspace, chat, initialize, process_uploads, remove_catalog, reopen_catalog,
    )
    from forgefield.manualdesk.documents import DocumentProcessor, clean_description
    from forgefield.manualdesk.guided_answers import (
        DocumentAgent, consult_training_reference, convert_engineering_reading,
    )
    from forgefield.manualdesk.manual_index import (
        DocumentRAG, VectorSettings, citation_for, final_answer_text, format_answer,
    )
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
    def test_only_final_model_text_is_displayed_and_scored(self):
        self.assertEqual(final_answer_text("<think>考虑 65°C。</think>\n\n80°C"), "80°C")
        self.assertEqual(final_answer_text("考虑 65°C。</think>\n80°C"), "80°C")
        self.assertEqual(final_answer_text("<think>还没回答"), "")
        self.assertEqual(format_answer({"result": "考虑旧值。</think> 80°C", "citations": []}), "80°C")

    def test_blank_and_unreadable_images_do_not_create_indexable_text(self):
        self.assertEqual(clean_description("<text>  P-101 \n80°C </text>"), "P-101 80°C")
        processor = DocumentProcessor()
        with patch.object(processor, "_image_text", return_value="") as extract:
            with self.assertRaisesRegex(ValueError, "blank"):
                processor.process_image(FIXTURES / "blank.png")
            extract.assert_not_called()
            with self.assertRaisesRegex(ValueError, "No meaningful"):
                processor.process_image(FIXTURES / "sop-a.png")
        with tempfile.TemporaryDirectory() as directory:
            corrupt = Path(directory) / "corrupt.png"
            corrupt.write_bytes(b"broken pixels")
            with patch.object(processor, "_image_text", return_value=""), self.assertLogs(level="ERROR"):
                _, rows, _, _, session = process_uploads([FIXTURES / "blank.png", corrupt], Session(), processor)
        self.assertEqual([row[2] for row in rows], ["❌", "❌"])
        self.assertEqual(session.pending_chunks, [])

    def test_real_page_and_source_quote_are_read_from_chunk_provenance(self):
        content = "Exact words from page two."
        item = SimpleNamespace(prov=[SimpleNamespace(page_no=2)])
        chunk = SimpleNamespace(text=content, meta=SimpleNamespace(doc_items=[item], headings=["Thermal Limits"]))
        processor = DocumentProcessor()
        processor.converter = Mock()
        processor.chunker = Mock()
        processor.chunker.chunk.return_value = [chunk]
        processor.chunker.contextualize.return_value = f"Thermal Limits\n{content}"
        docs = processor.process_document(FIXTURES / "sop-a.pdf")
        self.assertEqual(citation_for(docs[0]), {
            "file": "sop-a.pdf", "pages": [2], "section": "Thermal Limits",
            "paragraph": None, "passage": 1, "quote": content,
        })

    def test_processing_merges_batches_deduplicates_content_and_keeps_preview(self):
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
        with tempfile.TemporaryDirectory() as directory:
            renamed = Path(directory) / "renamed.md"
            copyfile(FIXTURES / "sop-a.md", renamed)
            status, rows, _, _, session = process_uploads(
                [renamed, FIXTURES / "sop-b.md"], session, processor,
            )
        self.assertIn("1 new", status)
        self.assertIn("Identical content", rows[0][3])
        self.assertEqual([chunk.page_content for chunk in session.pending_chunks], ["sop-a.md", "diagram", "sop-b.md"])
        self.assertEqual(len(session.content_hashes()), 3)

    def test_failed_rebuild_preserves_the_active_catalog_and_staging(self):
        active = Mock(spec=DocumentRAG)
        original = Document(page_content="P-101", metadata={"content_sha256": "A"})
        pending = Document(page_content="P-102", metadata={"content_sha256": "B"})
        session = Session(pending_chunks=[pending], indexed_chunks=[original], rag=active)
        with patch.object(DocumentRAG, "build", side_effect=RuntimeError("Offline")), self.assertLogs(level="ERROR"):
            status = initialize("embed", "chat", VectorSettings(), session)
        self.assertIn("catalog build failed", status)
        self.assertIs(session.rag, active)
        self.assertEqual(session.pending_chunks, [pending])
        self.assertEqual(session.indexed_chunks, [original])

    def test_duplicate_after_a_build_does_not_create_another_catalog(self):
        copier = Mock(spec=DocumentProcessor)
        copier.process_document.return_value = [Document(page_content="P-101", metadata={"source": "sop-a.md"})]
        with tempfile.TemporaryDirectory() as directory:
            settings = VectorSettings(backend="faiss", faiss_directory=directory)
            session = Session()
            process_uploads([FIXTURES / "sop-a.md"], session, copier)
            with patch("forgefield.manualdesk.manual_index.OllamaEmbeddings", return_value=EquipmentEmbeddings()):
                result = initialize("fixture-embed", "fixture-chat", settings, session)
            self.assertIn("1 indexed", result)
            first = session.rag.saved_catalog
            duplicate = Path(directory) / "new-name.md"
            copyfile(FIXTURES / "sop-a.md", duplicate)
            _, rows, _, _, _ = process_uploads([duplicate], session, copier)
            self.assertEqual(rows[0][2], "⏭️")
            self.assertEqual(session.pending_chunks, [])
            self.assertIn("already up to date", initialize("fixture-embed", "fixture-chat", settings, session))
            self.assertEqual(session.rag.saved_catalog, first)
            self.assertEqual(len(list(Path(directory).glob("*.manualdesk.json"))), 1)

    def test_two_real_local_stores_and_source_preview(self):
        chunks = [Document(
            page_content=(f"P-10{number} 80°C " + "x" * 100),
            metadata={"source": f"sop-{number}.md", "type": "document", "pages": "2", "section": "Test Limit"},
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
                    self.assertEqual(len(result["source_documents"]), 4)
                    self.assertEqual(result["source_documents"][0].metadata["source"], "sop-1.md")
                    self.assertEqual(result["citations"][0]["pages"], [2])
                    answer = format_answer(result)
                    self.assertIn("**sop-1.md** · Page 2 · Section Test Limit", answer)
                    self.assertIn(chunks[0].page_content, answer)

            self.assertTrue((Path(directory) / "chroma.sqlite3").is_file())
            self.assertTrue((Path(directory) / f"{rag.saved_catalog.name}.manualdesk.json").is_file())
            self.assertFalse(list(Path(directory).glob("*.pkl")))

    def test_same_storage_folder_keeps_sessions_separate_and_delete_is_exact(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            for backend in ("chroma", "faiss"):
                with self.subTest(backend=backend):
                    settings = VectorSettings(backend=backend, chroma_directory=directory, faiss_directory=directory)
                    first = DocumentRAG(settings=settings)
                    second = DocumentRAG(settings=settings)
                    first.embeddings = EquipmentEmbeddings()
                    second.embeddings = EquipmentEmbeddings()
                    first.build([Document(page_content="P-101")])
                    second.build([Document(page_content="P-102")])
                    self.assertNotEqual(first.saved_catalog.name, second.saved_catalog.name)
                    self.assertEqual([chunk.page_content for chunk in first.retrieve("P-102")], ["P-101"])
                    self.assertEqual([chunk.page_content for chunk in second.retrieve("P-101")], ["P-102"])
                    active = Session(rag=first)
                    first_name = first.saved_catalog.name
                    self.assertIn("could not be deleted", remove_catalog(settings, first_name, "DELETE", active))
                    self.assertEqual(len(first.retrieve("P-101")), 1)
                    self.assertIn("Deleted", remove_catalog(settings, first_name, f"DELETE {first_name}", active))
                    self.assertIsNone(active.rag)
                    self.assertEqual(len(second.retrieve("P-102")), 1)

    def test_faiss_restarts_with_saved_model_and_no_document_reembedding(self):
        chunks = [Document(page_content="P-101 requires 80°C", metadata={
            "source": "sop-a.pdf", "pages": "1", "quote": "P-101 requires 80°C", "content_sha256": "A",
        })]
        with tempfile.TemporaryDirectory() as directory:
            settings = VectorSettings(backend="faiss", faiss_directory=directory)
            original = DocumentRAG("saved-embedding:tag", "saved-chat:tag", settings)
            original.embeddings = EquipmentEmbeddings()
            original.build(chunks)
            name = original.saved_catalog.name
            reopened = Session(pending_chunks=chunks.copy())
            embeddings = Mock(wraps=EquipmentEmbeddings(), spec=EquipmentEmbeddings)
            with patch("forgefield.manualdesk.manual_index.OllamaEmbeddings", return_value=embeddings) as make:
                status = reopen_catalog(directory, name, "", reopened)
            self.assertIn("saved-embedding:tag", status)
            make.assert_called_once_with(model="saved-embedding:tag")
            embeddings.embed_documents.assert_not_called()
            self.assertEqual(reopened.pending_chunks, [])
            self.assertEqual(reopened.rag.chat_model, "saved-chat:tag")
            reopened.rag.answer_chain = RunnableLambda(lambda _: "80°C")
            self.assertIn("Page 1", format_answer(reopened.rag.answer_from_index("P-101")))
            path = Path(directory) / f"{name}.manualdesk.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            data["vectors"][0] = ["malformed"]
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "finite float32"):
                DocumentRAG.reopen_faiss(directory, name)
            legacy = Path(directory) / "manualdesk_catalog.pkl"
            legacy.write_bytes(b"invalid pickle must never be loaded")
            with self.assertRaisesRegex(ValueError, "legacy indexes"):
                DocumentRAG.reopen_faiss(directory, "manualdesk_catalog")
            self.assertTrue(legacy.is_file())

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
        self.assertIn("1400-1600°C", consult_training_reference.invoke({"topic": "EAF temperature"}))
        self.assertIn("General info", consult_training_reference.invoke({"topic": "unknown query"}))

    def test_signed_and_decimal_pressure_readings(self):
        for reading, expected in (
            ("2 bar", "200.0kPa"),
            ("-10 mbar", "-10.0mbar=-1.0kPa"),
            ("−12.5 mbar", "-12.5mbar=-1.25kPa"),
            ("-.5 mbar", "-0.5mbar=-0.05kPa"),
            ("+0.125 bar", "0.125bar≈12.5kPa"),
            ("-0.25 kPa", "-0.25kPa≈-0.0025bar"),
            ("-2.5 psi", "-17.22kPa"),
        ):
            with self.subTest(reading=reading):
                self.assertIn(expected, convert_engineering_reading.invoke({"reading": reading}))

    def test_milvus_receives_the_selected_endpoint_and_collection(self):
        rag = DocumentRAG(settings=VectorSettings(
            backend="milvus", milvus_host="127.0.0.1", milvus_port="19539",
            milvus_collection="verification_sops",
        ))
        with patch("langchain_milvus.Milvus") as build:
            rag.build([Document(page_content="P-101 test instructions")])
        self.assertEqual(build.call_args.kwargs["connection_args"]["uri"], "http://127.0.0.1:19539")
        self.assertRegex(build.call_args.kwargs["collection_name"], r"^ffmd_verification_sops_[0-9a-f]{32}$")
        self.assertNotIn("drop_old", build.call_args.kwargs)
        build.return_value.add_documents.assert_called_once()

    def test_validation_and_gradio_callback_registration(self):
        self.assertIn("Enter a question", list(chat(" ", [], Session()))[-1][-1]["content"])
        self.assertIn("Build the manual catalog first", list(chat("Hello", [], Session()))[-1][-1]["content"])
        self.assertIn("No documents", initialize("embed", "model", VectorSettings(), Session()))
        failing_session = Session(pending_chunks=[Document(page_content="sop")])
        with patch.object(DocumentRAG, "build", side_effect=RuntimeError("Connection refused")), self.assertLogs(level="ERROR"):
            error = initialize("embed", "model", VectorSettings(backend="milvus"), failing_session)
        self.assertIn("MILVUS catalog build failed", error)
        self.assertIsNone(failing_session.rag)

        with patch("forgefield.manualdesk.desk_ui.model_choices", return_value=(["nomic-embed-text"], ["qwen3:0.6b"])):
            demo = build_manual_workspace()
        endpoints = {dependency["api_name"] for dependency in demo.config["dependencies"]}
        self.assertEqual(demo.title, "ForgeField Manual Desk")
        self.assertTrue({
            "stage_manual_files", "build_manual_catalog", "reset_manual_desk", "read_manual_answer", "trace_manual_answer",
            "reopen_saved_manual_catalog", "delete_saved_manual_catalog",
        } <= endpoints)
