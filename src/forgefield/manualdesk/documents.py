"""Extract the source chunks used by the Manual Desk catalog."""

import re
from datetime import datetime
from functools import cached_property
from pathlib import Path

from langchain_core.documents import Document
from PIL import Image

DOCUMENT_EXTENSIONS = (".pdf", ".csv", ".txt", ".md")
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
TOKENIZER = "sentence-transformers/all-MiniLM-L6-v2"
TOKENIZER_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
SMOLDOCLING_REVISION = "ce51f56c4ebe36e0b1c3a55f67b261ba22a50bf8"


def clean_description(text: str) -> str:
    """Remove DocTags and empty formatting from a vision-model response."""
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\*\*\s*\*\*|__\s*__", "", text)
    return " ".join(text.split())


def _meaningful(text: str) -> bool:
    return any(character.isalnum() for character in text)


class DocumentProcessor:
    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 100, device: str = "auto"):
        self.chunk_size = chunk_size
        # The reference exposes overlap but HybridChunker does not take it.
        self.chunk_overlap = chunk_overlap
        self.device = device

    @cached_property
    def converter(self):
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import (
            AcceleratorDevice,
            AcceleratorOptions,
            VlmConvertOptions,
            VlmPipelineOptions,
        )
        from docling.datamodel.vlm_engine_options import TransformersVlmEngineOptions
        from docling.document_converter import DocumentConverter, ImageFormatOption, PdfFormatOption
        from docling.pipeline.vlm_pipeline import VlmPipeline

        device = AcceleratorDevice(self.device)
        engine = TransformersVlmEngineOptions(device=device, load_in_8bit=False, compile_model=False)
        model = VlmConvertOptions.from_preset("smoldocling", engine_options=engine)
        model.model_spec = model.model_spec.model_copy(update={"revision": SMOLDOCLING_REVISION})
        options = VlmPipelineOptions(
            accelerator_options=AcceleratorOptions(num_threads=8, device=device),
            vlm_options=model,
        )
        return DocumentConverter(
            allowed_formats=[
                InputFormat.PDF, InputFormat.IMAGE, InputFormat.DOCX, InputFormat.HTML,
                InputFormat.PPTX, InputFormat.ASCIIDOC, InputFormat.CSV, InputFormat.MD,
            ],
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_cls=VlmPipeline, pipeline_options=options),
                InputFormat.IMAGE: ImageFormatOption(pipeline_cls=VlmPipeline, pipeline_options=options),
            },
        )

    @cached_property
    def chunker(self):
        from docling.chunking import HybridChunker
        from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
        from transformers import AutoTokenizer

        tokenizer = HuggingFaceTokenizer(
            tokenizer=AutoTokenizer.from_pretrained(TOKENIZER, revision=TOKENIZER_REVISION),
            max_tokens=self.chunk_size,
        )
        return HybridChunker(tokenizer=tokenizer, merge_peers=True)

    def _read_plain_text(self, path: Path):
        from docling_core.types.doc import DocItemLabel, DoclingDocument

        doc = DoclingDocument(name=path.name)
        text = path.read_text(encoding="utf-8-sig")
        for paragraph in re.split(r"\n\s*\n", text):
            if paragraph.strip():
                doc.add_text(label=DocItemLabel.PARAGRAPH, text=paragraph.strip())
        return doc

    def process_document(self, path: str | Path) -> list[Document]:
        path = Path(path)
        if path.stat().st_size == 0:
            raise ValueError(f"File is empty: {path.name}")
        doc = (self._read_plain_text(path) if path.suffix.lower() == ".txt"
               else self.converter.convert(path).document)
        timestamp = datetime.now().isoformat()
        chunks = []
        for number, chunk in enumerate(self.chunker.chunk(doc), start=1):
            quote = chunk.text.strip()
            content = self.chunker.contextualize(chunk).strip()
            if _meaningful(quote):
                items = chunk.meta.doc_items or []
                pages = sorted({entry.page_no for item in items for entry in item.prov if entry.page_no > 0})
                metadata = {
                    "source": path.name, "type": "document", "timestamp": timestamp,
                    "chunk": number, "quote": quote,
                }
                if pages:
                    metadata["pages"] = ",".join(map(str, pages))
                if chunk.meta.headings:
                    metadata["section"] = " > ".join(chunk.meta.headings)
                if path.suffix.lower() == ".txt" and items:
                    paragraphs = [int(item.self_ref.rsplit("/", 1)[-1]) + 1 for item in items]
                    metadata["paragraph"] = min(paragraphs)
                    if max(paragraphs) > metadata["paragraph"]:
                        metadata["paragraph_end"] = max(paragraphs)
                chunks.append(Document(
                    page_content=content,
                    metadata=metadata,
                ))
        if not chunks:
            raise ValueError(f"No content extracted from {path.name}.")
        return chunks

    def _image_text(self, path: Path) -> str:
        from docling_core.types.doc import DocItemLabel, ImageRefMode
        from docling_core.types.doc.document import DEFAULT_EXPORT_LABELS

        result = self.converter.convert(path)
        doc = result.document
        content = clean_description(doc.export_to_markdown())
        if not content:
            content = clean_description(doc.export_to_markdown(
                image_mode=ImageRefMode.PLACEHOLDER,
                labels=[*DEFAULT_EXPORT_LABELS, DocItemLabel.FOOTNOTE],
            ))
        if not content:
            for chunk in self.chunker.chunk(doc):
                content = clean_description(self.chunker.contextualize(chunk))
                if content:
                    break
        if not content:
            for page in result.pages:
                predictions = getattr(page, "predictions", None)
                response = getattr(predictions, "vlm_response", None)
                content = clean_description(getattr(response, "text", None) or "")
                if content:
                    break
        return content

    def process_image(self, path: str | Path) -> Document:
        path = Path(path)
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            if "A" in image.getbands() or "transparency" in image.info:
                rgba = image.convert("RGBA")
                # Composite transparent pixels over white, as in the model input.
                rgb = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")
            if all(high - low <= 2 for low, high in rgb.getextrema()):
                raise ValueError(f"Image is blank: {path.name}.")

        content = self._image_text(path)
        tokens = re.findall(r"\S+", content)
        if not _meaningful(content) or (len(tokens) >= 8 and len(set(tokens)) == 1):
            raise ValueError(f"No meaningful content extracted from {path.name}.")
        metadata = {
            "source": path.name,
            "image_file": path.name,
            "type": "image_description",
            "vision_model": "SmolDocling",
            "timestamp": datetime.now().isoformat(),
            "quote": content,
            "pages": "1",
        }
        return Document(page_content=content, metadata=metadata)
