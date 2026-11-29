"""Run and score the 10 answerable and 5 unanswerable Manual Desk questions."""

import argparse
import json
import re
import time
from pathlib import Path

import ollama

from forgefield.manualdesk.documents import DocumentProcessor
from forgefield.manualdesk.manual_index import (
    DEFAULT_CHAT_MODEL,
    DEFAULT_EMBEDDING,
    DocumentRAG,
    VectorSettings,
    citation_for,
    final_answer_text,
)


ABSTENTION = re.compile(
    r"未(?:提供|提到|提及|注明|说明|规定|给出|找到|包含|记载|标明)|没有(?:信息|.*?资料|提到|提及|说明|给出|提供|记录|规定|包含|找到)|"
    r"无法(?:确定|判断|回答|从)|资料中(?:没有|无)|未见|找不到|未在.*?(?:找到|给出|提及|说明)|"
    r"not (?:present|provided|specified|stated|mentioned|available|in the)|cannot (?:determine|answer|find)",
    flags=re.IGNORECASE,
)


def score(case: dict, answer: str, citations: list[dict]) -> tuple[bool, bool]:
    """Score the predeclared answer facts and the verbatim citation independently."""
    answer = final_answer_text(answer)
    patterns = case["answers"]
    if not patterns:
        return bool(ABSTENTION.search(answer)), False
    expected = re.sub(r"\s+", "", case["passage"])
    cited = any(
        str(item.get("file", "")).replace("\\", "/").rsplit("/", 1)[-1] == case["source"]
        and expected in re.sub(r"\s+", "", item.get("quote", ""))
        for item in citations
    )
    return all(re.search(pattern, answer, flags=re.IGNORECASE) for pattern in patterns), cited


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, default=Path("fixtures"))
    parser.add_argument("--model", default=DEFAULT_CHAT_MODEL)
    parser.add_argument("--embedding", default=DEFAULT_EMBEDDING)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.fixtures.resolve()
    suite = json.loads((root / "qa/manual-questions.json").read_text(encoding="utf-8"))
    if args.output.exists():
        parser.error("Choose a new output file for this attempt.")

    processor = DocumentProcessor(device="cpu")
    chunks = [chunk for name in suite["corpus"] for chunk in processor.process_document(root / name)]
    catalog = DocumentRAG(args.embedding, args.model, VectorSettings(chroma_directory=""))
    catalog.build(chunks)
    attempts = []
    for case in suite["questions"]:
        start = time.perf_counter()
        result = catalog.answer_from_index(case["question"])
        answer = str(result.get("result", "")).strip()
        citations = result.get("citations")
        if citations is None:
            citations = [citation_for(chunk) for chunk in result.get("source_documents", [])[:2]]
        correct, cited = score(case, answer, citations)
        row = {
            "id": case["id"], "question": case["question"], "answerable": bool(case["answers"]),
            "answer": answer, "citations": citations, "correct": correct, "citation_hit": cited,
            "seconds": round(time.perf_counter() - start, 3),
        }
        if "error" in result:
            row["error"] = str(result["error"])
        attempts.append(row)
        print(f"{row['id']}  correct={correct}  citation={cited}  {row['seconds']:.2f}s", flush=True)

    answerable = [row for row in attempts if row["answerable"]]
    unanswerable = [row for row in attempts if not row["answerable"]]
    result = {
        "model": args.model, "embedding": args.embedding, "corpus": suite["corpus"],
        "installed_models": {entry.model: entry.digest for entry in ollama.list().models},
        "summary": {
            "answerable_correct": sum(row["correct"] for row in answerable),
            "answerable_total": len(answerable),
            "citation_hits": sum(row["citation_hit"] for row in answerable),
            "unanswerable_abstentions": sum(row["correct"] for row in unanswerable),
            "unanswerable_total": len(unanswerable),
            "non_abstaining_answers_to_unanswerable_questions": sum(
                bool(row["answer"]) and not row["correct"] for row in unanswerable
            ),
            "errors": sum("error" in row for row in attempts),
        },
        "attempts": attempts,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps(result["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
