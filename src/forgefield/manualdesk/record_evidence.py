"""Read a verbatim passage from a named Markdown record for an investigation."""

import re
from pathlib import Path


def mentions(text: str, identifier: str) -> bool:
    """Match a whole site, equipment, or event identifier, including in Chinese text."""
    pattern = rf"(?<![A-Za-z0-9_-]){re.escape(identifier)}(?![A-Za-z0-9_-])"
    return re.search(pattern, text, flags=re.IGNORECASE) is not None


def _section_range(lines: list[str], source: str, section: str | None) -> tuple[int, int]:
    if section is None:
        return 0, len(lines)
    headings = [
        (number, len(match[1]), match[2].strip())
        for number, line in enumerate(lines)
        if (match := re.match(r"^(#{1,6})\s+(.+)$", line))
    ]
    selected = [(number, level) for number, level, title in headings if title == section]
    if len(selected) != 1:
        raise ValueError(f"记录 {source} 缺少唯一的章节「{section}」。")
    number, level = selected[0]
    return number + 1, next((row for row, depth, _ in headings if row > number and depth <= level), len(lines))


def quote_record(
    path: Path, source: str, identifiers: tuple[str, ...], section: str | None = None, *,
    identity_section: str | None = None, disallowed: tuple[str, ...] = (),
) -> dict:
    """Verify a record's identifiers and return the quoted text and its line range."""
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    start, end = _section_range(lines, source, section)
    scope_start, scope_end = _section_range(lines, source, identity_section or section)
    scope = "\n".join(lines[scope_start:scope_end])
    missing = [identifier for identifier in identifiers if not mentions(scope, identifier)]
    if missing:
        raise ValueError(f"记录 {source} 缺少标识 {', '.join(missing)}。")
    evidence_text = scope + "\n" + "\n".join(lines[start:end])
    confused = [identifier for identifier in disallowed if mentions(evidence_text, identifier)]
    if confused:
        raise ValueError(f"记录 {source} 的引用范围包含冲突标识 {', '.join(confused)}。")
    while start < end and not lines[start].strip():
        start += 1
    while end > start and not lines[end - 1].strip():
        end -= 1
    if start == end:
        raise ValueError(f"记录 {source} 没有可引用的文字。")
    return {
        "file": source, "section": section, "start_line": start + 1, "end_line": end,
        "quote": "\n".join(lines[start:end]),
    }
