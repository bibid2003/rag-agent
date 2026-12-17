"""Load documents from a folder and split them into overlapping chunks."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path

SUPPORTED = {".txt", ".md", ".pdf"}


@dataclass
class Chunk:
    id: str        # e.g. "setup.md#2" - used for citations
    source: str    # file path relative to the docs folder
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


def read_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader  # optional dependency, only needed for PDFs
        return "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def chunk_text(text: str, size: int = 120, overlap: int = 30) -> list[str]:
    """Split text into windows of `size` words, each overlapping the last by `overlap` words.

    Overlap stops an answer being cut in half at a chunk boundary.
    """
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    words = text.split()
    if not words:
        return []
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, max(len(words) - overlap, 1), step)]


def load_documents(folder: str | Path, size: int = 120, overlap: int = 30) -> list[Chunk]:
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"No such folder: {folder}")
    chunks: list[Chunk] = []
    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() not in SUPPORTED or not path.is_file():
            continue
        source = path.relative_to(folder).as_posix()
        for n, piece in enumerate(chunk_text(read_file(path), size, overlap)):
            chunks.append(Chunk(id=f"{source}#{n}", source=source, text=piece))
    return chunks
