from __future__ import annotations

import logging
import mimetypes
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import markdown
from pypdf import PdfReader

from raglab.core import DocumentLoadError

logger = logging.getLogger(__name__)


class DocumentLoader(ABC):
    @abstractmethod
    def load(self, path: Path) -> tuple[str, dict[str, Any]]:
        pass

    @abstractmethod
    def supports(self, path: Path) -> bool:
        pass


class PDFLoader(DocumentLoader):
    def supports(self, path: Path) -> bool:
        return path.suffix.lower() == ".pdf"

    def load(self, path: Path) -> tuple[str, dict[str, Any]]:
        try:
            reader = PdfReader(str(path))
            text_parts = []
            metadata: dict[str, Any] = {
                "page_count": len(reader.pages),
                "title": None,
                "author": None,
            }

            if reader.metadata:
                metadata["title"] = reader.metadata.get("/Title")
                metadata["author"] = reader.metadata.get("/Author")

            for i, page in enumerate(reader.pages):
                try:
                    page_text = page.extract_text()
                    if page_text:
                        text_parts.append(page_text)
                except Exception as e:
                    logger.warning("Failed to extract text from page %d of %s: %s", i + 1, path, e)

            full_text = "\n\n".join(text_parts)
            if not full_text.strip():
                raise DocumentLoadError(
                    "No text content extracted from PDF",
                    source_path=str(path),
                    details={"page_count": len(reader.pages)},
                )

            return full_text, metadata

        except DocumentLoadError:
            raise
        except Exception as e:
            raise DocumentLoadError(
                f"Failed to load PDF: {e}",
                source_path=str(path),
                details={"error": str(e)},
            ) from e


class TextLoader(DocumentLoader):
    def __init__(self) -> None:
        self.encodings = ["utf-8", "utf-8-sig", "latin-1", "cp1252"]

    def supports(self, path: Path) -> bool:
        return path.suffix.lower() in {".txt", ".text", ".md", ".markdown"}

    def load(self, path: Path) -> tuple[str, dict[str, Any]]:
        content_bytes = path.read_bytes()

        for encoding in self.encodings:
            try:
                text = content_bytes.decode(encoding)
                return text, {"encoding": encoding}
            except UnicodeDecodeError:
                continue

        raise DocumentLoadError(
            "Failed to decode text file with any supported encoding",
            source_path=str(path),
            details={"tried_encodings": self.encodings},
        )


class MarkdownLoader(DocumentLoader):
    def __init__(self) -> None:
        self.md = markdown.Markdown(extensions=["meta", "toc", "tables", "fenced_code"])

    def supports(self, path: Path) -> bool:
        return path.suffix.lower() in {".md", ".markdown"}

    def load(self, path: Path) -> tuple[str, dict[str, Any]]:
        try:
            text = path.read_text(encoding="utf-8")

            self.md.reset()
            self.md.convert(text)

            metadata: dict[str, Any] = {}
            if hasattr(self.md, "Meta"):
                metadata["frontmatter"] = {
                    k: v[0] if len(v) == 1 else v for k, v in self.md.Meta.items()
                }

            if hasattr(self.md, "toc_tokens"):
                metadata["headings"] = self._extract_headings(self.md.toc_tokens)

            return text, metadata

        except Exception as e:
            raise DocumentLoadError(
                f"Failed to load Markdown: {e}",
                source_path=str(path),
                details={"error": str(e)},
            ) from e

    def _extract_headings(self, toc_tokens: list[Any]) -> list[dict[str, Any]]:
        headings: list[dict[str, Any]] = []
        for token in toc_tokens:
            if isinstance(token, list):
                for sub in token:
                    headings.extend(self._extract_headings([sub]))
            elif isinstance(token, tuple) and len(token) >= 3:
                level, name, anchor = token[0], token[1], token[2]
                headings.append({"level": level, "name": name, "anchor": anchor})
        return headings


class LoaderRegistry:
    def __init__(self) -> None:
        self._loaders: list[DocumentLoader] = [
            PDFLoader(),
            MarkdownLoader(),
            TextLoader(),
        ]

    def register(self, loader: DocumentLoader) -> None:
        self._loaders.insert(0, loader)

    def get_loader(self, path: Path) -> DocumentLoader | None:
        for loader in self._loaders:
            if loader.supports(path):
                return loader
        return None

    def load(self, path: Path) -> tuple[str, dict[str, Any]]:
        loader = self.get_loader(path)
        if loader is None:
            mime_type, _ = mimetypes.guess_type(str(path))
            raise DocumentLoadError(
                f"No loader available for file type: {mime_type or path.suffix}",
                source_path=str(path),
                details={"suffix": path.suffix, "mime_type": mime_type},
            )
        return loader.load(path)


_default_registry: LoaderRegistry | None = None


def get_default_registry() -> LoaderRegistry:
    global _default_registry
    if _default_registry is None:
        _default_registry = LoaderRegistry()
    return _default_registry
