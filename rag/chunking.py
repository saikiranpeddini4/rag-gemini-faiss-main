"""Semantic chunking.

Algorithm
---------
1. Split text into sentences.
2. Embed every sentence together with `buffer_size` neighbours on each side
   (a sliding window gives smoother, less noisy similarity signals).
3. Compute the cosine distance between consecutive windows.
4. Place a breakpoint wherever the distance is above the `breakpoint_percentile`
   percentile -> topic shifts become chunk boundaries.
5. Enforce size limits: merge tiny groups, split oversized ones.
6. Optionally prepend `overlap_sentences` sentences of the previous chunk for context.
"""
from __future__ import annotations

import re
from typing import Callable

import numpy as np

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_PARA_SPLIT = re.compile(r"\n\s*\n")

EmbedFn = Callable[[list[str]], np.ndarray]  # must return L2-normalised rows


def _chars(sentences: list[str]) -> int:
    return sum(len(s) for s in sentences) + max(len(sentences) - 1, 0)


def split_sentences(text: str, max_chars: int = 1800) -> list[str]:
    sentences: list[str] = []
    for para in _PARA_SPLIT.split(text):
        para = re.sub(r"\s+", " ", para).strip()
        if not para:
            continue
        for s in _SENT_SPLIT.split(para):
            s = s.strip()
            if not s:
                continue
            while len(s) > max_chars:  # hard-split pathological sentences
                cut = s.rfind(" ", 0, max_chars)
                cut = cut if cut > 0 else max_chars
                sentences.append(s[:cut].strip())
                s = s[cut:].strip()
            if s:
                sentences.append(s)
    return sentences


class SemanticChunker:
    def __init__(
        self,
        embed_fn: EmbedFn,
        *,
        breakpoint_percentile: float = 90.0,
        buffer_size: int = 1,
        min_chunk_chars: int = 300,
        max_chunk_chars: int = 1800,
        overlap_sentences: int = 1,
    ):
        self.embed_fn = embed_fn
        self.percentile = breakpoint_percentile
        self.buffer = buffer_size
        self.min_chars = min_chunk_chars
        self.max_chars = max_chunk_chars
        self.overlap = overlap_sentences

    # ------------------------------------------------------------------ public
    def split(self, text: str) -> list[str]:
        sentences = split_sentences(text, self.max_chars)
        if not sentences:
            return []
        if len(sentences) < 3:
            return [" ".join(sentences)]
        groups = self._semantic_groups(sentences)
        groups = self._enforce_sizes(groups)
        return self._render(groups)

    # ------------------------------------------------------------------ internals
    def _semantic_groups(self, sentences: list[str]) -> list[list[str]]:
        n, b = len(sentences), self.buffer
        windows = [" ".join(sentences[max(0, i - b) : min(n, i + b + 1)]) for i in range(n)]
        emb = self.embed_fn(windows)
        distances = 1.0 - np.einsum("ij,ij->i", emb[:-1], emb[1:])
        threshold = np.percentile(distances, self.percentile)

        groups: list[list[str]] = []
        current = [sentences[0]]
        for i, d in enumerate(distances):
            if d > threshold:
                groups.append(current)
                current = []
            current.append(sentences[i + 1])
        groups.append(current)
        return groups


    def _enforce_sizes(self, groups: list[list[str]]) -> list[list[str]]:
        """Enforce chunk size limits while preserving every sentence."""

        # First split any oversized semantic groups.
        sized: list[list[str]] = []

        for group in groups:
            current: list[str] = []

            for sentence in group:
                if current and _chars(current + [sentence]) > self.max_chars:
                    sized.append(current)
                    current = []

                current.append(sentence)

            if current:
                sized.append(current)

        # Merge undersized groups with the next group when possible.
        merged: list[list[str]] = []
        pending: list[str] = []

        for group in sized:
            if not pending:
                pending = group.copy()
                continue

            if (
                _chars(pending) < self.min_chars
                and _chars(pending + group) <= self.max_chars
            ):
                pending.extend(group)
            else:
                merged.append(pending)
                pending = group.copy()

        if pending:
            merged.append(pending)

        # Merge a final undersized chunk backward if it fits.
        if (
            len(merged) > 1
            and _chars(merged[-1]) < self.min_chars
            and _chars(merged[-2] + merged[-1]) <= self.max_chars
        ):
            merged[-2].extend(merged[-1])
            merged.pop()

        return merged


    def _render(self, groups: list[list[str]]) -> list[str]:
        chunks = []
        for i, g in enumerate(groups):
            prefix = groups[i - 1][-self.overlap :] if (i > 0 and self.overlap > 0) else []
            chunks.append(" ".join(prefix + g))
        return chunks

# ============================================================================
# Additional chunking strategies
# ============================================================================

def _validate_chunk_options(chunk_size: int, chunk_overlap: int) -> None:
    if chunk_size < 1:
        raise ValueError("chunk_size must be greater than zero.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")


def fixed_chunks(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 75,
) -> list[str]:
    """Split text into fixed character-sized chunks with overlap."""
    _validate_chunk_options(chunk_size, chunk_overlap)

    text = text.strip()
    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end == len(text):
            break

        start = end - chunk_overlap

    return chunks


def recursive_chunks(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 75,
) -> list[str]:
    """Split text using paragraph, line, sentence, and word boundaries."""
    _validate_chunk_options(chunk_size, chunk_overlap)

    text = text.strip()
    if not text:
        return []

    separators = ["\n\n", "\n", ". ", " ", ""]
    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        if end < len(text):
            minimum = start + int(chunk_size * 0.5)
            selected = None

            # Prefer the strongest available boundary.
            for separator in separators:
                position = text.rfind(separator, minimum, end)

                if position > start:
                    selected = position + len(separator)
                    break

            if selected is not None:
                end = selected

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        next_start = max(start + 1, end - chunk_overlap)

        # Avoid starting in the middle of a word.
        if next_start > 0 and next_start < len(text):
            while next_start < len(text) and not text[next_start].isspace():
                next_start += 1

        start = next_start

    return chunks


def token_chunks(
    text: str,
    chunk_size: int = 120,
    chunk_overlap: int = 20,
) -> list[str]:
    """Split by tokens using tiktoken when installed; otherwise approximate.

    The fallback estimates approximately four characters per token.
    """
    _validate_chunk_options(chunk_size, chunk_overlap)

    text = text.strip()
    if not text:
        return []

    try:
        import tiktoken

        encoding = tiktoken.get_encoding("cl100k_base")
        tokens = encoding.encode(text)

        chunks = []
        start = 0

        while start < len(tokens):
            end = min(start + chunk_size, len(tokens))
            chunk = encoding.decode(tokens[start:end]).strip()

            if chunk:
                chunks.append(chunk)

            if end == len(tokens):
                break

            start = end - chunk_overlap

        return chunks

    except ImportError:
        # No additional dependency required.
        return fixed_chunks(
            text,
            chunk_size=chunk_size * 4,
            chunk_overlap=chunk_overlap * 4,
        )


def markdown_chunks(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 75,
) -> list[str]:
    """Split Markdown by headings and retain heading context in each chunk."""
    _validate_chunk_options(chunk_size, chunk_overlap)

    text = text.strip()
    if not text:
        return []

    heading_pattern = re.compile(r"^(#{1,3})\s+(.+?)\s*$")

    sections = []
    heading_stack = []
    current_lines = []

    def save_section():
        content = "\n".join(current_lines).strip()
        if content:
            sections.append((list(heading_stack), content))

    for line in text.splitlines():
        match = heading_pattern.match(line)

        if match:
            save_section()
            current_lines.clear()

            level = len(match.group(1))
            heading = match.group(2).strip()

            heading_stack[:] = heading_stack[:level - 1]
            heading_stack.append(heading)
        else:
            current_lines.append(line)

    save_section()

    if not sections:
        return recursive_chunks(text, chunk_size, chunk_overlap)

    chunks = []

    for headings, content in sections:
        heading_context = " > ".join(headings)
        prefix = f"Section: {heading_context}\n\n" if heading_context else ""

        available_size = max(1, chunk_size - len(prefix))

        content_chunks = recursive_chunks(
            content,
            chunk_size=available_size,
            chunk_overlap=min(chunk_overlap, available_size - 1),
        )

        for chunk in content_chunks:
            chunks.append(prefix + chunk)

    return chunks
