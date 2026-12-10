import re
from bisect import bisect_right
from collections import Counter
from collections.abc import Iterator
from uuid import NAMESPACE_URL, uuid5

from tiktoken import Encoding

from .models import Chunk, DocumentBundle


def byte_encoding() -> Encoding:
    return Encoding(
        name="slcm-utf8",
        pat_str=r"(?s).",
        mergeable_ranks={bytes([byte]): byte for byte in range(256)},
        special_tokens={},
    )


def _split_block(
    text: str, encoding: Encoding, size: int, overlap: int
) -> Iterator[str]:
    tokens = encoding.encode_ordinary(text)
    _, offsets = encoding.decode_with_offsets(tokens)
    offsets.append(len(text))
    paragraph_ends = [match.end() for match in re.finditer(r"\n\s*\n", text)]

    start = 0
    while start < len(tokens):
        end = min(start + size, len(tokens))
        if end < len(tokens):
            paragraph = bisect_right(paragraph_ends, offsets[end]) - 1
            if paragraph >= 0:
                boundary = bisect_right(offsets, paragraph_ends[paragraph]) - 1
                if boundary > start + max(overlap, size // 2):
                    end = min(end, boundary)

        # Multiple tokens can start within one Unicode code point.
        while end < len(tokens) and offsets[end - 1] == offsets[end]:
            end -= 1
        excerpt = text[offsets[start] : offsets[end]].strip()
        if excerpt:
            yield excerpt

        if end == len(tokens):
            break
        start = max(start + 1, end - overlap)
        while offsets[start] == offsets[start - 1]:
            start += 1


def chunk_document(
    bundle: DocumentBundle, encoding: Encoding, *, size: int = 500, overlap: int = 75
) -> list[Chunk]:
    if size < 8 or not 0 <= overlap <= size - 4:
        raise ValueError(
            "Chunk size must be at least 8 and leave at least 4 tokens without overlap."
        )

    chunks = []
    indexes = Counter()
    for block in bundle.blocks:
        locator_key = block.locator.model_dump_json()
        for excerpt in _split_block(block.text, encoding, size, overlap):
            index = indexes[locator_key]
            indexes[locator_key] += 1
            key = f"slcm:{bundle.document_id}:{bundle.version}:{locator_key}:{index}"
            chunks.append(
                Chunk(
                    chunk_id=uuid5(NAMESPACE_URL, key),
                    document_id=bundle.document_id,
                    version=bundle.version,
                    title=bundle.title,
                    locator=block.locator,
                    excerpt=excerpt,
                    category=bundle.category,
                    department=bundle.department,
                    academic_year=bundle.academic_year,
                )
            )
    return chunks
