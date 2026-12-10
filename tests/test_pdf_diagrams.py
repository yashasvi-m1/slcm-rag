from hashlib import sha256
from pathlib import Path

import pytest

pytest.importorskip("pypdfium2")
pytest.importorskip("httpx")

from PIL import Image  # noqa: E402

from slcm_rag.pdf_diagrams import DiagramDescription, build_pdf_bundle  # noqa: E402


def test_selected_diagram_pages_keep_the_original_pdf_locator(tmp_path: Path):
    path = tmp_path / "synthetic.pdf"
    with (
        Image.new("RGB", (160, 120), "white") as first,
        Image.new("RGB", (160, 120), "blue") as second,
    ):
        first.save(path, save_all=True, append_images=[second])

    images = []

    def describe(image: bytes) -> list[DiagramDescription]:
        assert image.startswith(b"\x89PNG\r\n\x1a\n")
        images.append(image)
        return [
            DiagramDescription(
                title="Workflow",
                description="The Registrar sends the form to the department.",
            )
        ]

    bundle = build_pdf_bundle(path, describe, pages=[2])

    assert len(images) == 1
    assert bundle.sha256 == sha256(path.read_bytes()).hexdigest()
    assert len(bundle.blocks) == 1
    assert bundle.blocks[0].locator.page == 2
    assert bundle.blocks[0].block_id == "page-2-diagram-1"
    assert bundle.blocks[0].text.startswith("Gemini diagram description: Workflow\n")

    with pytest.raises(ValueError, match="Select PDF pages from 1 to 2"):
        build_pdf_bundle(path, describe, pages=[3])
    assert len(images) == 1
