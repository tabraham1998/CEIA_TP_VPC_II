"""Tests de src/download_external_images.py, sin red: el manifiesto y la verificación por contenido del JPEG."""
from __future__ import annotations

import hashlib
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import download_external_images as dei  # noqa: E402
from download_video import ensure  # noqa: E402


def jpeg_bytes(seed: int = 0) -> bytes:
    pixels = np.random.default_rng(seed).integers(0, 256, (16, 16, 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


def with_segment(jpeg: bytes, marker: int, payload: bytes) -> bytes:
    """Inserta un segmento justo después de SOI, como hace un CDN que reescribe metadatos."""
    segment = bytes([0xFF, marker]) + (len(payload) + 2).to_bytes(2, "big") + payload
    return jpeg[:2] + segment + jpeg[2:]


def entry_for(content: bytes, tmp_path: Path) -> dict:
    reference = tmp_path / "referencia.jpg"
    reference.write_bytes(content)
    return {
        "id": "foto", "file": "foto.jpg", "url": "https://example.com/foto.jpg", "author": "x", "license": "y",
        "expected_class": "CARDBOARD", "sha256": hashlib.sha256(content).hexdigest(),
        "content_sha256": dei.jpeg_content_sha256(reference),
    }


def downloader(content: bytes):
    def download(url, target):
        Path(target).write_bytes(content)

    return download


def test_repo_manifest_has_content_hashes():
    for image in dei.load_manifest():
        assert len(image["content_sha256"]) == 64


def test_content_hash_ignores_metadata_order(tmp_path):
    base = jpeg_bytes()
    a = with_segment(with_segment(base, 0xED, b"autora"), 0xED, b"agencia")
    b = with_segment(with_segment(base, 0xED, b"agencia"), 0xED, b"autora")
    pa, pb = tmp_path / "a.jpg", tmp_path / "b.jpg"
    pa.write_bytes(a)
    pb.write_bytes(b)
    assert hashlib.sha256(a).digest() != hashlib.sha256(b).digest()
    assert dei.jpeg_content_sha256(pa) == dei.jpeg_content_sha256(pb)


def test_content_hash_detects_other_pixels(tmp_path):
    pa, pb = tmp_path / "a.jpg", tmp_path / "b.jpg"
    pa.write_bytes(jpeg_bytes(0))
    pb.write_bytes(jpeg_bytes(1))
    assert dei.jpeg_content_sha256(pa) != dei.jpeg_content_sha256(pb)


def test_content_hash_rejects_non_jpeg(tmp_path):
    path = tmp_path / "x.jpg"
    path.write_bytes(b"no es un jpeg")
    assert dei.jpeg_content_sha256(path) is None


def test_ensure_accepts_download_with_reordered_metadata(tmp_path):
    original = with_segment(jpeg_bytes(), 0xE1, b"Exif original")
    entry = entry_for(original, tmp_path)
    served = with_segment(jpeg_bytes(), 0xE1, b"Exif reescrito por el CDN")
    dest = tmp_path / "dest"
    assert ensure(entry, dest, verify_only=False, downloader=downloader(served), matches=dei.matches_image) is None
    assert (dest / "foto.jpg").read_bytes() == served
    assert ensure(entry, dest, verify_only=True, matches=dei.matches_image) is None


def test_ensure_rejects_download_with_other_pixels(tmp_path):
    entry = entry_for(jpeg_bytes(0), tmp_path)
    dest = tmp_path / "dest"
    error = ensure(entry, dest, verify_only=False, downloader=downloader(jpeg_bytes(1)), matches=dei.matches_image)
    assert "no coincide" in error
    assert not (dest / "foto.jpg").exists()
