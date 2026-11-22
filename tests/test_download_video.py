"""Tests de src/download_video.py, sin red: el manifiesto versionado y la verificación por hash."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import download_video  # noqa: E402

CONTENT = b"video de prueba"
VIDEO = {
    "id": "clip", "file": "clip.mp4", "url": "https://example.com/clip.mp4", "author": "x", "license": "y",
    "sha256": hashlib.sha256(CONTENT).hexdigest(),
}


def fake_downloader(content: bytes = CONTENT):
    calls = []

    def download(url, target):
        calls.append(url)
        Path(target).write_bytes(content)

    return download, calls


def test_repo_manifest_is_valid():
    videos = download_video.load_manifest()
    assert videos
    for video in videos:
        assert len(video["sha256"]) == 64
        assert video["license"] and video["author"]


def test_load_manifest_rejects_missing_fields(tmp_path):
    path = tmp_path / "videos.json"
    path.write_text(json.dumps({"videos": [{"id": "a", "file": "a.mp4"}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="faltan"):
        download_video.load_manifest(path)


def test_downloads_and_verifies(tmp_path):
    download, calls = fake_downloader()
    assert download_video.ensure(VIDEO, tmp_path, verify_only=False, downloader=download) is None
    assert (tmp_path / "clip.mp4").read_bytes() == CONTENT
    # Si ya está y coincide, no vuelve a bajar.
    assert download_video.ensure(VIDEO, tmp_path, verify_only=False, downloader=download) is None
    assert len(calls) == 1


def test_rejects_wrong_hash_and_keeps_no_file(tmp_path):
    download, _ = fake_downloader(b"otro contenido")
    error = download_video.ensure(VIDEO, tmp_path, verify_only=False, downloader=download)
    assert "no coincide" in error
    assert not (tmp_path / "clip.mp4").exists()


def test_verify_only_reports_missing(tmp_path):
    assert "no está" in download_video.ensure(VIDEO, tmp_path, verify_only=True)


def test_video_without_url_asks_to_copy(tmp_path):
    video = {**VIDEO, "url": None, "source": "carpeta compartida del grupo"}
    assert "copialo" in download_video.ensure(video, tmp_path, verify_only=False)
