#!/usr/bin/env python3
"""Monta la edición de la demo (T4.7): `yolo11s` y `yolo11s-seg` lado a lado, un tramo por escena.

Uso (desde la raíz del repo), con los videos anotados que genera `src/predict_video.py`:

    python src/build_demo_video.py --work <carpeta con los .mp4 anotados> --out runs/video/demo.mp4

La carpeta de trabajo tiene, por escena, `<escena>-yolo11s.mp4` y `<escena>-yolo11s-seg.mp4`. Las escenas, su orden,
sus tiempos y sus títulos viven en `SCENES` y siguen `docs/presentacion-demo/guion-demo.md`. Cada tramo lleva un título
arriba y los dos modelos con su panel de métricas.

El video sale sin audio (la demo se narra en vivo), a 30 cuadros por segundo y 1920x1080, con `ffmpeg` (el del
sistema o el del paquete `imageio-ffmpeg`).
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

REPO_ROOT = Path(__file__).resolve().parents[1]
CANVAS = (1920, 1080)
TILE = (960, 540)
FPS = 30
HEADER = 150
MODELS = ("yolo11s", "yolo11s-seg")

# Escenas en el orden del guion. `start` y `dur` en segundos del video de salida. Las dos primeras son del video real
# propio (T4.2), en tramos distintos. Con `--speed 1` de `predict_video.py`, el segundo de salida es el de la grabación.
REAL = "propio-repasador-20261123"
SCENES = [
    {"name": REAL, "title": "Escena 1 · Video real propio: objetos de las seis clases sobre un repasador", "start": 0.0,
     "dur": 20.0},
    {"name": REAL, "title": "Escena 2 · Video real propio: de a uno y luego varios objetos juntos", "start": 56.0, "dur": 20.0},
    {"name": "cinta2", "title": "Escena 3 · Cinta transportadora (IA): dos productos a la vez", "start": 0.0, "dur": 20.0},
    {"name": "cinta3", "title": "Escena 4 · Cinta transportadora (IA): flujo continuo de residuos", "start": 0.0, "dur": 20.0},
]


def find_ffmpeg() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def fit(frame: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Achica `frame` para que entre en `size` sin deformarlo, centrado sobre fondo oscuro."""
    import cv2

    w, h = size
    fh, fw = frame.shape[:2]
    k = min(w / fw, h / fh)
    nw, nh = int(fw * k), int(fh * k)
    canvas = np.full((h, w, 3), (30, 30, 30), dtype=np.uint8)
    x0, y0 = (w - nw) // 2, (h - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
    return canvas


def header(title: str) -> np.ndarray:
    """Franja superior con el título de la escena (PIL, para que se vean las tildes)."""
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (CANVAS[0], HEADER), (20, 20, 20))
    draw = ImageDraw.Draw(img)
    font = None
    for path in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(path).is_file():
            font = ImageFont.truetype(path, 44)
            break
    draw.text((40, 50), title, fill=(240, 240, 240), font=font or ImageFont.load_default())
    return np.array(img)[:, :, ::-1].copy()


def compose(title: str, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    canvas = np.full((CANVAS[1], CANVAS[0], 3), (20, 20, 20), dtype=np.uint8)
    canvas[:HEADER] = header(title)
    y = HEADER + (CANVAS[1] - HEADER - TILE[1]) // 2
    canvas[y:y + TILE[1], :TILE[0]] = fit(left, TILE)
    canvas[y:y + TILE[1], TILE[0]:] = fit(right, TILE)
    canvas[y:y + TILE[1], TILE[0] - 1:TILE[0] + 1] = (200, 200, 200)
    return canvas


def read_frames(path: Path, start: float, count: int, out_fps: int):
    """Entrega `count` cuadros a `out_fps` desde el segundo `start` del video (repite o salta cuadros si hace falta)."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or out_fps
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    last = None
    for i in range(count):
        index = min(int((start + i / out_fps) * src_fps), total - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        if ok:
            last = frame
        if last is None:
            break
        yield last
    cap.release()


def build(work: Path, out: Path, scenes=SCENES) -> float:
    out.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = find_ffmpeg()
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{CANVAS[0]}x{CANVAS[1]}",
           "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    frames = 0
    try:
        for scene in scenes:
            paths = [work / f"{scene['name']}-{m}.mp4" for m in MODELS]
            for p in paths:
                if not p.is_file():
                    raise FileNotFoundError(f"falta {p}")
            count = int(scene["dur"] * FPS)
            readers = [read_frames(p, scene["start"], count, FPS) for p in paths]
            for left, right in zip(*readers):
                proc.stdin.write(compose(scene["title"], left, right).tobytes())
                frames += 1
    finally:
        proc.stdin.close()
        proc.wait()
    if proc.returncode:
        raise RuntimeError(f"ffmpeg terminó con código {proc.returncode}")
    return frames / FPS


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Monta la edición de la demo (T4.7).")
    parser.add_argument("--work", type=Path, required=True, help="carpeta con <escena>-<modelo>.mp4")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "runs" / "video" / "demo.mp4")
    args = parser.parse_args(argv)
    try:
        seconds = build(args.work, args.out)
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Demo de {seconds:.1f} s en {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
