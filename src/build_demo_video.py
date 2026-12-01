#!/usr/bin/env python3
"""Monta la edición de la demo (T4.7) con el formato de la demo de Tomás: una diapositiva por escena, con el título
arriba, `Yolo11s` y `Yolo11s + sam-b` lado a lado y, abajo de cada video, el panel de métricas.

Dos pasos, desde la raíz del repo:

    # 1) una sola vez: fondo de la diapositiva sin texto, a partir de un cuadro de la demo de Tomás
    python src/build_demo_video.py background --reference <cuadro-1920x1080.png>

    # 2) la edición, con los .mp4 anotados de `src/predict_video.py` (<escena>-yolo11s.mp4 y <escena>-yolo11s-seg.mp4)
    python src/build_demo_video.py build --work <carpeta> --tomas <demo-de-tomas.mp4> --audio <música> --out demo.mp4

Las escenas, sus tiempos y sus títulos viven en `SCENES` y siguen la demo de Tomás (72,8 s). La escena de la cinta con
un producto a la vez se reemplaza por el video real propio (T4.2). La escena 1 (objetos generados por IA) no tiene
video fuente en el repo: se recorta de la demo de Tomás (`--tomas`) y se le agrega el mismo panel. La música (`--audio`)
no se versiona; sin ella, el video sale sin audio. Salida: 1920x1080 a 30 cuadros por segundo, con `ffmpeg` (el del
sistema o el de `imageio-ffmpeg`).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predict_video import draw_panel, load_metrics, metric_lines  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "results" / "E3"
BACKGROUND = REPO_ROOT / "docs" / "presentacion-demo" / "fondo-diapositiva.png"
CANVAS = (1920, 1080)
FPS = 30
# Posición de los dos videos en la diapositiva (x1, y1, x2, y2), igual que en la demo de Tomás.
TILES = ((33, 423, 926, 925), (994, 423, 1887, 925))
LABELS = (("Yolo11s", 500), ("Yolo11s + sam-b", 1427))
MODELS = ("yolo11s", "yolo11s-seg")
BENCH = {"yolo11s": "benchmark-comparacion-a-yolo11s", "yolo11s-seg": "benchmark-comparacion-a-yolo11s-seg"}
FONTS = ("/System/Library/Fonts/Supplemental/Futura.ttc", "/System/Library/Fonts/Avenir.ttc",
         "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")

# Escenas en el orden de la demo de Tomás. `start` y `dur` en segundos (del video anotado, o de la demo de Tomás para
# `kind: tomas`). La escena 2 reemplaza a la cinta con un producto a la vez por el video real propio.
REAL = "propio-repasador-20261123"
SCENES = [
    {"kind": "tomas", "title": ["PRIMERA PRUEBA CON OBJETOS GENERADOS POR IA"], "start": 0.0, "dur": 20.1},
    {"kind": "tiles", "name": REAL, "title": ["PRUEBA MODELOS CON UN VIDEO REAL", "SOBRE UN REPASADOR"], "start": 0.0,
     "dur": 17.6},
    {"kind": "tiles", "name": "cinta2", "title": ["PRUEBA MODELOS CON FLUJO ESPACIADO DE VARIOS", "OBJETOS SOBRE CINTA TRANSPORTADORA"],
     "start": 0.0, "dur": 16.7},
    {"kind": "tiles", "name": "cinta3", "title": ["PRUEBA MODELOS CON FLUJO CONTINUO DE OBJETOS", "SOBRE CINTA TRANSPORTADORA"],
     "start": 0.0, "dur": 18.4},
]


def find_ffmpeg() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def font(size: int):
    from PIL import ImageFont

    for path in FONTS:
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def benchmark_fps(model: str, results_dir: Path = RESULTS) -> float:
    path = results_dir / f"{BENCH[model]}.json"
    return float(json.loads(path.read_text(encoding="utf-8"))["metrics"]["fps"])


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


def make_background(reference: Path, out: Path = BACKGROUND) -> None:
    """Fondo de la diapositiva: un cuadro de la demo de Tomás con el título y las etiquetas borrados (inpainting)."""
    import cv2

    img = cv2.imread(str(reference))
    if img is None or img.shape[:2] != (CANVAS[1], CANVAS[0]):
        raise ValueError(f"{reference} tiene que ser una imagen de {CANVAS[0]}x{CANVAS[1]}")
    mask = np.zeros(img.shape[:2], np.uint8)
    for y1, y2, x1, x2 in ((85, 240, 190, 1730), (295, 385, 380, 1660)):
        region = img[y1:y2, x1:x2]
        bright = (region.min(axis=2) > 200).astype(np.uint8) * 255
        mask[y1:y2, x1:x2] = cv2.dilate(bright, np.ones((9, 9), np.uint8))
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), cv2.inpaint(img, mask, 9, cv2.INPAINT_TELEA))


def slide(background: np.ndarray, title: list[str], left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Una diapositiva: fondo, título (centrado), etiquetas de los modelos y los dos videos."""
    from PIL import Image, ImageDraw

    img = Image.fromarray(background[:, :, ::-1])
    draw = ImageDraw.Draw(img)
    big, small = font(58), font(46)
    top = 160 - 35 * (len(title) - 1)
    for i, line in enumerate(title):
        draw.text((CANVAS[0] // 2, top + 70 * i), line, fill=(255, 255, 255), font=big, anchor="mm")
    for text, cx in LABELS:
        draw.text((cx, 340), text, fill=(255, 255, 255), font=small, anchor="mm")
    out = np.array(img)[:, :, ::-1].copy()
    for (x1, y1, x2, y2), frame in zip(TILES, (left, right)):
        out[y1:y2, x1:x2] = fit(frame, (x2 - x1, y2 - y1))
    return out


def with_panel(frame: np.ndarray, model: str) -> np.ndarray:
    """Panel para un video ya procesado: mAP de `results/` y FPS del benchmark (no se midieron en ese video)."""
    scale = 1.2 * max(frame.shape[:2]) / 1280
    lines = metric_lines(load_metrics(model), benchmark_fps(model), fps_label="FPS (benchmark)")
    return draw_panel(frame, lines, scale)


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


def tomas_tiles(path: Path, start: float, count: int):
    """Los dos videos de una escena de la demo de Tomás, recortados de su diapositiva y con el panel agregado."""
    for frame in read_frames(path, start, count, FPS):
        (a, b, c, d), (e, f, g, h) = TILES
        yield with_panel(frame[b:d, a:c], MODELS[0]), with_panel(frame[f:h, e:g], MODELS[1])


def build(work: Path, out: Path, tomas: Path | None = None, audio: Path | None = None, scenes=SCENES) -> float:
    import cv2

    if not BACKGROUND.is_file():
        raise FileNotFoundError(f"falta {BACKGROUND}: generalo con `build_demo_video.py background`")
    background = cv2.imread(str(BACKGROUND))
    sources = {}
    for i, scene in enumerate(scenes):  # se verifican todas las entradas antes de abrir ffmpeg
        if scene["kind"] == "tomas":
            if tomas is None or not tomas.is_file():
                raise FileNotFoundError("falta la demo de Tomás (--tomas) para la escena 1")
            sources[i] = [tomas]
        else:
            sources[i] = [work / f"{scene['name']}-{m}.mp4" for m in MODELS]
            for p in sources[i]:
                if not p.is_file():
                    raise FileNotFoundError(f"falta {p}")
    out.parent.mkdir(parents=True, exist_ok=True)
    total = sum(int(s["dur"] * FPS) for s in scenes) / FPS
    cmd = [find_ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s",
           f"{CANVAS[0]}x{CANVAS[1]}", "-r", str(FPS), "-i", "-"]
    if audio:
        cmd += ["-i", str(audio), "-af", f"afade=t=out:st={total - 1.5:.2f}:d=1.5", "-c:a", "aac", "-b:a", "192k"]
    else:
        cmd += ["-an"]
    cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", "-t", f"{total:.2f}",
            "-movflags", "+faststart", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for i, scene in enumerate(scenes):
            count = int(scene["dur"] * FPS)
            if scene["kind"] == "tomas":
                pairs = tomas_tiles(sources[i][0], scene["start"], count)
            else:
                pairs = zip(*(read_frames(p, scene["start"], count, FPS) for p in sources[i]))
            for left, right in pairs:
                proc.stdin.write(slide(background, scene["title"], left, right).tobytes())
    finally:
        proc.stdin.close()
        proc.wait()
    if proc.returncode:
        raise RuntimeError(f"ffmpeg terminó con código {proc.returncode}")
    return total


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Monta la edición de la demo (T4.7).")
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("background", help="genera el fondo de la diapositiva desde un cuadro de la demo de Tomás")
    b.add_argument("--reference", type=Path, required=True, help="cuadro PNG de 1920x1080 con una diapositiva")
    m = sub.add_parser("build", help="arma la edición")
    m.add_argument("--work", type=Path, required=True, help="carpeta con <escena>-<modelo>.mp4")
    m.add_argument("--tomas", type=Path, help="la demo de Tomás (de ahí sale la escena 1)")
    m.add_argument("--audio", type=Path, help="música de fondo (sin versionar)")
    m.add_argument("--out", type=Path, default=REPO_ROOT / "runs" / "video" / "demo.mp4")
    args = parser.parse_args(argv)
    try:
        if args.command == "background":
            make_background(args.reference)
            print(f"Fondo en {BACKGROUND}")
            return 0
        seconds = build(args.work, args.out, args.tomas, args.audio)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Demo de {seconds:.1f} s en {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
