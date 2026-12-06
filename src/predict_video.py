#!/usr/bin/env python3
"""Pasa un modelo de detección o segmentación por un video y escribe un `.mp4` anotado (T4.3).

Uso (desde la raíz del repo, con los videos bajados por `src/download_video.py`):

    python src/predict_video.py --video propio-repasador-20261123 --weights <pesos.pt>
    python src/predict_video.py --video data/videos/x.mp4 --weights <pesos.pt> --speed 0.5 --out salida.mp4

Por cada cuadro:
1. Corre el modelo (`imgsz` 416 por defecto, la resolución de entrenamiento).
2. Descarta las cajas que cubren casi todo el cuadro (`--max-box-area`). El dataset tiene etiquetas que cubren
   la imagen entera, así que el modelo marca fondos lisos (una mesa, un repasador) como PAPER o CARDBOARD.
3. Sigue los objetos entre cuadros para que las etiquetas no parpadeen: cada objeto conserva una caja suavizada
   y la clase que más votos (confianza acumulada) juntó, se muestra recién después de `--min-hits` cuadros y se
   mantiene `--hold` cuadros aunque el modelo deje de verlo. Con `--no-track` se dibuja la salida cruda.
4. Dibuja en pantalla los FPS de inferencia y las detecciones: con un modelo de detección, las cajas; con uno de
   segmentación, solo las máscaras y su clase (la caja se usa por dentro para seguir el objeto y ubicar la etiqueta).
5. Muestra un panel con 3 métricas del modelo: mAP50-95 de caja y de máscara en el test (leídas de
   `results/E3/comparacion-a.json`, T3.5, no escritas a mano) y los FPS medidos en este mismo video. Con
   `--no-metrics` no se dibuja. Si el modelo no es `yolo11s` ni `yolo11s-seg`, pasá `--metrics-model`.

`--speed` cambia la velocidad del video de salida (0,75 = un 25 % más lento) para que se lean las etiquetas, y
`--margin` deja un borde alrededor del video para que no se vea tan encima.
Al terminar imprime los FPS promedio de inferencia. No abre ninguna ventana.

Códigos de salida: 0 todo bien, 1 error de entrada.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
VIDEOS_MANIFEST = REPO_ROOT / "data" / "videos.json"
VIDEOS_DIR = REPO_ROOT / "data" / "videos"

# Colores por clase (BGR), fijos para que cada clase se reconozca en toda la demo.
CLASS_COLORS = {
    "BIODEGRADABLE": (60, 160, 60),
    "CARDBOARD": (40, 110, 180),
    "GLASS": (200, 160, 40),
    "METAL": (160, 160, 160),
    "PAPER": (230, 230, 230),
    "PLASTIC": (60, 60, 220),
}
DEFAULT_COLOR = (0, 200, 255)
METRICS_JSON = REPO_ROOT / "results" / "E3" / "comparacion-a.json"
METRICS_MODELS = ("yolo11s", "yolo11s-seg")


def load_metrics(model_key: str, path: Path = METRICS_JSON) -> dict[str, float | None]:
    """mAP50-95 de caja y de máscara en test del modelo `model_key`, desde el JSON de la comparación A (T3.5)."""
    models = json.loads(path.read_text(encoding="utf-8"))["metrics"]["models"]
    if model_key not in models:
        raise KeyError(f"{model_key!r} no está en {path.name} (modelos: {', '.join(models)})")
    test = models[model_key]["test"]
    mask = test.get("mask")
    return {"box": test["map50_95"], "mask": mask["map50_95"] if mask else None}


def metric_lines(metrics: dict[str, float | None] | None, fps: float, fps_label: str = "FPS en este video") -> list[str]:
    """Las 3 líneas del panel. En un modelo de detección la máscara figura como «n/a» (la fuente de OpenCV no
    dibuja «—»), para que los paneles de los dos modelos tengan la misma forma."""
    if metrics is None:
        return []
    mask = "n/a" if metrics["mask"] is None else f"{metrics['mask']:.3f}"
    return [f"mAP50-95 caja (test): {metrics['box']:.3f}", f"mAP50-95 mascara (test): {mask}", f"{fps_label}: {fps:.0f}"]


@dataclass
class Detection:
    box: np.ndarray  # x1, y1, x2, y2 normalizadas a [0, 1]
    cls: int
    conf: float
    mask: np.ndarray | None = None  # máscara binaria del tamaño del cuadro, si el modelo segmenta


@dataclass
class Track:
    track_id: int
    box: np.ndarray
    votes: dict[int, float] = field(default_factory=lambda: defaultdict(float))
    hits: int = 0
    missed: int = 0
    conf: float = 0.0
    mask: np.ndarray | None = None

    @property
    def cls(self) -> int:
        return max(self.votes, key=self.votes.get)


def box_area(box: np.ndarray) -> float:
    return float(max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1]))


def iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = box_area(a) + box_area(b) - inter
    return inter / union if union > 0 else 0.0


def filter_large(detections: Sequence[Detection], max_area: float) -> list[Detection]:
    """Descarta las cajas que ocupan más de `max_area` del cuadro (fracción entre 0 y 1)."""
    return [d for d in detections if box_area(d.box) <= max_area]


class Tracker:
    """Seguimiento simple por IoU, sin dependencias: suficiente para objetos que se mueven despacio."""

    def __init__(self, iou_thr: float = 0.3, smoothing: float = 0.5, min_hits: int = 3, hold: int = 8):
        self.iou_thr, self.smoothing, self.min_hits, self.hold = iou_thr, smoothing, min_hits, hold
        self.tracks: list[Track] = []
        self._next_id = 1

    def update(self, detections: Sequence[Detection]) -> list[Track]:
        """Asocia las detecciones del cuadro y devuelve los objetos que hay que dibujar."""
        pairs = sorted(
            ((iou(t.box, d.box), ti, di) for ti, t in enumerate(self.tracks) for di, d in enumerate(detections)),
            reverse=True,
        )
        used_t: set[int] = set()
        used_d: set[int] = set()
        for score, ti, di in pairs:
            if score < self.iou_thr:
                break
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            track, det = self.tracks[ti], detections[di]
            track.box = self.smoothing * track.box + (1 - self.smoothing) * det.box
            track.votes[det.cls] += det.conf
            track.hits += 1
            track.missed = 0
            track.conf = det.conf
            track.mask = det.mask
        for ti, track in enumerate(self.tracks):
            if ti not in used_t:
                track.missed += 1
                track.mask = None
        for di, det in enumerate(detections):
            if di not in used_d:
                track = Track(self._next_id, det.box.copy(), hits=1, conf=det.conf, mask=det.mask)
                track.votes[det.cls] += det.conf
                self.tracks.append(track)
                self._next_id += 1
        self.tracks = [t for t in self.tracks if t.missed <= self.hold]
        return [t for t in self.tracks if t.hits >= self.min_hits]


def with_margin(frame: np.ndarray, width: int, height: int, margin: float, background=(30, 30, 30)) -> np.ndarray:
    """Achica el cuadro y lo centra en un lienzo de `width` x `height` con `margin` de cada lado."""
    import cv2

    if margin <= 0:
        return cv2.resize(frame, (width, height))
    inner_w = int(width * (1 - 2 * margin)) // 2 * 2
    inner_h = int(height * (1 - 2 * margin)) // 2 * 2
    canvas = np.full((height, width, 3), background, dtype=np.uint8)
    x0, y0 = (width - inner_w) // 2, (height - inner_h) // 2
    canvas[y0:y0 + inner_h, x0:x0 + inner_w] = cv2.resize(frame, (inner_w, inner_h))
    return canvas


def model_name(weights: Path) -> str:
    """`runs/E2/baseline-yolo11s/weights/best.pt` -> `baseline-yolo11s`; cualquier otro archivo, su nombre."""
    if weights.stem in {"best", "last"} and weights.parent.name == "weights":
        return weights.parent.parent.name
    return weights.stem


def resolve_video(value: str) -> Path:
    """Acepta una ruta o un `id` de `data/videos.json`."""
    path = Path(value)
    if path.is_file():
        return path
    if VIDEOS_MANIFEST.is_file():
        for video in json.loads(VIDEOS_MANIFEST.read_text(encoding="utf-8"))["videos"]:
            if video["id"] == value:
                return VIDEOS_DIR / video["file"]
    return path


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def to_detections(result) -> list[Detection]:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []
    xyxyn = boxes.xyxyn.cpu().numpy()
    cls = boxes.cls.cpu().numpy().astype(int)
    conf = boxes.conf.cpu().numpy()
    masks = None
    if getattr(result, "masks", None) is not None:
        h, w = result.orig_shape
        import cv2

        masks = [cv2.resize(m, (w, h)) > 0.5 for m in result.masks.data.cpu().numpy()]
    return [Detection(xyxyn[i], int(cls[i]), float(conf[i]), masks[i] if masks else None) for i in range(len(cls))]
    
def add_sam_masks(
    frame: np.ndarray, detections: Sequence[Detection], sam_model, device: str | None = None, imgsz: int = 1024
) -> None:
    """Completa cada detección con una máscara SAM usando su caja como prompt."""
    prompted = [d for d in detections if d.box is not None]
    if not prompted:
        return
    height, width = frame.shape[:2]
    boxes = [(d.box * [width, height, width, height]).tolist() for d in prompted]
    result = sam_model.predict(source=frame, bboxes=boxes, device=device, imgsz=imgsz, verbose=False)[0]
    masks = getattr(result, "masks", None)
    if masks is None:
        return

def draw_panel(out: np.ndarray, lines: list[str], scale: float) -> np.ndarray:
    """Dibuja `lines` en un recuadro semitransparente abajo a la izquierda."""
    import cv2

    if not lines:
        return out
    h = out.shape[0]
    font, size, line_thick = cv2.FONT_HERSHEY_SIMPLEX, 0.7 * scale, max(1, int(2 * scale))
    sizes = [cv2.getTextSize(t, font, size, line_thick)[0] for t in lines]
    row = max(t[1] for t in sizes) + 14
    box_w, box_h = max(t[0] for t in sizes) + 28, row * len(lines) + 12
    x0, y0 = 10, h - 10 - box_h
    panel = out.copy()
    cv2.rectangle(panel, (x0, y0), (x0 + box_w, y0 + box_h), (0, 0, 0), -1)
    out = cv2.addWeighted(panel, 0.65, out, 0.35, 0)
    for i, text in enumerate(lines):
        cv2.putText(out, text, (x0 + 14, y0 + 6 + row * (i + 1) - 8), font, size, (255, 255, 255), line_thick)
    return out


def draw(frame: np.ndarray, items, names: dict[int, str], fps: float, model_label: str,
         segmentation: bool = False, metrics: dict[str, float | None] | None = None) -> np.ndarray:
    import cv2

    h, w = frame.shape[:2]
    out = frame.copy()
    scale = 1.2 * max(w, h) / 1280
    thick = max(2, int(3 * scale))
    for item in items:
        name = names[item.cls]
        color = CLASS_COLORS.get(name, DEFAULT_COLOR)
        if segmentation:
            # En modelos de segmentación se dibuja únicamente la máscara y su clase.
            # La caja se conserva internamente para el seguimiento y para ubicar la etiqueta.
            if item.mask is None:
                continue
            overlay = out.copy()
            overlay[item.mask] = color
            out = cv2.addWeighted(overlay, 0.35, out, 0.65, 0)
            x1, y1 = (item.box[:2] * [w, h]).astype(int)
        else:
            # En modelos de detección se mantiene la visualización original.
            x1, y1, x2, y2 = (item.box * [w, h, w, h]).astype(int)
            cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)
        label = f"{name} {item.conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.9 * scale, thick)
        y_text = max(th + 10, y1)
        cv2.rectangle(out, (x1, y_text - th - 10), (x1 + tw + 10, y_text), color, -1)
        text_color = (0, 0, 0) if sum(color) > 380 else (255, 255, 255)
        cv2.putText(out, label, (x1 + 5, y_text - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * scale, text_color, thick)
    hud = f"{model_label} | {fps:.0f} FPS"
    (tw, th), _ = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, 0.9 * scale, thick)
    cv2.rectangle(out, (10, 10), (30 + tw, 30 + th), (0, 0, 0), -1)
    cv2.putText(out, hud, (20, 20 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * scale, (0, 255, 255), thick)
    return draw_panel(out, metric_lines(metrics, fps), scale)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Detección o segmentación sobre un video, con salida .mp4 anotada.")
    parser.add_argument("--video", required=True, help="ruta al video o id de data/videos.json")
    parser.add_argument("--weights", required=True, help="pesos del modelo (.pt)")
    parser.add_argument("--weights-url", help="release o ubicación pública de los pesos del detector")
    parser.add_argument("--sam", choices=("sam_b", "sam_l"), help="genera máscaras con SAM usando las cajas del detector")
    parser.add_argument("--sam-weights", type=Path, help="pesos SAM (por defecto sam_b.pt o sam_l.pt)")
    parser.add_argument("--sam-weights-url", help="ubicación pública de los pesos SAM")
    parser.add_argument("--sam-imgsz", type=int, default=1024, help="resolución de entrada de SAM")
    parser.add_argument("--run-id", help="id único para registrar esta corrida en results/E4/")
    parser.add_argument("--out", type=Path, help="video de salida (por defecto runs/video/<video>-<modelo>.mp4)")
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--conf", type=float, default=0.25, help="confianza mínima")
    parser.add_argument("--max-box-area", type=float, default=0.6,
                        help="descarta cajas que cubren más de esta fracción del cuadro (1 = no filtra)")
    parser.add_argument("--speed", type=float, default=1.0, help="velocidad del video de salida (0,5 = mitad)")
    parser.add_argument("--width", type=int, default=1280, help="ancho del video de salida (mantiene la proporción)")
    parser.add_argument("--margin", type=float, default=0.0,
                        help="margen alrededor del video, como fracción de cada lado (0,1 = 10 %%); el tamaño total no cambia")
    parser.add_argument("--no-track", action="store_true", help="dibujar la salida cruda, sin seguimiento")
    parser.add_argument("--min-hits", type=int, default=3, help="cuadros seguidos antes de mostrar un objeto")
    parser.add_argument("--hold", type=int, default=8, help="cuadros que se mantiene un objeto perdido")
    parser.add_argument("--device", help="dispositivo de Ultralytics (por defecto el que elija)")
    parser.add_argument("--no-metrics", action="store_true", help="no dibujar el panel de métricas")
    parser.add_argument("--metrics-model", choices=METRICS_MODELS,
                        help="de qué modelo de results/E3/comparacion-a.json salen las métricas (por defecto, según la tarea)")
    parser.add_argument("--label", help="nombre del modelo en pantalla (por defecto, el de la corrida o el archivo)")
    args = parser.parse_args(argv)

    video = resolve_video(args.video)
    if not video.is_file():
        print(f"No encuentro {video}. Bajá los videos con `python src/download_video.py`.", file=sys.stderr)
        return 1
    if not Path(args.weights).is_file():
        print(f"No encuentro los pesos {args.weights}.", file=sys.stderr)
        return 1
    if not 0 <= args.margin < 0.4:
        print("--margin tiene que estar entre 0 y 0,4.", file=sys.stderr)
        return 1
    if not 0 < args.speed <= 4:
        print("--speed tiene que estar entre 0 y 4.", file=sys.stderr)
        return 1

    import cv2
    from ultralytics import SAM, YOLO

    model = YOLO(args.weights)
    sam_model = None
    if args.sam:
        sam_model = SAM(str(args.sam_weights or f"{args.sam}.pt"))
    model_label = args.label or model_name(Path(args.weights))
    cap = cv2.VideoCapture(str(video))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    src_w, src_h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_w = min(args.width, src_w)
    out_h = int(round(src_h * out_w / src_w / 2) * 2)
    out_path = args.out or REPO_ROOT / "runs" / "video" / f"{video.stem}-{model_label}.mp4"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"avc1"), src_fps * args.speed, (out_w, out_h))
    if not writer.isOpened():
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), src_fps * args.speed, (out_w, out_h))

    metrics = None
    if not args.no_metrics:
        key = args.metrics_model or ("yolo11s-seg" if model.task == "segment" else "yolo11s")
        try:
            metrics = load_metrics(key)
        except (OSError, KeyError, ValueError) as exc:
            print(f"No pude leer las métricas ({exc}). Usá --no-metrics para omitir el panel.", file=sys.stderr)
            return 1

    tracker = None if args.no_track else Tracker(min_hits=args.min_hits, hold=args.hold)
    times: list[float] = []
    dropped = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        start = time.perf_counter()
        result = model.predict(frame, imgsz=args.imgsz, conf=args.conf, device=args.device, verbose=False)[0]
        detections = to_detections(result)
        kept = filter_large(detections, args.max_box_area)
        if sam_model is not None:
            add_sam_masks(frame, kept, sam_model, args.device, args.sam_imgsz)
        times.append(time.perf_counter() - start)
        dropped += len(detections) - len(kept)
        items = kept if tracker is None else tracker.update(kept)
        recent = times[-30:]  # promedio móvil: el valor de un solo cuadro salta mucho
        annotated = draw(frame, items, model.names, len(recent) / sum(recent), model_label,
                          segmentation=(model.task == "segment"), metrics=metrics)
        writer.write(with_margin(annotated, out_w, out_h, args.margin))
    cap.release()
    writer.release()

    if not times:
        print(f"No pude leer cuadros de {video}.", file=sys.stderr)
        return 1
    mean_fps = len(times) / sum(times)
    print(f"{len(times)} cuadros, {mean_fps:.1f} FPS promedio de inferencia ({model_label}, imgsz {args.imgsz}). "
          f"Cajas descartadas por cubrir más del {args.max_box_area:.0%} del cuadro: {dropped}.")
    print(f"Video anotado en {out_path} (velocidad {args.speed:g}x).")
    from utils.log_run import log_run

    label = model_label.lower().replace(" ", "-")
    run_id = args.run_id or f"video-demo-{label}{'-' + args.sam if args.sam else ''}"
    total_seconds = sum(times)
    video_sha256 = file_sha256(video)
    path = log_run(
        "E4", "benchmark", run_id=run_id,
        model={"name": f"{label}+{args.sam}" if args.sam else label,
               "task": "segment" if args.sam or "seg" in label else "detect", "weights_url": args.weights_url},
        metrics={"latency_ms": total_seconds / len(times) * 1000, "fps": mean_fps,
                 "frames": len(times), "inference_seconds": total_seconds},
        notes=f"T4.6: inferencia sobre {video.name}; dispositivo {args.device or 'automático'}.",
        extra={"video": str(video.relative_to(REPO_ROOT)) if video.is_relative_to(REPO_ROOT) else video.name,
               "video_sha256": f"sha256:{video_sha256}",
               "output": str(out_path.relative_to(REPO_ROOT)) if out_path.is_relative_to(REPO_ROOT) else str(out_path),
               "imgsz": args.imgsz, "conf": args.conf, "max_box_area": args.max_box_area,
               "sam": args.sam, "sam_imgsz": args.sam_imgsz,
               "sam_weights": str(args.sam_weights) if args.sam_weights else None,
               "sam_weights_url": args.sam_weights_url,
               "device_arg": args.device, "source_fps": src_fps, "speed": args.speed},
    )
    print(f"Corrida registrada en {path}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
