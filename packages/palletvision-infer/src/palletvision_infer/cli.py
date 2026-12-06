import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from palletvision_infer.backends import OnnxRuntimeBackend, TorchBackend
from palletvision_infer.detections import Detector
from palletvision_infer.media.frame_source import parse_source
from palletvision_infer.pipeline import DummyDetector, run
from palletvision_infer.tracking import CLASSES, run_tracked
from palletvision_zones.config import load_config


def load_detector(
    weights: Path | None, *, size: int | None = None, conf: float = 0.25, device: str = "auto"
) -> Detector:
    if weights is None:
        return DummyDetector()
    if weights.suffix.lower() == ".pt":
        try:
            from palletvision_model.device import resolve_device
            from palletvision_train.checkpoints.model import load_model
        except ImportError as exc:
            raise RuntimeError(
                "Install palletvision-infer[checkpoints] to load local training checkpoints"
            ) from exc
        model, _, trained_size = load_model(weights)
        return TorchBackend(model, resolve_device(device), size or trained_size, conf)
    return OnnxRuntimeBackend(weights, input_size=size or 640, conf=conf)


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        prog="pv-infer", description="Detect pallets and log confirmed zone crossings."
    )
    p.add_argument("--source", required=True, help="camera index, stream URL or video path")
    p.add_argument("--weights", type=Path, help="ONNX model or trusted local .pt checkpoint")
    p.add_argument("--out", type=Path, help="new annotated-video output")
    p.add_argument("--fps", type=float, default=15.0)
    p.add_argument("--conf", type=float, help="default: 0.05 with tracking, otherwise 0.25")
    p.add_argument("--size", type=int, help="checkpoint training size, or 640 for ONNX")
    p.add_argument("--device", default="auto", help="device for local checkpoints")
    p.add_argument("--show", action="store_true")
    p.add_argument("--events", type=Path, help="enable tracking and write canonical event JSONL")
    p.add_argument("--traces", type=Path, help="frame-by-frame tracks and relative event times")
    p.add_argument("--zones", type=Path, help="saved source-image zones for movement logging")
    p.add_argument("--event-mode", choices=("fast", "confirmed"), default="fast")
    p.add_argument("--classes", nargs="+", default=list(CLASSES))
    p.add_argument("--camera-id", default="cam01")
    p.add_argument("--device-id", default="local")
    args = p.parse_args(argv)
    if args.events and not args.zones:
        p.error("--events requires --zones")
    if not args.events and any((args.traces, args.zones)):
        p.error("movement options require --events")
    confidence = args.conf if args.conf is not None else (0.05 if args.events else 0.25)
    detector = load_detector(args.weights, size=args.size, conf=confidence, device=args.device)
    source = parse_source(args.source)
    if args.events:
        summary = run_tracked(
            source,
            detector,
            args.events,
            zone_config=load_config(args.zones),
            mode=args.event_mode,
            fps=args.fps,
            out_path=args.out,
            traces_path=args.traces,
            class_names=tuple(args.classes),
            camera_id=args.camera_id,
            device_id=args.device_id,
            show=args.show,
        )
        print(json.dumps(summary, indent=2))
    else:
        n = run(source, detector, args.out, args.fps, args.show)
        print(f"processed {n} frames")
