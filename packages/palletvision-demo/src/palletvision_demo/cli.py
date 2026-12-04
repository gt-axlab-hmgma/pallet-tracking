import argparse
from collections.abc import Sequence
from pathlib import Path

import uvicorn

from palletvision_demo.app import create_app
from palletvision_demo.settings import Settings


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        prog="pv-demo", description="Start the demo API (the UI runs separately)."
    )
    p.add_argument("--source", help="start on this video file, camera index or stream URL")
    p.add_argument("--camera-id", default="cam01")
    p.add_argument("--device-id", default="demo-laptop")
    p.add_argument("--sink", choices=["jsonl", "postgres", "outbox", "stdout"], default="jsonl")
    p.add_argument("--jsonl", type=Path, default=Path("runs/demo/events.jsonl"))
    p.add_argument("--outbox", type=Path, default=Path("runs/outbox.db"))
    p.add_argument("--db-url", default=None, help="Postgres URL (default: from PV_DB_* / .env)")
    live = p.add_argument_group("live tracking", "load a video or camera in the UI and track it")
    live.add_argument("--weights", type=Path, help="ONNX model; needed to play a video or camera")
    live.add_argument(
        "--upload-dir",
        type=Path,
        default=Path("runs/demo/uploads"),
        help="where videos uploaded from the UI are kept",
    )
    live.add_argument("--fps", type=float, default=15.0, help="frames per second to process")
    live.add_argument("--conf", type=float, default=0.1, help="lowest detection score kept")
    live.add_argument(
        "--lost-seconds", type=float, default=5.0, help="how long a hidden pallet keeps its id"
    )
    live.add_argument("--no-loop", action="store_true", help="stop at the end of the video")
    live.add_argument("--event-mode", choices=("fast", "confirmed"), default="fast")
    live.add_argument("--classes", nargs="+", default=["pallet_unknown"])
    live.add_argument("--calibration", type=Path)
    live.add_argument("--base-estimator", type=Path)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args(argv)
    settings = Settings(
        camera_id=args.camera_id,
        device_id=args.device_id,
        source=args.source,
        sink=args.sink,
        jsonl_path=args.jsonl,
        outbox_path=args.outbox,
        db_url=args.db_url,
        weights=args.weights,
        upload_dir=args.upload_dir,
        fps=args.fps,
        conf=args.conf,
        lost_seconds=args.lost_seconds,
        loop=not args.no_loop,
        event_mode=args.event_mode,
        class_names=tuple(args.classes),
        calibration=args.calibration,
        base_estimator=args.base_estimator,
    )
    uvicorn.run(create_app(settings), host=args.host, port=args.port)
