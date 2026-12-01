"""Explicit inputs for reusable warehouse replay and event evaluation."""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import subprocess
import sys
from pathlib import Path

from palletvision_warehouse.artifacts import write_json
from palletvision_warehouse.calibrate import fit_base
from palletvision_warehouse.replay import load_events, replay
from palletvision_warehouse.review import review
from palletvision_warehouse.scoring import match_events


def main(argv: list[str] | None = None) -> None:
    values = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="pv-warehouse")
    commands = parser.add_subparsers(dest="command", required=True)
    fitter = commands.add_parser("fit-base", help="fit from original detector TRAIN worlds only")
    fitter.add_argument("--manifest", type=Path, required=True)
    fitter.add_argument("--out", type=Path, required=True)
    fitter.add_argument("--fit-worlds", type=int, default=1800)
    fitter.add_argument("--holdout-worlds", type=int, default=300)
    fitter.add_argument("--seed", type=int, default=20261201)
    replayer = commands.add_parser(
        "replay", help="replay frozen tracks and video; fast mode is the default"
    )
    replayer.add_argument("--tracks", type=Path, required=True)
    replayer.add_argument("--video", type=Path, required=True)
    replayer.add_argument("--calibration", type=Path, required=True)
    replayer.add_argument("--base-estimator", type=Path)
    replayer.add_argument(
        "--box-bottom",
        action="store_true",
        help="explicitly use the unlearned base-position variant",
    )
    replayer.add_argument("--mode", choices=["fast", "confirmed"], default="fast")
    replayer.add_argument("--out", type=Path, required=True)
    replayer.add_argument(
        "--detach", action="store_true", help="continue independently of the current terminal"
    )
    scorer = commands.add_parser(
        "score", help="evaluate completed logs against a separate event annotation file"
    )
    scorer.add_argument("--truth", type=Path, required=True)
    scorer.add_argument("--events", type=Path, required=True)
    scorer.add_argument("--out", type=Path, required=True)
    scorer.add_argument("--tolerance", type=float, default=2)
    scorer.add_argument("--startup-seconds", type=float, default=1)
    viewer = commands.add_parser("review", help="build a local footage and timeline page")
    viewer.add_argument("run", type=Path)
    server = commands.add_parser("serve", help="serve a review locally")
    server.add_argument("run", type=Path)
    server.add_argument("--port", type=int, default=8090)
    args = parser.parse_args(values)
    if args.command == "fit-base":
        print(
            json.dumps(
                fit_base(
                    args.manifest,
                    args.out,
                    fit_worlds=args.fit_worlds,
                    holdout_worlds=args.holdout_worlds,
                    seed=args.seed,
                )
            )
        )
    elif args.command == "replay":
        if args.detach:
            args.out.mkdir(parents=True, exist_ok=True)
            if any(args.out.iterdir()):
                raise FileExistsError("Use a fresh replay output directory")
            command = [
                sys.executable,
                "-m",
                "palletvision_warehouse",
                *[v for v in values if v != "--detach"],
            ]
            with (args.out / "supervisor.log").open("w") as log:
                child = subprocess.Popen(
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            print(json.dumps(dict(pid=child.pid, out=str(args.out.resolve()))))
        else:
            print(
                json.dumps(
                    replay(
                        args.tracks,
                        args.video,
                        args.calibration,
                        args.out,
                        estimator_path=args.base_estimator,
                        mode=args.mode,
                        box_bottom=args.box_bottom,
                    )
                )
            )
    elif args.command == "score":
        result = match_events(
            load_events(args.truth), load_events(args.events), args.tolerance, args.startup_seconds
        )
        write_json(args.out, result)
        print(json.dumps(result["scores"]))
    elif args.command == "review":
        print(review(args.run))
    else:
        handler = functools.partial(
            http.server.SimpleHTTPRequestHandler, directory=str(args.run.resolve())
        )
        with http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler) as httpd:
            print(f"Review: http://127.0.0.1:{args.port}/", flush=True)
            httpd.serve_forever()
