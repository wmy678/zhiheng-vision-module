"""成员 B 的入库、比对和本地演示命令。"""
import argparse
import json
import sys
from pathlib import Path

from vision.faiss_ingest import ingest_directory
from vision.service import VisionService


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("fallback_cv", "auto", "clip", "resnet"), default="fallback_cv")
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest")
    ingest.add_argument("media_dir", type=Path)
    ingest.add_argument("index_dir", type=Path)
    ingest.add_argument("--rebuild", action="store_true")
    compare = commands.add_parser("compare")
    compare.add_argument("query", type=Path)
    scope = compare.add_mutually_exclusive_group(required=True)
    scope.add_argument("--reference", type=Path)
    scope.add_argument("--index", type=Path)
    compare.add_argument("--output", type=Path)
    serve = commands.add_parser("serve")
    serve.add_argument("--index", type=Path)
    serve.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    try:
        if args.command == "serve":
            import uvicorn
            from vision_web import create_app

            uvicorn.run(create_app(args.index, args.backend), host="127.0.0.1", port=args.port)
            return 0
        if args.command == "ingest":
            summary = ingest_directory(
                args.media_dir, args.index_dir, mode="rebuild" if args.rebuild else "incremental",
                backend=args.backend, sample_fps=2.0, base_interval_sec=0,
            )
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            return 0
        result = VisionService(args.backend).compare(args.query, reference=args.reference, index_dir=args.index)
        payload = result.to_json(indent=2)
        if args.output:
            args.output.write_text(payload + "\n", encoding="utf-8")
        print(payload)
        return 1 if result.status == "failed" else 0
    except (ValueError, OSError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
