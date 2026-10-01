import argparse
import json
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(prog="llm-fk", description="Offline preprocessing and four-agent foreign key discovery")
    parser.add_argument("--version", action="version", version="llm-fk 0.3.0")
    sub = parser.add_subparsers(dest="command", required=True)
    pre = sub.add_parser("preprocess", help="Prepare statistics, INDs and MinUCCs without an LLM")
    pre.add_argument("--config", required=True)
    pre.add_argument("--output", required=True)
    detect = sub.add_parser("detect", help="Run four agents against prepared data")
    detect.add_argument("--input", required=True)
    detect.add_argument("--config", required=True)
    detect.add_argument("--output", required=True)
    detect.add_argument("--resume", action="store_true")
    evaluate = sub.add_parser("evaluate", help="Evaluate predictions independently of inference")
    evaluate.add_argument("--predictions", required=True)
    evaluate.add_argument("--truth", required=True, help="Ground-truth foreign-key CSV; binary labels are also accepted")
    evaluate.add_argument("--candidates", help="Profiler candidate CSV: restrict evaluation scope and report pruning counts")
    args = parser.parse_args(argv)
    try:
        if args.command == "preprocess":
            from .preprocess import preprocess
            result = preprocess(args.config, args.output)
            print(json.dumps({"schema_version": result.schema_version, "tables": len(result.tables), "inds": len(result.inds), "candidates": len(result.candidates), "output": args.output}))
        elif args.command == "detect":
            from .pipeline import detect
            result = detect(args.input, args.config, args.output, resume=args.resume)
            print(json.dumps({"status": result.status, "foreign_keys": len(result.foreign_keys), "usage": result.usage}))
        else:
            from .evaluation import evaluate, read_pairs
            result = evaluate(read_pairs(args.predictions), read_pairs(args.truth, labeled=True),
                              read_pairs(args.candidates) if args.candidates else None)
            print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(f"llm-fk: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
