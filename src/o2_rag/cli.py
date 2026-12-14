"""Search stores, compare retrieval methods and run the local web app."""

import argparse
import json
from pathlib import Path

from o2_rag.data import ROOT, audit, load_snapshot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("audit")
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--split", choices=["dev", "test"], required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--lexical-only", action="store_true")
    search = commands.add_parser("search")
    search.add_argument("query")
    search.add_argument("--variant", default="bm25_norm_store")
    log = commands.add_parser("log-results")
    log.add_argument("path", type=Path)
    commands.add_parser("download-model")
    commands.add_parser("report")
    ask = commands.add_parser("ask")
    ask.add_argument("question")
    smoke = commands.add_parser("generate-smoke")
    smoke.add_argument("--output", type=Path, required=True)
    guardrails = commands.add_parser("guardrail-smoke")
    guardrails.add_argument(
        "--cases",
        type=Path,
        default=ROOT / "research/guardrails-cases-v1.json",
        help="Local guardrail test protocol (up to 10 paid API calls)",
    )
    guardrails.add_argument("--output", type=Path, required=True)
    lexical = commands.add_parser("lexical-diagnostic")
    lexical.add_argument("--output", type=Path, required=True)
    ui = commands.add_parser("ui")
    ui.add_argument("--port", type=int, default=7860)
    if (args := parser.parse_args()).command == "audit":
        print(json.dumps(audit(load_snapshot()), ensure_ascii=False, indent=2))
    elif args.command == "evaluate":
        from o2_rag.evaluation import run_experiment
        from o2_rag.retrieval import VARIANTS

        run_experiment(args.split, args.output, VARIANTS[:4] if args.lexical_only else VARIANTS)
    elif args.command == "search":
        from o2_rag.retrieval import RetrievalLab

        hits = RetrievalLab(load_snapshot()).search(args.query, args.variant)
        print(json.dumps([h.summary() for h in hits[:5]], ensure_ascii=False, indent=2))
    elif args.command == "log-results":
        from o2_rag.evaluation import log_experiment

        print(log_experiment(args.path))
    elif args.command == "download-model":
        import tiktoken
        from huggingface_hub import snapshot_download

        from o2_rag.retrieval import MODEL, REVISION

        snapshot_download(
            MODEL,
            revision=REVISION,
            allow_patterns=["*.json", "*.txt", "*.model", "model.safetensors"],
            ignore_patterns=["onnx/*", "openvino/*"],
            token=False,
        )
        tiktoken.get_encoding("o200k_base")
        print("Embedding model and chat tokenizer cached.")
    elif args.command == "report":
        from o2_rag.report import write_report

        write_report()
    elif args.command == "ask":
        from o2_rag.generation import RagService
        from o2_rag.observability import configure

        configure(autolog=True)
        print(json.dumps(RagService().answer(args.question), ensure_ascii=False, indent=2))
    elif args.command == "generate-smoke":
        from o2_rag.smoke import run_smoke

        run_smoke(args.output)
    elif args.command == "lexical-diagnostic":
        from o2_rag.evaluation import run_lexical_diagnostic

        run_lexical_diagnostic(args.output)
    elif args.command == "guardrail-smoke":
        if not args.cases.is_file():
            parser.error("Provide a local guardrail protocol with --cases PATH.")
        from o2_rag.guardrail_smoke import run_guardrail_smoke

        run_guardrail_smoke(args.output, args.cases)
    elif args.command == "ui":
        from o2_rag.app import build_app

        build_app().launch(
            server_name="127.0.0.1",
            server_port=args.port,
            share=False,
        )


if __name__ == "__main__":
    main()
