"""recallgraph command line: ingest, extract, embed, eval, demo, serve."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

DATA = Path("data")
QUESTIONS = DATA / "lme" / "questions.jsonl"
GOLD = DATA / "lme" / "gold.json"
CACHE = DATA / "cache"

# Pinned model ids used for the reported results (see docs/method.md).
EXTRACT_MODEL = "gemini-3.5-flash-lite"
ANSWER_MODEL = "gemini-3.1-flash-lite"
JUDGE_MODEL = "gemini-3.5-flash-lite"


def _env(args) -> None:
    if getattr(args, "env_file", None):
        from .llm import load_env_file

        names = load_env_file(args.env_file)
        print(f"loaded {len(names)} variable(s) from the env file (values not shown)", file=sys.stderr)


def _extractor(args, mode="live"):
    from .extract import Extractor
    from .llm import LLM

    llm = LLM(args.extract_model, "gemini", cache_dir=CACHE / "llm", mode=mode, rpm=args.rpm)
    return Extractor(llm, CACHE / "extract")


def _slices(specs: list[str]) -> list[str]:
    from .evaluate import select

    qids: list[str] = []
    for spec in specs:
        split, _, n = spec.partition(":")
        qids += [q for q in select(QUESTIONS, split, int(n) if n else None) if q not in qids]
    return qids


def cmd_ingest(args):
    src = Path(args.path)
    head = src.open().read(64).lstrip()
    if head.startswith("["):  # LongMemEval
        from .data import prepare

        print(json.dumps(prepare(src, args.out or DATA / "lme")))
        return
    from .demo import load_history
    from .embed import make_embedder
    from .memory import build_memory

    _, sessions = load_history(src)
    extractor = _extractor(args, "replay" if args.replay else "live") if not args.no_facts else None
    store = build_memory(sessions, make_embedder(args.embedder), extractor, path=args.db)
    print(json.dumps(store.stats()))


def cmd_extract(args):
    from .evaluate import extraction_ready, run_extraction

    extractor = _extractor(args)
    todo = extraction_ready(QUESTIONS, _slices(args.slices), extractor)[1]
    out = run_extraction(QUESTIONS, todo, extractor, workers=args.workers)
    print(json.dumps(out, indent=1))
    left = extraction_ready(QUESTIONS, todo, extractor)[1]
    print(f"{len(left)} question(s) still without a complete extraction", file=sys.stderr)
    sys.exit(1 if left else 0)


def cmd_embed(args):
    from .embed import make_embedder
    from .evaluate import run_embedding

    run_embedding(QUESTIONS, _slices(args.slices), make_embedder(args.embedder))


def _params(args):
    from .retrieve import GraphParams

    p = GraphParams()
    if args.params:
        for k, v in json.loads(Path(args.params).read_text())["params"].items():
            setattr(p, k, v)
    return p


def cmd_eval(args):
    from .embed import make_embedder
    from .evaluate import (
        BUDGETS,
        eval_qa,
        eval_retrieval,
        git_commit,
        summarize_qa,
        summarize_retrieval,
        write_json,
    )

    embedder = make_embedder(args.embedder)
    extractor = _extractor(args, "replay")  # evaluation reads extractions from the cache only
    from .evaluate import extraction_ready

    planned = _slices(args.slices)
    qids, missing = extraction_ready(QUESTIONS, planned, extractor)
    if missing:
        print(f"{len(missing)} of {len(planned)} questions have no cached extraction and are left out", file=sys.stderr)
    from .audit import sha256_json, split_hash
    from .retrieve import BUDGET_COUNTING

    meta = {
        "split_sha256": split_hash(QUESTIONS),
        "planned": len(planned),
        "missing_extraction": missing,
        "commit": git_commit(),
        "slices": args.slices,
        "embedder": "sentence-transformers/all-MiniLM-L6-v2",
        "extract_model": f"gemini:{args.extract_model}",
        "token_counter": "tiktoken cl100k_base",
        "budget_counting": BUDGET_COUNTING,
    }
    if args.what == "retrieval":
        from .retrieve import GraphParams

        p = _params(args)
        extra = {}
        if args.ablations:
            extra = {
                "graph:no-facts-block": GraphParams(**{**p.as_dict(), "fact_frac": 0.0}),
                "graph:no-expansion": GraphParams(**{**p.as_dict(), "expand_cap": 0}),
            }
        boost = json.loads(Path(args.user_boost).read_text())["user_boost"] if args.user_boost else None
        rows = eval_retrieval(QUESTIONS, GOLD, qids, embedder, extractor, BUDGETS, p, extra_graph=extra, user_boost=boost)
        out = {
            "meta": {**meta, "params": p.as_dict(), "params_sha256": sha256_json(p.as_dict()), "user_boost": boost, "budgets": list(BUDGETS)},
            "summary": summarize_retrieval(rows),
            "rows": rows,
        }
        write_json(args.out, out)
        _print_retrieval(out["summary"])
    elif args.what == "qa":
        from .llm import LLM
        from .retrieve import ARMS

        types = set(args.types.split(",")) if args.types else None
        qids = [q for q in qids if types is None or _qtype(q) in types]
        answer_llm = LLM(args.answer_model, "gemini", cache_dir=CACHE / "llm", rpm=args.rpm)
        judge_llm = LLM(args.judge_model, "gemini", cache_dir=CACHE / "llm", rpm=args.rpm)
        p = _params(args)
        arms = tuple(args.arms.split(",")) if args.arms else ARMS
        boost = json.loads(Path(args.user_boost).read_text())["user_boost"] if args.user_boost else None
        if "hybrid+userboost" in arms and boost is None:
            sys.exit("the hybrid+userboost arm needs --user-boost")
        rows, stopped = eval_qa(QUESTIONS, qids, embedder, extractor, answer_llm, judge_llm, args.budget, p, arms, boost)
        out = {
            "meta": {
                **meta,
                "params": p.as_dict(),
                "user_boost": boost,
                "budget": args.budget,
                "answer_model": answer_llm.label,
                "judge_model": judge_llm.label,
                "planned_questions": len(qids),
                "stopped": stopped,
            },
            "summary": summarize_qa(rows),
            "rows": rows,
        }
        write_json(args.out, out)
        print(json.dumps(out["summary"], indent=1))
        if stopped:
            print(f"stopped early: {stopped}", file=sys.stderr)


_QTYPES: dict[str, str] = {}


def _qtype(qid: str) -> str:
    if not _QTYPES:
        from .data import question_index

        _QTYPES.update({r["qid"]: r["qtype"] for r in question_index(QUESTIONS)})
    return _QTYPES[qid]


def _print_retrieval(summary: dict) -> None:
    print(f"questions scored: {summary['n_scored']}")
    for b, sb in summary["by_budget"].items():
        line = "  ".join(f"{a}={v['mean']:.3f}" for a, v in sb["recall_all"].items())
        print(f"budget {b}: all-gold recall  {line}")
        for k, v in sb["paired"].items():
            print(f"    {k}: {100 * v['diff']:+.1f} pp  [{100 * v['lo']:+.1f}, {100 * v['hi']:+.1f}]  wins/losses {v['wins']}/{v['losses']}")


def cmd_tune(args):
    from .embed import make_embedder
    from .evaluate import git_commit, tune, write_json

    if any(not s.startswith("dev") for s in args.slices):
        sys.exit("tuning runs on dev slices only")
    from .evaluate import extraction_ready

    extractor = _extractor(args, "replay")
    qids, missing = extraction_ready(QUESTIONS, _slices(args.slices), extractor)
    if missing:
        print(f"{len(missing)} questions have no cached extraction and are left out", file=sys.stderr)
    out = tune(QUESTIONS, GOLD, qids, make_embedder(args.embedder), extractor)
    out["meta"] = {"commit": git_commit(), "slices": args.slices, "extract_model": f"gemini:{args.extract_model}", "missing_extraction": missing}
    write_json(args.out, {"meta": out.pop("meta"), "params": out["best"]["params"], **out})
    print(json.dumps({"best": out["best"], "hybrid_objective": out["hybrid_objective"]}, indent=1))


def cmd_tune_boost(args):
    from .embed import make_embedder
    from .evaluate import git_commit, tune_user_boost, write_json

    if any(not s.startswith("dev") for s in args.slices):
        sys.exit("tuning runs on dev slices only")
    out = tune_user_boost(QUESTIONS, GOLD, _slices(args.slices), make_embedder(args.embedder))
    write_json(args.out, {"meta": {"commit": git_commit(), "slices": args.slices}, **out})
    print(json.dumps({"user_boost": out["user_boost"], "all": out["all"]}, indent=1))


def cmd_audit(args):
    from .audit import (
        crossing_families,
        extraction_usage,
        family,
        gold_roles,
        judge_audit_sheet,
        same_day_evidence,
        sensitivity,
        sha256_json,
        split_hash,
        store_patterns,
    )
    from .embed import make_embedder
    from .evaluate import TUNING_GRID, USER_BOOST_GRID, git_commit, write_json

    res = Path(args.dir)
    test, dev = _slices(["test:150"]), _slices(["dev:30"])
    crossing = crossing_families(QUESTIONS)
    calib = res / "judge_calibration.json"
    calib_qids = {c["qid"] for c in json.loads(calib.read_text())["cases"]} if calib.exists() else set()
    qa = res / "qa_test.json"
    qa_qids = [r["qid"] for r in json.loads(qa.read_text())["rows"]] if qa.exists() else []
    exposed = lambda qids, others: sorted(q for q in qids if any(family(q) == family(o) and q != o for o in others))  # noqa: E731
    test_crossing = sorted(q for q in test if family(q) in crossing)
    params = json.loads((res / "tuning_dev.json").read_text())["params"]
    extractor = _extractor(args, "replay")
    embedder = make_embedder(args.embedder)
    out = {
        "meta": {"commit": git_commit()},
        "split": {
            "split_sha256": split_hash(QUESTIONS),
            "families_with_abs_variant": len({family(q) for q in _slices(["dev", "test"]) if q.endswith("_abs")}),
            "families_crossing_dev_test": crossing,
            "test150_members_of_crossing_families": test_crossing,
            "test150_sharing_a_family_with_dev30": exposed(test, dev),
            "qa_test_sharing_a_family_with_judge_calibration": exposed(qa_qids, calib_qids),
        },
        "tuning_config": {
            "tuning_grid_sha256": sha256_json(TUNING_GRID),
            "user_boost_grid_sha256": sha256_json(USER_BOOST_GRID),
            "frozen_params": params,
            "frozen_params_sha256": sha256_json(params),
        },
        "extraction_usage": extraction_usage(CACHE / "llm", args.extract_model),
        "same_day_evidence": same_day_evidence(QUESTIONS, GOLD),
        "gold_roles": {"test:150": gold_roles(QUESTIONS, GOLD, test), "dev:30": gold_roles(QUESTIONS, GOLD, dev)},
        "sensitivity_without_crossing_families": sensitivity(res / "retrieval_test.json", qa, set(test_crossing)),
        "store_patterns": {
            "test:150": store_patterns(QUESTIONS, test, embedder, extractor),
            "dev:30": store_patterns(QUESTIONS, dev, embedder, extractor),
        },
    }
    if qa.exists():
        out["judge_audit_sheet"] = judge_audit_sheet(qa, res / "judge_audit_sheet.csv")
    write_json(args.out, out)
    print(json.dumps({k: v for k, v in out.items() if k != "sensitivity_without_crossing_families"}, indent=1))


def cmd_crosscheck(args):
    from .embed import make_embedder
    from .evaluate import git_commit, write_json
    from .llamaindex_check import crosscheck

    out = crosscheck(QUESTIONS, GOLD, _slices(args.slices), make_embedder(args.embedder))
    out["meta"] = {"commit": git_commit(), "slices": args.slices}
    write_json(args.out, out)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


def cmd_calibrate(args):
    from .data import iter_questions
    from .evaluate import write_json
    from .judge import agreement, calibration_cases, judge
    from .llm import LLM

    qids = _slices(args.slices)
    qs = [
        {"qid": q.qid, "category": q.category, "question": q.question, "answer": q.answer}
        for q in iter_questions(QUESTIONS, set(qids))
        if q.qtype in ("knowledge-update", "temporal-reasoning")
    ]
    order = {q: i for i, q in enumerate(qids)}
    qs.sort(key=lambda q: order[q["qid"]])
    cases = calibration_cases(qs, args.pairs, args.abstention)
    llm = LLM(args.judge_model, "gemini", cache_dir=CACHE / "llm", rpm=args.rpm)
    for c in cases:
        c["verdict"] = judge(llm, c["category"], c["question"], c["answer"], c["candidate"])
    summary = agreement([c["label"] for c in cases], [c["verdict"] for c in cases])
    write_json(args.out, {"meta": {"judge_model": llm.label, "slices": args.slices}, "summary": summary, "cases": cases})
    print(json.dumps(summary, indent=1))


def cmd_demo(args):
    from .demo import DEMO_DIR, build
    from .embed import make_embedder

    print(json.dumps(build(DEMO_DIR, make_embedder(args.embedder), "replay" if args.replay else "live"), indent=1))


def cmd_report(args):
    from . import report

    res = Path(args.dir)
    parts = []
    if (res / "retrieval_test.json").exists():
        rt = res / "retrieval_test.json"
        parts += ["### Retrieval (test)", report.retrieval_tables(rt), "", report.category_table(rt, args.budget)]
        parts += ["", report.facts_block_line(rt), "", report.expansion_line(rt)]
    if (res / "qa_test.json").exists():
        parts += ["", "### QA (test)", report.qa_table(res / "qa_test.json")]
        if (res / "retrieval_test.json").exists():
            parts += ["", report.qa_join_line(res / "retrieval_test.json", res / "qa_test.json")]
    if (res / "judge_calibration.json").exists():
        parts += ["", report.calibration_line(res / "judge_calibration.json")]
    print("\n".join(parts))


def cmd_warmup(args):
    from .ingest import count_tokens, tiktoken_cache_dir

    count_tokens("warm")  # downloads cl100k_base into the cache on first use
    print(f"tokenizer cached in {tiktoken_cache_dir()}")
    if args.live:
        from .embed import default_model_dir, ensure_onnx_model

        ensure_onnx_model(default_model_dir())
        print(f"embedding model cached in {default_model_dir()}")


def cmd_serve(args):
    import uvicorn

    from .server import create_app

    uvicorn.run(create_app(mode=args.mode), host=args.host, port=args.port)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="recallgraph", description=__doc__)
    ap.add_argument("--env-file", help="read API keys from this dotenv file into the environment (never stored)")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, embed=True):
        if embed:
            p.add_argument("--embedder", default="onnx", choices=["onnx", "ollama", "hash"])
        p.add_argument("--extract-model", default=EXTRACT_MODEL)
        p.add_argument("--rpm", type=float, default=12, help="request rate limit per model")

    p = sub.add_parser("ingest", help="LongMemEval JSON -> data/lme, or a history JSON -> a memory database")
    p.add_argument("path")
    p.add_argument("--out")
    p.add_argument("--db", default="memory.sqlite")
    p.add_argument("--no-facts", action="store_true")
    p.add_argument("--replay", action="store_true", help="use recorded extraction responses only")
    common(p)
    p.set_defaults(fn=cmd_ingest)

    p = sub.add_parser("extract", help="extract facts for LongMemEval slices (fills the cache)")
    p.add_argument("slices", nargs="+", help="split:n, e.g. dev:30 test:150")
    p.add_argument("--workers", type=int, default=3)
    common(p, embed=False)
    p.set_defaults(fn=cmd_extract)

    p = sub.add_parser("embed", help="embed LongMemEval slices (fills the cache)")
    p.add_argument("slices", nargs="+")
    common(p)
    p.set_defaults(fn=cmd_embed)

    p = sub.add_parser("eval", help="retrieval recall or QA accuracy on LongMemEval slices")
    p.add_argument("what", choices=["retrieval", "qa"])
    p.add_argument("slices", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--params", help="JSON file with graph-arm params (from tuning on dev)")
    p.add_argument("--ablations", action="store_true")
    p.add_argument("--user-boost", help="JSON file with the hybrid+userboost factor (from tune-boost on dev); adds that control arm")
    p.add_argument("--types", help="comma-separated question types (qa)")
    p.add_argument("--arms", help="comma-separated arms (qa; default dense,hybrid,graph)")
    p.add_argument("--budget", type=int, default=2048)
    p.add_argument("--answer-model", default=ANSWER_MODEL)
    p.add_argument("--judge-model", default=JUDGE_MODEL)
    common(p)
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser("tune", help="grid-search graph-arm caps on dev slices")
    p.add_argument("slices", nargs="+")
    p.add_argument("--out", required=True)
    common(p)
    p.set_defaults(fn=cmd_tune)

    p = sub.add_parser("tune-boost", help="pick the hybrid+userboost factor on dev slices")
    p.add_argument("slices", nargs="+")
    p.add_argument("--out", required=True)
    common(p)
    p.set_defaults(fn=cmd_tune_boost)

    p = sub.add_parser("audit", help="compute the data, split and run facts the README quotes (results/audit.json)")
    p.add_argument("--dir", default="results")
    p.add_argument("--out", default="results/audit.json")
    common(p)
    p.set_defaults(fn=cmd_audit)

    p = sub.add_parser("crosscheck", help="compare the dense arm with a stock LlamaIndex retriever (needs the llamaindex extra)")
    p.add_argument("slices", nargs="+")
    p.add_argument("--out", required=True)
    common(p)
    p.set_defaults(fn=cmd_crosscheck)

    p = sub.add_parser("calibrate", help="judge agreement with labels known by construction")
    p.add_argument("slices", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--pairs", type=int, default=20)
    p.add_argument("--abstention", type=int, default=5)
    p.add_argument("--judge-model", default=JUDGE_MODEL)
    common(p, embed=False)
    p.set_defaults(fn=cmd_calibrate)

    p = sub.add_parser("demo", help="build the demo memory and record its answers")
    p.add_argument("action", choices=["build"])
    p.add_argument("--replay", action="store_true")
    common(p)
    p.set_defaults(fn=cmd_demo)

    p = sub.add_parser("report", help="print the results tables as markdown")
    p.add_argument("--dir", default="results")
    p.add_argument("--budget", default="1024", help="budget for the per-category table")
    p.set_defaults(fn=cmd_report)

    p = sub.add_parser("warmup", help="download the tokenizer once, so replay runs with no network (--live: the embedding model too)")
    p.add_argument("--live", action="store_true")
    p.set_defaults(fn=cmd_warmup)

    p = sub.add_parser("serve", help="serve the web demo")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--mode", choices=["live", "replay"])
    p.set_defaults(fn=cmd_serve)

    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(asctime)s %(name)s %(message)s")
    _env(args)
    args.fn(args)


if __name__ == "__main__":
    main()
