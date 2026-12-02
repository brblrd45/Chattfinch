"""The whole eval as one Markdown report: the retrieval ablation, routing, and the
hand-graded answer scores. Free: no model calls.

    .venv/bin/python scripts/eval_report.py                         # newest graded run
    .venv/bin/python scripts/eval_report.py --run data/eval_runs/baseline
    .venv/bin/python scripts/eval_report.py --out eval/RESULTS.md   # also write it to a file

Retrieval is measured live against the index (semantic only, with name
resolution as the bot runs it, and with the cross-encoder reranker added). Answer
scores come from a run made by scripts/answer_eval.py: graded by hand
(eval/RUBRIC.md), and, if scripts/check_support.py has been run on it, scored by
the automatic support check too. Both describe the full system, since grading every
configuration isn't practical. Held-out questions get their own rows throughout.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

from chattfinch import config, evaluation, grading, resolve, retrieval, router, support

GROUPS = [  # (label, predicate on a Question)
    ("tune: standard names", lambda q: q.split == "tune" and "alias" not in q.tags),
    ("tune: alternate names", lambda q: q.split == "tune" and "alias" in q.tags),
    ("holdout: standard names", lambda q: q.split == "holdout" and "alias" not in q.tags),
    ("holdout: alternate names", lambda q: q.split == "holdout" and "alias" in q.tags),
    ("**all**", lambda q: True),
]
ANSWER_GROUPS = [  # (label, predicate on a grades.csv row)
    ("tune", lambda row: row["split"] == "tune"),
    ("holdout", lambda row: row["split"] == "holdout"),
    ("standard names", lambda row: "alias" not in row["tags"].split()),
    ("alternate names", lambda row: "alias" in row["tags"].split()),
    ("**all**", lambda row: True),
]


def newest_run() -> Path | None:
    runs = [p for p in grading.RUNS_DIR.glob("*") if (p / "grades.csv").exists()]
    return max(runs, key=lambda p: (p / "grades.csv").stat().st_mtime) if runs else None


def retrieval_section(questions: list[evaluation.Question], k: int) -> list[str]:
    configurations = [("semantic only", retrieval.retrieve),
                      ("+ name resolution & neighbors",
                       lambda query, k: evaluation.retrieve_as_the_bot_does(query, k,
                                                                            rerank=False)),
                      ("+ reranker", evaluation.retrieve_with_reranking)]
    results = {label: evaluation.evaluate_retrieval(questions, retrieve, k).results
               for label, retrieve in configurations}
    lines = [f"## Retrieval (top {k} chunks)", "",
             "hit@1: the top chunk is about the right bird. section@1: the top passage is from "
             "the right bird *and* the section holding the answer. section: such a passage is "
             f"in the top {k}. With the bot's "
             "settings, each retrieved chunk also brings its neighbors in the same section "
             f"(up to {config.CONTEXT_MAX_CHUNKS} chunks in all); that completes sections "
             "but doesn't change these numbers.", "",
             "| Questions | n | "
             + " | ".join(f"{label}: hit@1 / section@1 / section" for label, _ in configurations)
             + " |", "|---|---|" + "---|" * len(configurations)]
    for label, keep in GROUPS:
        cells = []
        for name, _ in configurations:
            subset = [r for r in results[name] if keep(r.question)]
            s = evaluation.summarize(subset, k)
            cells.append(f"{s.hit_at_1:.0%} / {s.section_hit_at_1:.0%} / {s.section_hit_at_k:.0%}"
                         if s.n else "-")
        n = sum(keep(r.question) for r in results[configurations[0][0]])
        if n:
            lines.append(f"| {label} | {n} | " + " | ".join(cells) + " |")
    return lines + [""]


def routing_section(questions: list[evaluation.Question]) -> list[str]:
    routing = evaluation.evaluate_routing(questions, router.classify, resolve.resolve)
    correct = sum(r.route_ok and r.species_ok for r in routing)
    routed = Counter(r.question.route for r in routing if r.question.route != router.DESCRIPTIVE)
    asks = sum(r.question.route != router.DESCRIPTIVE and r.question.expect_declined
               for r in routing)
    lines = ["## Routing", "",
             f"**{correct} of {len(routing)}** questions take their expected path and, if routed, "
             f"look up the expected bird. Routed: {routed[router.STATUS]} status (IUCN snapshot), "
             f"{routed[router.LIVE]} live (eBird). Of these, {asks} "
             f"{'names' if asks == 1 else 'name'} no single bird, so the bot should ask which."]
    wrong = [r for r in routing if not (r.route_ok and r.species_ok)]
    for r in wrong:
        lines.append(f"- {r.question.id}: expected {r.question.route}, got {r.route}")
    return lines + [""]


def answers_section(run: Path) -> list[str]:
    rows = grading.load_grades(run / "grades.csv")
    total = grading.summarize_grades(rows)
    lines = [f"## Answers (run `{run.name}`, graded by hand)", "",
             "Mechanical checks over every question; scores (0–2, mean and share scoring 2) over "
             "the descriptive answers that were rightly given. See eval/RUBRIC.md.", "",
             "| Questions | n | behavior | cites a source | right bird | graded | faithful | complete | cited |",
             "|---|---|---|---|---|---|---|---|---|"]
    for label, keep in ANSWER_GROUPS:
        group = [row for row in rows if keep(row)]
        if not group:
            continue
        s = grading.summarize_grades(group)
        check = lambda name: "{}/{}".format(*s.checks[name]) if s.checks[name][1] else "-"
        score = lambda name: f"{s.means[name]:.2f} ({s.full_marks[name]:.0%})" if s.graded else "-"
        lines.append(f"| {label} | {s.n} | {check('behavior_ok')} | {check('has_citation')} | "
                     f"{check('right_bird')} | "
                     f"{s.graded} | {score('faithful')} | {score('complete')} | {score('cited')} |")
    checks = support.load_checks(run / "support.jsonl")
    if total.ungraded:
        covered = (f" The automatic check below covers "
                   f"{sum(row['id'] in checks for row in rows if needs_grade(row))} of them."
                   if checks else "")
        lines += ["", f"⚠ {total.ungraded} answers aren't graded by hand; the hand scores leave "
                      f"them out.{covered}"]
    lines += [""]
    if checks:
        lines += check_section(run, rows, checks)
    return lines


def needs_grade(row: dict) -> bool:
    return any(row[s] != "n/a" for s in grading.SCORES)


def check_section(run: Path, rows: list[dict], checks: dict[str, dict]) -> list[str]:
    """The automatic support check's scores, by the same groups as the hand grades."""
    lines = [f"## Answers (run `{run.name}`, automatic support check)", "",
             f"{config.JUDGE_MODEL} judges every sentence of each descriptive answer that was "
             "rightly given against the passages the bot was shown (scripts/check_support.py): "
             "**faithful** (is it supported by them?) and **cited** (does its citation support "
             "it?), on the rubric's 0–2 scale. It is not a hand grade. \"To read\" counts answers "
             "with an unsupported claim or a claim with no citation: those are for a person to "
             "read; partial support and a citation to the wrong passage are minor.", "",
             "| Questions | checked | faithful | cited | to read |", "|---|---|---|---|---|"]
    for label, keep in ANSWER_GROUPS:
        group = {row["id"]: checks[row["id"]] for row in rows if keep(row) and row["id"] in checks}
        if not group:
            continue
        s = support.summarize_checks(group)
        score = lambda name: f"{s.means[name]:.2f} ({s.full_marks[name]:.0%})"
        lines.append(f"| {label} | {s.checked} | {score('faithful')} | {score('cited')} | "
                     f"{len(s.to_read)} |")
    to_read = support.summarize_checks(checks).to_read
    if to_read:
        lines += ["", "To read: " + ", ".join(to_read) + "."]
    hand = {row["id"]: row for row in rows if row["id"] in checks}
    agreement = []
    for name in ("faithful", "cited"):
        pairs = [(int(row[name]), checks[i][name]) for i, row in hand.items()
                 if row[name] in ("0", "1", "2")]
        if pairs:
            agreement.append(f"{name} {sum(h == a for h, a in pairs)}/{len(pairs)}")
    if agreement:
        lines += ["", "Exact agreement with the hand grades in this run: "
                      + ", ".join(agreement) + "."]
    return lines + [""]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", type=Path, help="graded run folder (default: the newest)")
    parser.add_argument("--out", type=Path, help="also write the report to this file")
    parser.add_argument("-k", type=int, default=config.RETRIEVAL_K,
                        help=f"chunks retrieved per question (default {config.RETRIEVAL_K})")
    args = parser.parse_args()

    questions = evaluation.load_questions()
    held_out = sum(q.split == "holdout" for q in questions)
    lines = ["# Evaluation results", "",
             f"{len(questions)} questions, {held_out} of them held out (not tuned against, except that "
             "q29's answer prompted the prompt's subspecies rule).", ""]
    lines += retrieval_section(questions, args.k)
    lines += routing_section(questions)
    run = args.run or newest_run()
    if run is None:
        lines += ["## Answers", "", "No graded run yet: run scripts/answer_eval.py and grade it.", ""]
    else:
        try:
            lines += answers_section(run)
        except (FileNotFoundError, ValueError) as error:
            print(f"Error: {error}", file=sys.stderr)
            return 1
    report = "\n".join(lines)
    print(report)
    if args.out:
        args.out.write_text(report, encoding="utf-8")
        print(f"\n(written to {args.out})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
