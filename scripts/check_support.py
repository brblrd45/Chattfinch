"""Run the automatic support check over a stored eval run and compare it with the
hand-graded "faithful" and "cited" scores.

    .venv/bin/python scripts/check_support.py data/eval_runs/baseline
    .venv/bin/python scripts/check_support.py data/eval_runs/baseline data/eval_runs/neighbors
    .venv/bin/python scripts/check_support.py data/eval_runs/baseline --ids q10 q23

Judges every descriptive answer the run rightly gave (the ones graded by hand),
using the answer and passages stored in the run: nothing is regenerated. One judge
call per answer (Claude Haiku 5.5: a fraction of a cent each); verdicts are saved to
<run>/support.jsonl, and answers already judged there aren't judged again, so a
re-run only pays for what's new (--rejudge to start over).

For each run it first counts the problems found, by kind, and lists in full every
sentence a person should read: an unsupported claim, or a claim with no citation.
Partial support and a citation to the wrong passage are counted as minor. This part
needs no hand grades, so it is how a new run is checked.

Then it compares the check's two 0-2 scores with the hand grades: an agreement
table for each, per split (tune / holdout), and every disagreement with the
sentences the check flagged. Verdicts saved by an older version of the check are
judged again. That comparison decides whether the check can take over faithfulness
grading. If the judge's prompt is tuned against these results, the held-out
agreement is the number to trust.
"""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

from chattfinch import llm, support

VERSION = support.CHECK_VERSION  # saved verdicts from another version are judged again


def judged_records(run: Path, ids: set[str] | None) -> list[dict]:
    records = [json.loads(line) for line in (run / "answers.jsonl").read_text().splitlines()
               if line.strip()]
    return [r for r in records
            if r["expected"] == "answer" and r["observed"] == "answer"
            and r["route"] == "descriptive" and (ids is None or r["id"] in ids)]


def load_saved(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return {row["id"]: row for row in map(json.loads, path.read_text().splitlines()) if row}


def judge_run(run: Path, ids: set[str] | None, rejudge: bool) -> dict[str, dict]:
    saved_path = run / "support.jsonl"
    saved = {} if rejudge else {i: row for i, row in load_saved(saved_path).items()
                                if row.get("version") == VERSION}
    records = judged_records(run, ids)
    todo = [r for r in records if r["id"] not in saved]
    print(f"{run.name}: {len(records)} answers to check, {len(records) - len(todo)} already "
          f"judged, {len(todo)} judge calls")
    for record in todo:
        try:
            result = support.check(record["text"], record["sources"],
                                   renamed=[tuple(pair) for pair in record["renamed"]])
        except (llm.LLMError, ValueError) as error:
            print(f"  {record['id']}: failed ({error}); it will be retried next run")
            continue
        saved[record["id"]] = {
            "id": record["id"], "version": VERSION,
            "faithful": result.faithful, "cited": result.cited,
            "verdicts": [{"number": v.sentence.number, "text": v.sentence.text,
                          "citation_numbers": list(v.sentence.covering), "support": v.support,
                          "citation": v.citation, "reason": v.reason}
                         for v in result.verdicts]}
        print(f"  {record['id']}: faithful {result.faithful}, cited {result.cited}"
              + (f" ({len(result.flagged)} flagged)" if result.flagged else ""))
    with saved_path.open("w", encoding="utf-8") as f:
        for row in saved.values():
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {i: row for i, row in saved.items() if ids is None or i in ids}


def print_problems(run: str, rows: dict[str, dict]) -> None:
    """Counts of each kind of problem, then every serious one in full."""
    found = support.problems(rows)
    plural = lambda n, word: f"{n} {word}{'' if n == 1 else 's'}"
    print(f"\n{run}: problems in {plural(len(rows), 'checked answer')}")
    for kind in support.SERIOUS + support.MINOR:
        hits = [p for p in found if p.kind == kind]
        note = "read these" if kind in support.SERIOUS else "minor"
        print(f"  {kind:16} {plural(len(hits), 'sentence'):>13} in "
              f"{plural(len({p.answer_id for p in hits}), 'answer'):<11} ({note})")
    serious: dict[tuple[str, int], list[support.Problem]] = {}
    for p in found:
        if p.serious:
            serious.setdefault((p.answer_id, p.number), []).append(p)
    if serious:
        print("\nRead these:")
    for (answer_id, number), group in serious.items():
        print(f"  {run}/{answer_id} sentence {number} "
              f"[{' / '.join(p.kind for p in group)}] {group[0].text}")
        for reason in dict.fromkeys(p.reason for p in group if p.reason):
            print(f"      reason: {reason}")


def hand_grades(run: Path) -> dict[str, dict]:
    path = run / "grades.csv"
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as f:
        return {row["id"]: row for row in csv.DictReader(f)}


def compare(pairs: list[tuple[str, str, dict, dict]], score: str) -> None:
    """pairs: (run, split, hand-grade row, saved check row). `score`: faithful or cited."""
    graded = [(run, split, int(grade[score]), row[score], row) for run, split, grade, row in pairs
              if grade.get(score) in ("0", "1", "2")]
    if not graded:
        return
    print(f"\nAgreement on {score} (rows: hand grade, columns: automatic check)")
    counts = Counter((hand, auto) for _, _, hand, auto, _ in graded)
    print("          auto 0  auto 1  auto 2")
    for hand in (0, 1, 2):
        print(f"  hand {hand}  " + "".join(f"{counts[(hand, auto)]:>7} " for auto in (0, 1, 2)))
    for label, keep in (("all", lambda s: True), ("tune", lambda s: s == "tune"),
                        ("holdout", lambda s: s == "holdout")):
        group = [g for g in graded if keep(g[1])]
        if group:
            same = sum(hand == auto for _, _, hand, auto, _ in group)
            print(f"  {label:8} exact agreement {same}/{len(group)} ({same / len(group):.0%})")
    low = [g for g in graded if g[2] < 2]
    if low:
        print(f"  hand-graded below 2 that the check also scored below 2: "
              f"{sum(g[3] < 2 for g in low)}/{len(low)}")

    disagreements = [g for g in graded if g[2] != g[3]]
    if disagreements:
        print(f"\nDisagreements on {score}:")
    for run, split, hand, auto, row in disagreements:
        print(f"  {run}/{row['id']} ({split}): hand {hand}, check {auto}")
        for v in row["verdicts"]:
            problem = (v["support"] in (support.PARTIAL, support.UNSUPPORTED) if score == "faithful"
                       else v["citation"] in (support.CITATION_WRONG, support.UNCITED))
            if problem:
                label = v["support"] if score == "faithful" else v["citation"]
                print(f"    [{label}] {v['text'][:110]}")
                if v["reason"]:
                    print(f"      reason: {v['reason'][:180]}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("runs", nargs="+", type=Path, help="run folders under data/eval_runs/")
    parser.add_argument("--ids", nargs="+", help="only these question ids")
    parser.add_argument("--rejudge", action="store_true",
                        help="judge again, ignoring saved verdicts")
    args = parser.parse_args()
    ids = set(args.ids) if args.ids else None

    pairs = []
    for run in args.runs:
        if not (run / "answers.jsonl").exists():
            print(f"No answers.jsonl in {run}", file=sys.stderr)
            return 1
        saved = judge_run(run, ids, args.rejudge)
        print_problems(run.name, saved)
        grades = hand_grades(run)
        for question_id, row in saved.items():
            grade = grades.get(question_id)
            if grade is not None:
                pairs.append((run.name, grade["split"], grade, row))
    if pairs:
        compare(pairs, "faithful")
        compare(pairs, "cited")
    else:
        print("\nNo hand-graded answers to compare with.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
