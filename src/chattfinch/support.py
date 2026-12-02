"""The automatic support check (day 6): are an answer's sentences supported by
its passages, and do its citations point at the passages that support them?

It asks two questions per sentence, matching two of eval/RUBRIC.md's hand scores:

  faithful  Is the sentence supported by the passages the bot was shown?
            supported     everything it states is in the passages (rewording is fine)
            partial       its main point is, but a minor detail goes beyond them
            unsupported   its main point isn't stated there, or contradicts them,
                          even if it is a reasonable inference
            not_a_claim   no factual claim ("the sources don't say how long it lives")
  cited     Does the citation covering it support it? A sentence's citation is
            its own [n], or, if it has none, that of the next cited sentence in the
            same paragraph: answers often cite once at the end of a run of
            sentences. A claim with no covering citation is uncited.

Each gives an answer a 0-2 score on the rubric's scale, so the check can be
compared with the hand grades (scripts/check_support.py):
  faithful  0 if any sentence is unsupported, 1 if any is partial, else 2
  cited     2 if every claim's citation supports it; 0 if no claim is cited, or if
            most claims' citations are missing or don't support them; else 1

The judge also sees the names note the bot was given ("common goatsucker" means
the Eurasian Nightjar), so naming a bird by the user's name or its scientific name
isn't mistaken for an unsupported claim.
"""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from chattfinch import citations, llm

SUPPORTED, PARTIAL, UNSUPPORTED, NOT_A_CLAIM = "supported", "partial", "unsupported", "not_a_claim"
VERDICTS = (SUPPORTED, PARTIAL, UNSUPPORTED, NOT_A_CLAIM)
# Citation outcomes per sentence.
CITATION_OK, CITATION_WRONG, UNCITED, NO_CLAIM = "supports", "doesn't support", "uncited", "n/a"
# How the eval reads the check (day 6): an unsupported claim or a claim with no citation
# is worth a person's reading; partial support and a citation to the wrong passage (the
# right one was shown too) are minor. On the rerank run, the answers the check scored 0
# were exactly the ones judged serious by hand.
SERIOUS = (UNSUPPORTED, UNCITED)
MINOR = (PARTIAL, CITATION_WRONG)
# The version of the check that saved checks were made with (scripts/check_support.py
# writes it). Checks saved by another version are judged again, and not reported.
CHECK_VERSION = 2

# A sentence ends at . ! ? (optionally after citation markers) before a capital,
# quote or bracket. Digits don't start sentences, so "c. 1758" stays whole.
_SENTENCE_END = re.compile(r'(?<=[.!?])\s+(?=[A-Z"“(])')
_PARAGRAPH = re.compile(r"\n\s*\n|\n")

SYSTEM_PROMPT = """\
You check an answer that a bird-information bot wrote from numbered source passages. \
For each numbered sentence of the answer, answer two separate questions.

1. support: is the sentence supported by the passages? Judge it against all the \
passages given, not only the ones it cites. Use only the passages, never your own \
knowledge: a true statement the passages don't make is unsupported.
- supported: everything the sentence states is stated in the passages, or follows \
directly from them. Rewording is fine.
- partial: its main point is stated in the passages, but a minor detail goes beyond \
them: a small embellishment, a generalization slightly broader than the text, or a \
hedge in the passage ("likely", "may", "could") dropped from a secondary detail.
- unsupported: its main point is not stated in the passages, or contradicts them. \
This includes a main point that is only a reasonable inference from them, and a \
hedged statement in the passage presented as settled fact when it is the sentence's \
main point.
- not_a_claim: it states no fact about the world, for example a remark that the \
sources don't cover something, or a sentence that only introduces what follows.

2. citation_supports: do the passages listed as the sentence's citation (shown after \
it as "citation") support it? Answer true or false. A sentence with no citation, or \
that isn't a claim, gets true; it is handled separately.

Names: the bot was told which bird each name in the question refers to (listed \
under <names>). Calling the bird by the name the user used, by its canonical name or \
by its scientific name is not a claim to check.

For anything other than supported with citation_supports true, give a short reason \
naming what isn't supported. Otherwise the reason may be empty."""

SCHEMA = {
    "type": "object",
    "properties": {
        "verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "sentence": {"type": "integer"},
                    "support": {"type": "string", "enum": list(VERDICTS)},
                    "citation_supports": {"type": "boolean"},
                    "reason": {"type": "string"},
                },
                "required": ["sentence", "support", "citation_supports", "reason"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["verdicts"],
    "additionalProperties": False,
}

JudgeJson = Callable[[str, str, dict], dict]  # llm.generate_json's signature


@dataclass(frozen=True)
class Sentence:
    number: int
    text: str
    cited: tuple[int, ...]  # its own [n] markers
    covering: tuple[int, ...]  # its citation: its own, or the next cited sentence's in the paragraph


@dataclass(frozen=True)
class Verdict:
    sentence: Sentence
    support: str
    citation: str  # CITATION_OK / CITATION_WRONG / UNCITED / NO_CLAIM
    reason: str


@dataclass(frozen=True)
class SupportResult:
    verdicts: tuple[Verdict, ...]

    @property
    def faithful(self) -> int:
        """Faithfulness on the rubric's 0-2 scale."""
        found = {v.support for v in self.verdicts}
        return 0 if UNSUPPORTED in found else 1 if PARTIAL in found else 2

    @property
    def cited(self) -> int:
        """Citation quality on the rubric's 0-2 scale."""
        claims = [v for v in self.verdicts if v.citation != NO_CLAIM]
        problems = [v for v in claims if v.citation != CITATION_OK]
        if not problems:
            return 2
        if all(v.citation == UNCITED for v in claims) or len(problems) * 2 > len(claims):
            return 0
        return 1

    @property
    def flagged(self) -> tuple[Verdict, ...]:
        """Sentences with a support or citation problem."""
        return tuple(v for v in self.verdicts
                     if v.support in (PARTIAL, UNSUPPORTED)
                     or v.citation in (CITATION_WRONG, UNCITED))


@dataclass(frozen=True)
class Problem:
    """One flagged sentence of a saved check (check_support.py's support.jsonl)."""
    answer_id: str
    number: int  # the sentence's number within its answer
    kind: str  # one of SERIOUS or MINOR
    text: str
    reason: str

    @property
    def serious(self) -> bool:
        return self.kind in SERIOUS


def problems(rows: dict[str, dict]) -> list[Problem]:
    """Every problem in saved checks ({answer id: row}), by answer id and sentence. A
    sentence with both a support and a citation problem appears once for each."""
    return [Problem(answer_id, v["number"], kind, v["text"], v["reason"])
            for answer_id in sorted(rows) for v in rows[answer_id]["verdicts"]
            for kind in (v["support"], v["citation"]) if kind in SERIOUS + MINOR]


def load_checks(path: Path) -> dict[str, dict]:
    """The saved checks of the current version in a run's support.jsonl, by answer id
    ({} if there is no file)."""
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    return {row["id"]: row for row in rows if row.get("version") == CHECK_VERSION}


@dataclass(frozen=True)
class CheckSummary:
    checked: int  # answers with a saved check
    means: dict[str, float]  # "faithful" / "cited" -> mean on the 0-2 scale
    full_marks: dict[str, float]  # ... share scoring 2
    to_read: tuple[str, ...]  # answers with a serious problem, which a person should read


def summarize_checks(rows: dict[str, dict]) -> CheckSummary:
    """The check's scores over saved checks ({answer id: row})."""
    share = lambda count: count / len(rows) if rows else 0.0
    serious = {p.answer_id for p in problems(rows) if p.serious}
    return CheckSummary(
        checked=len(rows),
        means={s: share(sum(row[s] for row in rows.values())) for s in ("faithful", "cited")},
        full_marks={s: share(sum(row[s] == 2 for row in rows.values()))
                    for s in ("faithful", "cited")},
        to_read=tuple(sorted(serious)))


def split_sentences(text: str) -> list[Sentence]:
    """Numbered sentences, each with its own citations and the citation covering it
    (its own, else that of the next cited sentence in the same paragraph)."""
    sentences, number = [], 0
    for paragraph in _PARAGRAPH.split(text):
        pieces = [p.strip() for p in _SENTENCE_END.split(paragraph) if p.strip()]
        own = [tuple(citations.cited_numbers(piece)) for piece in pieces]
        covering, carried = [], ()
        for cited in reversed(own):  # a citation covers the uncited sentences before it
            carried = cited or carried
            covering.append(carried)
        covering.reverse()
        for piece, cited, cover in zip(pieces, own, covering):
            number += 1
            sentences.append(Sentence(number, piece, cited, cover))
    return sentences


def build_message(sentences: list[Sentence], sources: list[dict],
                  renamed: list[tuple[str, str]] = ()) -> str:
    """The judge's input: every passage the bot was shown, the names note, then the
    numbered sentences with their citations. `sources` are rag.Source fields."""
    passages = [f'<passage number="{s["number"]}" species="{s["common_name"]}" '
                f'section="{s["section"]}">\n{s["text"]}\n</passage>' for s in sources]
    names = "".join(f'"{asked}" in the question means the {common}.\n' for asked, common in renamed)
    lines = [f'{s.number}. {s.text}\n   (citation: {", ".join(map(str, s.covering)) or "none"})'
             for s in sentences]
    return ("<passages>\n" + "\n\n".join(passages) + "\n</passages>\n\n"
            + (f"<names>\n{names}</names>\n\n" if names else "")
            + "<answer_sentences>\n" + "\n".join(lines) + "\n</answer_sentences>")


def check(answer_text: str, sources: list[dict], judge: JudgeJson = llm.generate_json,
          renamed: list[tuple[str, str]] = ()) -> SupportResult:
    """Verdicts for every sentence of an answer. Raises llm.LLMError if the judge
    fails, and ValueError if it skips or invents a sentence number."""
    sentences = split_sentences(answer_text)
    if not sentences:
        return SupportResult(())
    reply = judge(SYSTEM_PROMPT, build_message(sentences, sources, renamed), SCHEMA)
    by_number = {item["sentence"]: item for item in reply["verdicts"]}
    expected = {s.number for s in sentences}
    if set(by_number) != expected:
        raise ValueError(f"The judge returned verdicts for sentences {sorted(by_number)}, "
                         f"expected {sorted(expected)}")
    verdicts = []
    for s in sentences:
        item = by_number[s.number]
        if item["support"] == NOT_A_CLAIM:
            citation = NO_CLAIM
        elif not s.covering:
            citation = UNCITED
        else:
            citation = CITATION_OK if item["citation_supports"] else CITATION_WRONG
        verdicts.append(Verdict(s, item["support"], citation, item["reason"]))
    return SupportResult(tuple(verdicts))
