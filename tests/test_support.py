"""The support check with a fake judge: sentence splitting and carried-back
citations, the judge's input, and the faithful and cited scores."""

import json

import pytest

from chattfinch import support

ANSWER = ("The bustard faces many threats. Bustards fly into overhead power cables [2]. "
          "Companies buried the dangerous cables [2][3]. It was described c. 1758 [1].\n\n"
          "The sources don't say how many die each year. Foxes take chicks.")
SOURCES = [
    {"number": 1, "common_name": "Great Bustard", "section": "Taxonomy", "text": "Described 1758."},
    {"number": 2, "common_name": "Great Bustard", "section": "Threats", "text": "Cables kill them."},
    {"number": 3, "common_name": "Great Bustard", "section": "Threats", "text": "Cables were buried."},
]


def test_an_uncited_sentence_is_covered_by_the_next_cited_one_in_its_paragraph():
    sentences = support.split_sentences(ANSWER)
    assert [(s.number, s.cited, s.covering) for s in sentences] == [
        (1, (), (2,)),       # carried back from sentence 2
        (2, (2,), (2,)),
        (3, (2, 3), (2, 3)),
        (4, (1,), (1,)),     # not split at "c. 1758"
        (5, (), ()),         # new paragraph: nothing later to carry back
        (6, (), ()),
    ]
    assert support.split_sentences("  ") == []


def test_the_judge_sees_every_passage_the_names_note_and_each_citation():
    message = support.build_message(support.split_sentences(ANSWER), SOURCES,
                                    renamed=[("Otis tarda", "Great Bustard")])
    assert message.count("<passage number=") == 3
    assert '<names>\n"Otis tarda" in the question means the Great Bustard.\n</names>' in message
    assert "1. The bustard faces many threats.\n   (citation: 2)" in message
    assert "6. Foxes take chicks.\n   (citation: none)" in message
    assert "<names>" not in support.build_message(support.split_sentences(ANSWER), SOURCES)


def fake_judge(rows):
    calls = []

    def judge(system, user, schema):
        calls.append((system, user, schema))
        return {"verdicts": [{"sentence": n, "support": v, "citation_supports": ok, "reason": "r"}
                             for n, (v, ok) in enumerate(rows, 1)]}
    judge.calls = calls
    return judge


ALL_GOOD = [("supported", True)] * 4 + [("not_a_claim", True), ("supported", True)]


def run(rows):
    return support.check(ANSWER, SOURCES, judge=fake_judge(rows))


def test_citations_are_classified_from_the_text_and_the_judge():
    result = run(ALL_GOOD[:2] + [("supported", False)] + ALL_GOOD[3:])
    assert [v.citation for v in result.verdicts] == [
        "supports", "supports", "doesn't support", "supports", "n/a", "uncited"]


@pytest.mark.parametrize("supports, faithful", [
    (["supported"] * 4 + ["not_a_claim", "supported"], 2),
    (["supported", "partial", "supported", "supported", "not_a_claim", "supported"], 1),
    (["supported", "partial", "unsupported", "supported", "not_a_claim", "supported"], 0),
])
def test_faithful_follows_the_worst_sentence(supports, faithful):
    assert run([(v, True) for v in supports]).faithful == faithful


def test_cited_scores():
    # One claim (sentence 6) has no covering citation: a problem, not a majority.
    assert run(ALL_GOOD).cited == 1
    # Sentence 6 not a claim: every claim's citation supports it.
    assert run(ALL_GOOD[:5] + [("not_a_claim", True)]).cited == 2
    # Most claims' citations don't support them.
    bad = [("supported", False)] * 4 + [("not_a_claim", True), ("supported", True)]
    assert run(bad).cited == 0


def test_no_citations_at_all_scores_zero_for_cited():
    result = support.check("Foxes take chicks. Dogs do too.", SOURCES,
                           judge=fake_judge([("supported", True)] * 2))
    assert result.faithful == 2 and result.cited == 0


def test_flagged_covers_support_and_citation_problems():
    rows = [("supported", True), ("partial", True), ("supported", False), ("supported", True),
            ("not_a_claim", True), ("supported", True)]
    assert [v.sentence.number for v in run(rows).flagged] == [2, 3, 6]


def test_a_judge_that_skips_a_sentence_is_an_error():
    with pytest.raises(ValueError, match="expected \\[1, 2, 3, 4, 5, 6\\]"):
        run(ALL_GOOD[:5])


def test_an_empty_answer_needs_no_judge():
    def judge(*args):
        raise AssertionError("should not be called")
    result = support.check("", SOURCES, judge=judge)
    assert result.faithful == 2 and result.cited == 2


def test_the_schema_matches_the_verdicts():
    item = support.SCHEMA["properties"]["verdicts"]["items"]
    assert item["properties"]["support"]["enum"] == list(support.VERDICTS)
    assert item["required"] == ["sentence", "support", "citation_supports", "reason"]
    assert item["additionalProperties"] is False and support.SCHEMA["additionalProperties"] is False


def test_the_prompt_keeps_inferences_out_of_partial():
    assert "only a reasonable inference" in support.SYSTEM_PROMPT
    assert "<names>" in support.SYSTEM_PROMPT


def saved_row(*verdicts):
    return {"verdicts": [{"number": n, "text": f"Sentence {n}.", "support": s, "citation": c,
                          "reason": r} for n, s, c, r in verdicts]}


def test_problems_lists_each_flagged_kind_by_answer_and_marks_the_serious_ones():
    rows = {
        "q02": saved_row((1, support.SUPPORTED, support.CITATION_OK, ""),
                         (2, support.PARTIAL, support.CITATION_OK, "drops 'often'")),
        "q01": saved_row((1, support.UNSUPPORTED, support.CITATION_WRONG, "not in [2]"),
                         (2, support.SUPPORTED, support.UNCITED, ""),
                         (3, support.NOT_A_CLAIM, support.NO_CLAIM, "")),
    }
    found = support.problems(rows)
    assert [(p.answer_id, p.number, p.kind, p.serious) for p in found] == [
        ("q01", 1, support.UNSUPPORTED, True),
        ("q01", 1, support.CITATION_WRONG, False),
        ("q01", 2, support.UNCITED, True),
        ("q02", 2, support.PARTIAL, False),
    ]
    assert found[0].reason == "not in [2]" and found[0].text == "Sentence 1."
    assert support.problems({}) == []


def test_load_checks_keeps_only_the_current_version(tmp_path):
    path = tmp_path / "support.jsonl"
    assert support.load_checks(path) == {}
    path.write_text("\n".join(json.dumps(row) for row in [
        {"id": "q01", "version": support.CHECK_VERSION, "faithful": 2, "cited": 2, "verdicts": []},
        {"id": "q02", "faithful": 0, "cited": 0, "verdicts": []},  # saved by version 1
    ]) + "\n", encoding="utf-8")
    assert list(support.load_checks(path)) == ["q01"]


def test_summarize_checks_scores_and_lists_the_answers_to_read():
    rows = {
        "q01": {**saved_row((1, support.UNSUPPORTED, support.CITATION_OK, "")),
                "faithful": 0, "cited": 2},
        "q02": {**saved_row((1, support.PARTIAL, support.CITATION_OK, "")), "faithful": 1, "cited": 2},
        "q03": {**saved_row((1, support.SUPPORTED, support.UNCITED, "")), "faithful": 2, "cited": 1},
    }
    s = support.summarize_checks(rows)
    assert s.checked == 3
    assert s.means == {"faithful": 1.0, "cited": pytest.approx(5 / 3)}
    assert s.full_marks == {"faithful": pytest.approx(1 / 3), "cited": pytest.approx(2 / 3)}
    assert s.to_read == ("q01", "q03")  # unsupported, uncited; q02's partial is minor
    empty = support.summarize_checks({})
    assert (empty.checked, empty.means["faithful"], empty.to_read) == (0, 0.0, ())
