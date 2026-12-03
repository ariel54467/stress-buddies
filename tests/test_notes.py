"""Phase 2 library tests: PDF parsing, chunking, search, cited answers (offline and with a fake Claude that
returns real SDK objects), quiz generation, validation and grading. No model downloads, no network."""

from types import SimpleNamespace

import numpy as np
import pytest
from anthropic.types.beta import BetaMessage

from stressbuddies.notes.chat import Passage, answer_question, extractive_answer, in_notes, search_result_blocks
from stressbuddies.notes.chunking import chunk_pages
from stressbuddies.notes.embed import HashingEmbedder
from stressbuddies.notes.llm import FALLBACK_BETA, LLMConfig, LLMUnavailable
from stressbuddies.notes.pdf import Page, PdfError, parse_pdf
from stressbuddies.notes.quiz import (
    Concept,
    Question,
    build_quiz,
    gives_away,
    grade,
    grade_rules,
    is_quiz_page,
    topic_slug,
    validate,
)
from stressbuddies.notes.retrieval import BM25, SearchIndex, rrf, summarize_ranks
from stressbuddies.notes.sample_lectures import DECKS, build_deck_pdf
from stressbuddies.notes.text import language, slug, tokens


@pytest.fixture(scope="module")
def decks(tmp_path_factory):
    d = tmp_path_factory.mktemp("decks")
    return {k: parse_pdf(build_deck_pdf(k, d / f"{k}.pdf")) for k in DECKS}


# ----------------------------------------------------------------------------------------------- text
@pytest.mark.parametrize("text,lang", [
    ("What is a virtual short?", "en"), ("收斂區是什麼？", "zh"), ("什麼是 virtual short？", "mixed"),
    ("Laplace transform 的 ROC 是什麼？", "mixed"), ("12345 = ?", "none"),
])
def test_language(text, lang):
    assert language(text) == lang


def test_tokens_mix_english_words_and_chinese_pairs():
    toks = tokens("What are the Poles 極點 of H(s)?")
    assert "pole" in toks and "極點" in toks  # plural stemmed, Chinese as character pairs
    assert "what" not in toks and "the" not in toks  # stopwords
    assert "什麼" not in tokens("收斂區是什麼")  # question words carry no topic


@pytest.mark.parametrize("heading,expected", [
    ("Region of Convergence (ROC) 收斂區", "region-of-convergence-roc"),
    ("Properties 性質 (2)", "properties"),
    ("Same X(s), different ROC 同一個 X(s)，不同的 ROC", "same-x-s-different-roc"),
    ("鏈結法 Separate chaining", "separate-chaining"),
    ("負載因子", "負載因子"),
])
def test_slug(heading, expected):
    assert slug(heading) == expected


# ------------------------------------------------------------------------------------------------ PDF
def test_parse_pdf_titles_footers_and_figure_page(decks):
    lap = decks["laplace"]
    assert len(lap.pages) == 16
    assert lap.pages[4].heading == "Region of Convergence (ROC) 收斂區"
    assert lap.pages[4].lang == "mixed"
    for p in lap.pages:  # the repeated footer and page numbers are gone
        assert "Signals and Systems · Lecture 6" not in p.text
        assert not any(line.strip().isdigit() for line in p.text.split("\n"))
    fig = lap.pages[14]
    assert fig.text == "" and fig.needs_ocr
    assert lap.pages_without_text == [15]
    assert any("OCR" in w for w in lap.warnings)


def test_pages_that_all_say_the_same_thing_are_not_a_scan():
    """fix/upload-size-proxy: when every line repeats on every page, the header/footer filter used to drop
    all of it and the PDF was rejected as "a scan? OCR is not supported"."""
    import pymupdf

    doc = pymupdf.open()
    for i in range(4):
        page = doc.new_page()
        page.insert_text((60, 60), f"Feedback amplifiers ({i + 1})", fontsize=18)
        page.insert_text((60, 100), "Loop gain T = A*beta sets the closed-loop gain.", fontsize=11)
    parsed = parse_pdf(doc.tobytes(), "same.pdf")
    assert [p.text != "" for p in parsed.pages] == [True] * 4
    assert "Loop gain" in parsed.pages[0].text


def test_wrapped_lines_are_joined(decks):
    page5 = decks["opamp"].pages[4].text
    assert "from the output to the inverting input" in page5  # one bullet, even though it wrapped
    assert decks["hashing"].pages[4].lang in ("zh", "mixed")


def test_not_a_pdf_is_rejected():
    with pytest.raises(PdfError):
        parse_pdf(b"%PDF-1.7 this is not really a pdf")


def test_chunks_are_one_per_slide_and_never_span_pages(decks):
    chunks = chunk_pages(decks["opamp"].pages)
    assert [c.page for c in chunks] == list(range(1, 16))
    long_page = Page(1, "Long notes\n" + "\n".join(f"Sentence number {i} about op-amps and feedback loops."
                                                   for i in range(120)), "Long notes", "en")
    parts = chunk_pages([long_page], max_tokens=120)
    assert len(parts) > 3 and {c.page for c in parts} == {1}
    assert all(c.text.startswith("Long notes") for c in parts)  # each window keeps the title


# --------------------------------------------------------------------------------------------- search
def test_bm25_and_fusion():
    docs = [tokens(t) for t in ["inverting amplifier gain −R2/R1", "slew rate V/µs", "雜湊表 碰撞 處理"]]
    bm = BM25(docs)
    assert np.argmax(bm.scores(tokens("What is slew rate?"))) == 1
    assert np.argmax(bm.scores(tokens("雜湊表的碰撞"))) == 2
    fused = rrf(np.array([0.9, 0.1, 0.2]), np.array([0.0, 5.0, 0.0]))
    assert fused.argmax() in (0, 1) and fused[2] < max(fused[0], fused[1])


def test_search_index_and_metrics():
    emb = HashingEmbedder()
    texts = ["Inverting amplifier: gain = −R2/R1", "Slew rate: maximum rate of change of the output",
             "Load factor α = n / m"]
    idx = SearchIndex(texts, emb.embed_passages(texts), mode="hybrid")
    hits = idx.search("What is the slew rate?", emb.embed_queries(["What is the slew rate?"])[0], k=2)
    assert hits[0].index == 1 and hits[0].similarity > hits[1].similarity
    assert summarize_ranks([1, 2, None, 1]) == {"recall@1": 0.5, "recall@3": 0.75, "recall@5": 0.75,
                                                "mrr@10": 0.625}


def test_hashing_embedder_is_deterministic_and_normalised():
    a = HashingEmbedder().embed_passages(["收斂區 ROC", "op-amp"])
    b = HashingEmbedder().embed_passages(["收斂區 ROC", "op-amp"])
    assert np.allclose(a, b) and np.allclose(np.linalg.norm(a, axis=1), 1)


# ------------------------------------------------------------------------------------------------ chat
def _passages(deck, pages, sims):
    return [Passage(1, deck.title, p, deck.pages[p - 1].heading, deck.pages[p - 1].text, s)
            for p, s in zip(pages, sims, strict=True)]


def test_offline_answer_quotes_the_page_it_cites(decks):
    ps = _passages(decks["opamp"], [5, 6], [0.8, 0.6])
    ans = extractive_answer("What is the closed-loop gain of an inverting amplifier?", ps, min_similarity=0.5)
    assert ans.grounded and ans.in_notes and ans.mode == "offline"
    assert ans.citations[0].page == 5 and "−R2 / R1" in ans.answer
    assert "[1]" in ans.answer


def test_in_notes_keyword_rescue(decks):
    p4 = _passages(decks["opamp"], [4], [0.47])  # page 4 literally says "virtual short"
    assert in_notes("What is a virtual short?", p4, min_similarity=0.54)
    assert not in_notes("What is a virtual short?", p4, min_similarity=0.60)  # too far below the threshold
    assert not in_notes("How does TCP congestion control work?", p4, min_similarity=0.54)  # no shared words
    assert in_notes("anything", _passages(decks["opamp"], [4], [0.7]), min_similarity=0.54)


def test_offline_answer_says_when_notes_dont_cover_it(decks):
    ps = _passages(decks["opamp"], [5], [0.2])
    ans = extractive_answer("TCP 壅塞控制是怎麼運作的？", ps, min_similarity=0.5)
    # 中文 sentence + an English term = "mixed" (the buddy answers the same way); 筆記 = notes
    assert not ans.grounded and not ans.citations and ans.language == "mixed"
    assert "筆記" in ans.answer and "p. 5" in ans.answer  # points to the closest page anyway


class FakeMessages:
    def __init__(self, reply=None, error=None, parsed=None):
        self.reply, self.error, self.parsed, self.calls = reply, error, list(parsed or []), []

    def create(self, **kw):
        self.calls.append(kw)
        if self.error:
            raise self.error
        return self.reply

    def parse(self, **kw):
        self.calls.append(kw)
        if self.error:
            raise self.error
        data = self.parsed.pop(0)
        return SimpleNamespace(stop_reason="end_turn", parsed_output=kw["output_format"].model_validate(data))


def fake_client(**kw):
    return SimpleNamespace(beta=SimpleNamespace(messages=FakeMessages(**kw)))


def message(blocks, stop_reason="end_turn"):
    return BetaMessage.model_validate({"id": "msg_test", "type": "message", "role": "assistant",
                                       "model": "claude-opus-5-5", "content": blocks, "stop_reason": stop_reason,
                                       "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}})


def test_claude_answer_maps_citations_to_pages(decks):
    ps = _passages(decks["opamp"], [5, 6], [0.8, 0.6])
    cite = {"type": "search_result_location", "cited_text": "Closed-loop gain: v_O / v_I = −R2 / R1",
            "source": "notes://document/1/page/5", "title": "x", "search_result_index": 0,
            "start_block_index": 3, "end_block_index": 4}
    reply = message([{"type": "thinking", "thinking": "", "signature": "s"},
                     {"type": "text", "text": "It's −R2/R1", "citations": [cite]},
                     {"type": "text", "text": ", so 10k over 1k gives −10.", "citations": None}])
    client = fake_client(reply=reply)
    ans = answer_question("inverting amp gain?", ps, 0.5, client=client, cfg=LLMConfig())
    assert ans.mode == "claude" and ans.grounded
    assert ans.answer == "It's −R2/R1 [1], so 10k over 1k gives −10."
    assert [(c.n, c.page) for c in ans.citations] == [(1, 5)]
    call = client.beta.messages.calls[0]
    assert call["model"] == "claude-opus-5-5" and call["output_config"] == {"effort": "low"}
    assert call["betas"] == [FALLBACK_BETA] and call["fallbacks"] == "default"
    results = [b for b in call["messages"][-1]["content"] if b["type"] == "search_result"]
    assert len(results) == 2 and all(r["citations"] == {"enabled": True} for r in results)
    assert results[0]["source"] == "notes://document/1/page/5"


def test_claude_refusal_and_errors(decks):
    import anthropic
    import httpx2

    ps = _passages(decks["opamp"], [5], [0.8])
    refused = answer_question("q", ps, 0.5, client=fake_client(reply=message([], "refusal")))
    assert refused.mode == "claude" and not refused.citations and "declined" in refused.note
    err = anthropic.APIConnectionError(request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages"))
    offline = answer_question("closed-loop gain inverting", ps, 0.5, client=fake_client(error=err))
    assert offline.mode == "offline" and offline.citations and "reach" in offline.note


def test_search_result_blocks_one_block_per_line(decks):
    blocks = search_result_blocks(_passages(decks["laplace"], [5], [0.9]))
    assert blocks[0]["title"].endswith("p. 5")
    assert len(blocks[0]["content"]) == decks["laplace"].pages[4].text.count("\n") + 1


# ------------------------------------------------------------------------------------------------ quiz
def test_rule_quiz_on_sample_decks(decks):
    for key, deck in decks.items():
        chunks = chunk_pages(deck.pages)
        qb = build_quiz(deck.title, chunks, DECKS[key]["course"])
        assert qb.mode == "rules" and len(qb.questions) >= 12, key
        ids = {c.concept_id for c in qb.concepts}
        assert all(c.startswith(DECKS[key]["course"] + ":") for c in ids)
        skipped = {c.page for c in chunks if not is_quiz_page(c)}
        assert 2 in skipped  # outline
        for q in qb.questions:
            assert q.concept_id in ids and q.page not in skipped
            if q.kind == "mcq":
                assert len(set(q.options)) == 4 and q.options[q.answer_index] == q.answer
            else:
                assert q.answer and not gives_away(q.question, q.answer)


def test_generic_slide_titles_get_the_lecture_topic(decks):
    chunks = chunk_pages(decks["laplace"].pages)
    assert topic_slug(decks["laplace"].title, chunks) == "laplace-transform"
    assert topic_slug(decks["hashing"].title, chunk_pages(decks["hashing"].pages)) == "hashing"
    ids = {c.concept_id for c in build_quiz(decks["laplace"].title, chunks, "signals").concepts}
    assert "signals:laplace-transform-definition" in ids and "signals:laplace-transform-properties" in ids
    assert "signals:definition" not in ids and "signals:region-of-convergence-roc" in ids


def _q(**kw):
    base = dict(page=5, concept_id="c:x", kind="mcq", question="Q?", options=["a", "b", "c", "d"],
                answer_index=1, answer="b", explanation="", lang="en", source="claude")
    return Question(**{**base, **kw})


def test_validator_rejects_broken_questions():
    good = _q()
    bad = [_q(options=["a", "b", "c"]), _q(options=["a", "A", "c", "d"]), _q(answer="z", answer_index=7),
           _q(page=99), _q(concept_id="c:unknown"), _q(kind="short", options=[], answer_index=-1, answer=""),
           _q(kind="short", question="Is the gain −R2/R1 here?", answer="−R2/R1", options=[]),
           _q(question="Q?")]  # duplicate of `good`
    kept, rejected = validate([good, *bad], pages_ok={5}, concepts_ok={"c:x"})
    assert kept == [good] and len(rejected) == len(bad)
    fixed, _ = validate([_q(answer="c", answer_index=0)], {5}, {"c:x"})
    assert fixed[0].answer_index == 2  # the answer text wins over a wrong index


@pytest.mark.parametrize("reference,given,ok", [
    ("−R2 / R1", "-R2/R1", True), ("1/2", "0.5", True), ("Time shift 時間平移", "time shift", True),
    ("Time shift 時間平移", "時間平移", True), ("n / m", "n/m", True), ("1 + R2 / R1", "R2/R1", False),
    ("Rolling hash", "linear probing", False), ("X(s − s0)", "", False),
])
def test_short_answer_rules(reference, given, ok):
    q = _q(kind="short", options=[], answer_index=None, answer=reference)
    assert grade_rules(q, given).correct is ok


def test_gives_away():
    assert gives_away("evaluated at s = ? (s − p_i)", "p_i")
    assert not gives_away("Input resistance R10 = ?", "R1")
    assert gives_away("Is the closed-loop gain −R2 / R1 here?", "-R2/R1")


def test_mcq_grading_by_index_or_text():
    q = _q()
    assert grade(q, choice=1).correct and not grade(q, choice=0).correct
    assert grade(q, answer="B").correct


def test_short_answer_claude_double_checks_only_wrong_answers():
    q = _q(kind="short", options=[], answer_index=None, answer="1 + R2 / R1")
    client = fake_client(parsed=[{"correct": True, "feedback": "Yes, (R1 + R2)/R1 is the same thing."}])
    g = grade(q, answer="(R1 + R2)/R1", client=client)
    assert g.correct and g.graded_by == "claude" and "same" in g.feedback
    assert client.beta.messages.calls[0]["output_config"] == {"effort": "low"}
    right = grade(q, answer="1+R2/R1", client=fake_client())  # the rules already accept it: no API call
    assert right.correct and right.graded_by == "rules"


def test_offline_mode_makes_no_client(monkeypatch):
    from stressbuddies.notes.llm import make_client

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert make_client(LLMConfig(mode="offline")) is None
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-a-real-key")
    assert make_client(LLMConfig(mode="offline")) is None
    assert make_client(LLMConfig(mode="auto")) is not None  # constructing the client makes no request


def test_claude_quiz_uses_enum_concepts_and_drops_invalid(decks):
    deck = decks["opamp"]
    chunks = [c for c in chunk_pages(deck.pages) if c.page in (5, 6)]
    concepts = {"concepts": [{"slug": "Inverting amplifier", "name": "Inverting amplifier", "pages": [5]},
                             {"slug": "non-inverting-amplifier", "name": "Non-inverting amplifier",
                              "pages": [6, 99]}]}
    good = {"page": 5, "concept_id": "electronics:inverting-amplifier", "kind": "mcq",
            "question": "Gain of an inverting amplifier?", "options": ["−R2/R1", "1 + R2/R1", "R1/R2", "1"],
            "answer_index": 0, "answer": "−R2/R1", "explanation": "p. 5"}
    bad = {**good, "page": 6, "concept_id": "electronics:non-inverting-amplifier", "options": ["a", "a", "b", "c"]}
    client = fake_client(parsed=[concepts, {"questions": [good, bad]}])
    qb = build_quiz(deck.title, chunks, "electronics", client=client, cfg=LLMConfig())
    assert qb.mode == "claude" and len(qb.questions) == 1 and qb.rejected[0][0] == "duplicate options"
    assert [c.concept_id for c in qb.concepts] == ["electronics:inverting-amplifier",
                                                   "electronics:non-inverting-amplifier"]
    assert qb.concepts[1].pages == [6]  # page 99 is not in the document
    schema = client.beta.messages.calls[1]["output_format"].model_json_schema()
    enum = schema["$defs"]["QuizQuestion"]["properties"]["concept_id"]["enum"]
    assert enum == ["electronics:inverting-amplifier", "electronics:non-inverting-amplifier"]


def test_claude_quiz_falls_back_to_rules(decks):
    deck = decks["opamp"]

    class Boom(FakeMessages):
        def parse(self, **kw):
            raise LLMUnavailable("could not reach the Claude API")

    client = SimpleNamespace(beta=SimpleNamespace(messages=Boom()))
    qb = build_quiz(deck.title, chunk_pages(deck.pages), "electronics", client=client)
    assert qb.mode == "rules" and qb.questions and "could not reach" in qb.note
    assert Concept("electronics:slew-rate", "Slew rate", [13]) in qb.concepts
