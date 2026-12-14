import pytest
from haystack import component
from haystack.dataclasses import ChatMessage

from o2_rag import generation
from o2_rag.data import load_snapshot
from o2_rag.generation import validate_answer
from o2_rag.retrieval import BM25


def test_generated_citation_cannot_reference_an_unretrieved_branch():
    with pytest.raises(ValueError, match="source references"):
        validate_answer({"status": "answered", "answer": "Phone", "store_ids": ["999"]}, {"734"})


def test_not_found_cannot_silently_substitute_a_candidate():
    with pytest.raises(ValueError, match="substituted"):
        validate_answer({"status": "not_found", "answer": "Unknown", "store_ids": ["734"]}, {"734"})


def test_ambiguous_answer_can_offer_multiple_real_candidates():
    data = {"status": "ambiguous", "answer": "Which city?", "store_ids": ["1", "2"]}
    assert validate_answer(data, {"1", "2"}) == data


def test_pipeline_preserves_conflicting_evidence_and_attaches_only_source_urls(monkeypatch):
    import json
    from contextlib import contextmanager

    received = []

    @component
    class FakeGenerator:
        def __init__(self, **kwargs):
            pass

        @component.output_types(replies=list[ChatMessage])
        def run(self, messages: list[ChatMessage]):
            received.extend(messages)
            return {
                "replies": [
                    ChatMessage.from_assistant(
                        json.dumps(
                            {
                                "status": "conflict",
                                "answer": "Conflicting hours",
                                "store_ids": ["800"],
                            }
                        ),
                        meta={"usage": {"total_tokens": 1}, "model": "offline-test"},
                    )
                ]
            }

    class QuietSpan:
        def set_outputs(self, output):
            pass

    @contextmanager
    def quiet_span(*args, **kwargs):
        yield QuietSpan()

    class LexicalLab:
        def search(self, question, variant):
            return BM25(load_snapshot()).search(question)

    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-not-a-secret")
    monkeypatch.setattr(generation, "OpenAIChatGenerator", FakeGenerator)
    monkeypatch.setattr(generation.mlflow, "start_span", quiet_span)
    service = generation.RagService(lab=LexicalLab())
    result = generation.RagService.answer.__wrapped__(service, "O2 Brandýs nad Labem 12. 12. 2026")
    assert "SOURCE CONFLICT on 2026-12-12" in received[1].text
    assert "Precedence has not been verified" in received[1].text
    assert result["sources"] == [{"store_id": "800", "url": service.snapshot.records["800"]["url"]}]
    assert result["provider_model"] == "offline-test"
