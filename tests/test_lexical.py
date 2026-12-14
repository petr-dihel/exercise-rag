from o2_rag.data import load_snapshot
from o2_rag.lexical import NameBM25, expand_terms, tokens


def test_expansion_preserves_numbers_and_known_identity_terms():
    expansion = expand_terms(
        ["brede", "opave", "breda", "12345"], {"breda", "opava", "brada", "12346"}
    )
    assert expansion == {"brede": ["breda"], "opave": ["opava"]}
    assert tokens("v Opavě na U Fortny 49/10", True) == ["opave", "fortny", "49", "10"]


def test_name_search_returns_full_unchanged_evidence():
    result = NameBM25(load_snapshot(), "bm25_name_only").search("Breda Opava")
    assert result[0].store_id == "850"
    assert "Phone:" in result[0].document.content
    assert result[0].document.meta["source_url"]


def test_zero_overlap_does_not_produce_an_arbitrary_store():
    assert NameBM25(load_snapshot(), "bm25_name_only").search("zzzxxyyqq") == []
