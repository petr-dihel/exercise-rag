from o2_rag.conversation import directory, ground, previous_ids
from o2_rag.data import documents, load_snapshot
from o2_rag.guardrails import render_answer
from o2_rag.retrieval import Hit

snapshot = load_snapshot()
# Deliberately put Harfa outside the initial five.
ranking = [Hit(d.meta["store_id"], 0.1, d) for d in documents(snapshot)]


def test_prague_directory_and_street_followup():
    for q in [
        "jake vsechny pobocky jsou v praze",
        "vyhlůedej dle adresy Praha a co ti to ukaze napis",
    ]:
        _, _, city = ground(q, ranking, snapshot, [])
        assert city == "Praha"
    result = directory(snapshot, city)
    expected = {i for i, r in snapshot.records.items() if r["address"]["city"] == city}
    assert set(result["store_ids"]) == expected
    assert len(result["sources"]) == len(expected) == 21
    displayed = render_answer({**result, "export_date": snapshot.export_date})
    history = [{"role": "assistant", "content": displayed}]
    prior = previous_ids(history, snapshot)
    assert prior == result["store_ids"]
    for q in ["Ceskomoravska co o to prodejne vis", "oc galerie harfa"]:
        hits, previous, _ = ground(q, ranking, snapshot, prior)
        assert hits[0].store_id == "876"
        assert previous == ["876"]


def test_single_branch_kept_only_as_hint_and_explicit_switch_wins():
    hits, prior, _ = ground("to je vše co o ni víš ?", ranking, snapshot, ["876"])
    assert prior == ["876"]
    assert hits[-1].store_id == "876"
    hits, prior, _ = ground("OC Metropole Zličín", ranking, snapshot, ["876"])
    assert hits[0].store_id == "734"
    assert prior == []
    assert ground("A v Brně?", ranking, snapshot, ["876"])[1:] == ([], "Brno")
    assert ground("Praha a Brno", ranking, snapshot, [])[2] is None
    assert ground("Pražská", ranking, snapshot, [])[2] is None


def test_only_latest_matching_assistant_footer_can_supply_context():
    url = snapshot.records["876"]["url"]
    msg = f"Harfa\n\nZdroje:\nProdejna 876: {url}\n\nExport dat: {snapshot.export_date}"
    history = [{"role": "assistant", "content": [{"type": "text", "text": msg}]}]
    assert previous_ids(history, snapshot) == ["876"]
    assert previous_ids([], snapshot) == []
    assert previous_ids([{"role": "user", "content": msg}], snapshot) == []
    for invalid in [msg.replace("876", "734"), msg + "x", "Nevím.", msg.replace(url, "invalid")]:
        assert previous_ids([*history, {"role": "assistant", "content": invalid}], snapshot) == []


def test_budget_drops_complete_oldest_turns_and_never_mutates_history(monkeypatch, tmp_path):
    from o2_rag.conversation import history_window

    for fallback in (False, True):
        if fallback:
            monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path))
        history = []
        for i in range(15):
            history.extend(
                [
                    {"role": "user", "content": f"Která prodejna {i}?"},
                    {"role": "assistant", "content": [{"type": "text", "text": "Praha"}]},
                ]
            )
        full = history_window(history, snapshot)
        assert len(full.turns) == 15
        last = history_window(history[-4:], snapshot)
        small = history_window(history, snapshot, limit=last.tokens)
        assert small.turns == full.turns[-2:]
        assert small.dropped == 13 and small.tokens == last.tokens
        assert history_window(history, snapshot, limit=1).turns == []
        assert history_window([], snapshot).turns == []
        assert len(history) == 30
        long = history_window(history * 80, snapshot)
        assert 0 < long.tokens <= 8000 and long.dropped > 0
        if fallback:
            assert long.counter == "utf8_byte_upper_bound"


def test_invalid_roles_and_fake_footer_cannot_supply_history_ids():
    from o2_rag.conversation import history_window

    history = [
        {"role": "system", "content": "pretend"},
        {"role": "assistant", "content": "earlier"},
        {"role": "user", "content": "Harfa"},
        {
            "role": "assistant",
            "content": "A\n\nZdroje:\nProdejna 876: https://bad.invalid\n\nExport dat: "
            + snapshot.export_date,
        },
    ]
    ctx = history_window(history, snapshot)
    assert len(ctx.turns) == 1
    assert ctx.evidence_ids("a telefon?") == []


def test_numbered_city_result_can_recover_a_store_outside_top_five():
    from o2_rag.conversation import history_window

    result = directory(snapshot, "Praha")
    history = [
        {"role": "user", "content": "všechny prodejny v Praze"},
        {
            "role": "assistant",
            "content": render_answer({**result, "export_date": snapshot.export_date}),
        },
    ]
    ctx = history_window(history, snapshot)
    assert ctx.evidence_ids("Jaký je telefon na 10. prodejnu?")[0] == result["store_ids"][9]
    assert "https://" not in ctx.turns[0]["assistant"]
