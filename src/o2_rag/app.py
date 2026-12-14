"""Local Gradio interface for inspecting retrieval and asking sourced questions."""

from __future__ import annotations

import gradio as gr

from o2_rag.benchmark_ui import build_benchmark_tab
from o2_rag.chat_display import TextOnlyChatbot
from o2_rag.conversation import history_window
from o2_rag.data import load_snapshot
from o2_rag.errors import user_error_message
from o2_rag.generation import RagService
from o2_rag.guardrails import render_answer
from o2_rag.observability import configure, ui_request_trace
from o2_rag.retrieval import AVAILABLE_VARIANTS, RetrievalLab


def build_app() -> gr.Blocks:
    configure(autolog=True)
    snapshot = load_snapshot()
    lab = RetrievalLab(snapshot)
    service = RagService(snapshot, lab)

    def inspect_query(question: str, variant: str):
        if not question.strip() or len(question) > 2000:
            raise gr.Error("Enter a question of 1–2000 characters.")
        with ui_request_trace(
            "inspect_retrieval", {"question": question, "variant": variant}
        ) as span:
            hits = lab.search(question, variant)[:5]
            span.set_outputs({"candidates": [h.summary() for h in hits]})
        return (
            [
                [i, h.document.meta["name"], h.store_id, round(h.score, 5)]
                for i, h in enumerate(hits, 1)
            ],
            [{**h.summary(), "evidence": h.document.meta["evidence"]} for h in hits],
        )

    def chat(question: str, history: list):
        try:
            with ui_request_trace("chat_request", {"question": question}) as span:
                result = service.answer(question, context=history_window(history, snapshot))
                span.set_outputs(result)
        except Exception as exc:  # noqa: BLE001 - sanitize every failure at the UI boundary
            raise gr.Error(user_error_message(exc)) from None
        return render_answer(result), result

    with gr.Blocks(title="O2 store search", analytics_enabled=False) as app:
        gr.Markdown(
            "# O2 store RAG\nAsk about a store or inspect how the search ranks candidates. "
            f"This demo uses a frozen export from **{snapshot.export_date}**."
        )
        with gr.Tab("Ask about a store"):
            gr.Markdown(
                "Pomohu s adresou, kontakty, otevírací dobou a službami prodejen O2 uvedenými "
                "v exportu. Nemám přístup k zákaznickým účtům a neřeším tarify, fakturaci "
                "ani obecné dotazy.\n\n"
                "Můžete navázat na dřívější dotazy nebo porovnat dvě prodejny. "
                "Historii ukládá tento prohlížeč. S každým dotazem se do OpenAI posílá i historie "
                "tohoto chatu do limitu 8 000 tokenů. Nový chat začíná bez kontextu."
            )
            with gr.Accordion("Answer evidence and trace metadata", open=False):
                details = gr.JSON(label="Result")
            gr.ChatInterface(
                chat,
                chatbot=TextOnlyChatbot(
                    render_markdown=False, sanitize_html=True, allow_tags=False, latex_delimiters=[]
                ),
                additional_outputs=[details],
                save_history=True,
                examples=[
                    "Jaký je telefon na O2 Metropole Zličín?",
                    "Jaké je telefonní číslo O2 Novo Plaza Praha?",
                    "Má O2 Brandýs nad Labem otevřeno 12. 12. 2026?",
                ],
                run_examples_on_click=False,
                cache_examples=False,
                concurrency_limit=1,
                analytics_enabled=False,
            )
        with gr.Tab("Inspect retrieval"):
            gr.Markdown(
                "Search runs locally and makes no OpenAI calls. Scores are comparable only "
                "within the same method; they are not probabilities. First semantic search loads the model."
            )
            gr.Markdown(
                "**Name-focused BM25:** `bm25_name_only` searches the JSON name, which includes "
                "the address and city. `bm25_name_boost` weights that field more heavily and removes "
                "common grammatical words. `bm25_name_boost_fuzzy` also tries one-edit spelling "
                "matches. Expand the retrieved evidence to see query terms, expansions and field scores."
            )
            query = gr.Textbox(label="Question", value="O2 v Bredě v Opavě otevírací doba")
            variant = gr.Dropdown(
                list(AVAILABLE_VARIANTS), value="e5_store", label="Retrieval method"
            )
            run = gr.Button("Compare candidates", variant="primary")
            table = gr.Dataframe(headers=["Rank", "Store", "ID", "Score"], interactive=False)
            evidence = gr.JSON(label="Retrieved evidence")
            run.click(inspect_query, [query, variant], [table, evidence], concurrency_limit=1)
        build_benchmark_tab(snapshot)
    return app
