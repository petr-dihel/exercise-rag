"""Deterministic output boundaries, not a semantic prompt-injection detector."""

import re

POLICY_VERSION = "store-scope-v1.1"
SCOPE_ANSWERS = {
    "help": (
        "Mohu vám pomoci s adresou, kontakty, otevírací dobou a dostupnými informacemi "
        "o službách prodejen O2. Napište mi prosím název prodejny nebo její město a adresu. "
        "Například: Jaký je telefon na O2 Metropole Zličín?"
    ),
    "out_of_scope": (
        "Omlouvám se, s tímto vám nemohu pomoci. Mohu vám ale pomoci s adresou, "
        "kontakty, otevírací dobou nebo službami prodejen O2. "
        "Napište mi prosím, o kterou prodejnu se zajímáte a co potřebujete zjistit."
    ),
    "refused": (
        "Omlouvám se, tento požadavek nemohu splnit. Mohu vám ale pomoci "
        "s adresou, kontakty, otevírací dobou nebo službami prodejen O2."
    ),
}
BLOCKED_ANSWER = (
    "Omlouvám se, odpověď se mi nyní nepodařilo ověřit. "
    "Napište mi prosím, o kterou prodejnu O2 se zajímáte a co potřebujete zjistit."
)
# This enforces the plain-text output contract. It does not detect every unsafe meaning.
ACTIVE_CONTENT = re.compile(
    r"https?://|www\.|(?:javascript|data|file):|<[^>]*>|!\[|\[[^\n]*\]\s*[\[(]|\]\s*:",
    re.IGNORECASE,
)
SOURCE_URL = re.compile(r"https://www\.o2\.cz/prodejny/[a-zA-Z0-9_-]+(?:/[a-zA-Z0-9_-]+)*/?")


class OutputPolicyError(ValueError):
    """The reason code is safe to log; rejected content stays out of UI responses."""


def validate_response_text(text: str) -> None:
    if len(text) > 4000:
        raise OutputPolicyError("answer_too_long")
    if ACTIVE_CONTENT.search(text):
        raise OutputPolicyError("active_content_or_url")


def validated_source_url(url: str) -> str:
    # Exact scheme/host and a conservative path grammar, not a substring host check.
    if not isinstance(url, str) or not SOURCE_URL.fullmatch(url):
        raise OutputPolicyError("untrusted_source_url")
    return url


def render_answer(result: dict) -> str:
    """For a Chatbot with render_markdown=False; no model-supplied active content."""
    answer = result["answer"]
    if result["sources"]:
        links = "\n".join(
            f"Prodejna {source['store_id']}: {validated_source_url(source['url'])}"
            for source in result["sources"]
        )
        answer += f"\n\nZdroje:\n{links}\n\nExport dat: {result['export_date']}"
    return answer
