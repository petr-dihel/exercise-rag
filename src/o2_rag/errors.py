"""Safe, actionable provider failures without exposing raw exceptions or keys."""


def user_error_message(error: Exception) -> str:
    seen = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        status = getattr(current, "status_code", None)
        body = getattr(current, "body", {})
        body = body if isinstance(body, dict) else {}
        details = body.get("error", body)
        details = details if isinstance(details, dict) else {}
        code = str(details.get("code") or getattr(current, "code", "") or "")
        # Inspect text for provider variants, but never display the raw exception/body.
        message = str(details.get("message", "")) + " " + str(current)
        if status == 401:
            return (
                "OpenAI authentication failed (401). Check the API key in .env and restart the app."
            )
        if status == 429:
            if code == "credit_balance_exhausted" or "no credits" in message.lower():
                return (
                    "OpenAI API credits are exhausted (429). Add credits to the account/project "
                    "associated with this key at platform.openai.com/settings/organization/billing/. "
                    "Retrying without resolving billing will not help. Local retrieval still works."
                )
            if code in {
                "insufficient_quota",
                "project_spend_limit_exceeded",
                "api_key_spend_limit_exceeded",
                "organization_usage_limit_exceeded",
                "organization_spend_limit_exceeded",
            }:
                return (
                    "OpenAI API quota or spending limit reached (429). Check billing and the "
                    "project/key limits for this API key. Local retrieval still works."
                )
            return (
                "OpenAI rate limit reached (429). Wait briefly before retrying; if it persists, "
                "check your API account limits. Local retrieval still works."
            )
        if status == 403:
            return "OpenAI denied access (403). Check project permissions and account restrictions."
        if status == 404:
            return "OpenAI rejected access to the configured model. Check OPENAI_MODEL and project permissions."
        current = current.__cause__ or current.__context__
    return (
        f"Answer failed ({type(error).__name__}). Check local configuration and the MLflow trace."
    )
