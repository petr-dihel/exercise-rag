import pytest

from o2_rag.errors import user_error_message


class ProviderFailure(Exception):
    def __init__(self, status, code, message):
        super().__init__(message)
        self.status_code = status
        self.body = {"error": {"code": code, "message": message}}


def wrapped(provider):
    error = RuntimeError("Pipeline failed")
    error.__cause__ = provider
    return error


@pytest.mark.parametrize(
    "code,body",
    [
        ("insufficient_quota", "You have no credits remaining."),
        ("credit_balance_exhausted", "Account balance unavailable"),
    ],
)
def test_credit_exhaustion_is_not_reported_as_invalid_key_or_retryable_rate_limit(code, body):
    message = user_error_message(wrapped(ProviderFailure(429, code, body)))
    assert "credits are exhausted" in message and "Retrying" in message
    assert "authentication failed" not in message


def test_temporary_rate_limit_is_distinct_from_billing():
    message = user_error_message(
        wrapped(ProviderFailure(429, "rate_limit_exceeded", "Too many requests"))
    )
    assert "Wait briefly" in message and "Add credits" not in message


def test_authentication_error_does_not_expose_provider_text():
    message = user_error_message(
        wrapped(ProviderFailure(401, "invalid_api_key", "private-key-value"))
    )
    assert "authentication failed" in message
    assert "private-key-value" not in message
