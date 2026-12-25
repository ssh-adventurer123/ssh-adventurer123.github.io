"""Errors that require stopping AI work rather than retrying each item."""


class AIProviderUnavailableError(RuntimeError):
    """The account, permission, configuration, or allowance needs user action."""


def is_daily_quota_error(exc: BaseException) -> bool:
    """True for a per-day request quota (e.g. Groq RPD) rejection.

    Retrying within the same run cannot succeed and only burns time
    (and, on some providers, further counted requests), so callers
    must not retry these. Per-minute limits stay retryable.
    """
    msg = str(exc).lower()
    return "requests per day" in msg or "(rpd)" in msg


def is_retryable_ai_error(exc: BaseException) -> bool:
    """Tenacity predicate: retry anything except unavailable/daily-quota."""
    return not isinstance(exc, AIProviderUnavailableError) and not is_daily_quota_error(exc)
