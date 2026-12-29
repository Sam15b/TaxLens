"""The one place that builds chat models: Gemini (primary), Groq (fallback), Ollama (local).

The rest of the code never imports a provider SDK. Provider SDKs are imported lazily, and API
keys are passed explicitly from Settings (values in .env are not exported to the environment).
A provider whose key is missing is skipped, so with only a Groq key the fallback serves alone.
See docs/01-architecture.md § 1.3 A.
"""

import logging
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_core.runnables import Runnable, RunnableConfig
from pydantic import SecretStr

from taxlens.config import Provider, settings

log = logging.getLogger(__name__)

CALL_FAILED = "The language model is unavailable right now; try again in a moment"


class ProviderUnavailableError(RuntimeError):
    """No configured LLM provider can be built (missing keys or packages)."""


class ProviderCallError(ProviderUnavailableError):
    """Every configured provider failed this call (429, 5xx, timeout, unusable output). The message
    is safe to show: the provider's own, which names the project and organisation, goes to the log
    and stays on ``__cause__``."""


class _Translated(Runnable[Any, Any]):
    """The model chain, with whatever it raises once the last provider has failed turned into a
    ``ProviderCallError``. Each SDK has its own exception types; callers need to know just one."""

    def __init__(self, inner: Runnable[Any, Any]) -> None:
        self.inner = inner

    def invoke(self, input: Any, config: RunnableConfig | None = None, **kwargs: Any) -> Any:
        try:
            return self.inner.invoke(input, config, **kwargs)
        except Exception as exc:
            # An unusable reply (pydantic and LangChain parser errors are ValueErrors) quotes the
            # model's output, which may repeat the user's text: log its type only.
            detail = "unusable output" if isinstance(exc, ValueError) else str(exc)[:300]
            log.warning("every LLM provider failed: %s: %s", type(exc).__name__, detail)
            raise ProviderCallError(CALL_FAILED) from exc


_limiters: dict[Provider, InMemoryRateLimiter] = {}


def limit_rate(per_minute: dict[Provider, int]) -> None:
    """Space out this process's calls to each provider (0 = unlimited). For batch jobs such as the
    eval: a call waits for its turn instead of failing with a 429. The API doesn't use it, since a
    user is better served by the fallback than by a queue."""
    _limiters.clear()
    for provider, rpm in per_minute.items():
        if rpm > 0:
            _limiters[provider] = InMemoryRateLimiter(
                requests_per_second=rpm / 60, max_bucket_size=1
            )


def _key(provider: Provider) -> str | None:
    secret = {"gemini": settings.google_api_key, "groq": settings.groq_api_key}.get(provider)
    return secret.get_secret_value() if secret is not None else None


def _build(provider: Provider, model: str) -> BaseChatModel:
    common: dict[str, Any] = {"temperature": 0, "max_retries": settings.llm_max_retries}
    if provider in _limiters:
        common["rate_limiter"] = _limiters[provider]
    if provider == "gemini":
        if not (key := _key("gemini")):
            raise ProviderUnavailableError("GOOGLE_API_KEY is not set")
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model, google_api_key=key, timeout=settings.llm_timeout_seconds, **common
        )
    if provider == "groq":
        if not (key := _key("groq")):
            raise ProviderUnavailableError("GROQ_API_KEY is not set")
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=model, api_key=SecretStr(key), timeout=settings.llm_timeout_seconds, **common
        )
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(model=model, base_url=settings.ollama_base_url, temperature=0)
    raise ValueError(f"Unknown LLM provider: {provider}")


def _candidates(
    primary: tuple[Provider, str], fallback: tuple[Provider, str] | None
) -> list[BaseChatModel]:
    built, problems = [], []
    for provider, model in [primary, *([fallback] if fallback else [])]:
        try:
            built.append(_build(provider, model))
        except ProviderUnavailableError as exc:
            problems.append(f"{provider}: {exc}")
    if not built:
        raise ProviderUnavailableError("no LLM provider available (" + "; ".join(problems) + ")")
    return built


def _configured() -> tuple[tuple[Provider, str], tuple[Provider, str] | None]:
    fallback = settings.llm_fallback_provider
    return (
        (settings.llm_provider, settings.llm_model),
        (fallback, settings.llm_fallback_model) if fallback else None,
    )


def get_chat_model() -> Runnable[Any, Any]:
    """The answer model, with the fallback tried when the primary raises (429, timeout, ...).
    ``invoke`` raises ``ProviderCallError`` when that fails too."""
    first, *rest = _candidates(*_configured())
    return _Translated(first.with_fallbacks(rest) if rest else first)


def get_structured_model(schema: type) -> Runnable[Any, Any]:
    """Like ``get_chat_model`` but returning ``schema`` instances. Structured output is applied to
    each provider before the fallback is chained (a fallback wrapper can't do it afterwards)."""
    # Keep the default (tool calling). With gpt-oss, method="json_schema" sometimes returned an
    # empty ReviewDraft, and strict=True dropped CalcExtraction.deductions, both without an error.
    first, *rest = (m.with_structured_output(schema) for m in _candidates(*_configured()))
    return _Translated(first.with_fallbacks(rest) if rest else first)


def get_judge_model() -> BaseChatModel:
    """The eval judge: a different provider/model from the answer model, no fallback."""
    return _candidates((settings.judge_provider, settings.judge_model), None)[0]


def model_name() -> str:
    """The primary model's name, reported with answers."""
    return settings.llm_model
