import asyncio
import math
import os
import time
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import httpx
from openai import AsyncOpenAI

from .background import BoundedExecutor
from .config import get_settings
from .memory import available_memory_bytes
from .performance import PerformanceRecorder


@dataclass(frozen=True)
class ProviderResult:
    text: str
    input_tokens: int
    output_tokens: int
    source: str
    # Seconds; SDK request wall time includes any SDK-internal retries.
    request_seconds: float | None = None
    limiter_wait_seconds: float | None = None
    attempts: int | None = None
    retry_seconds: float | None = None
    fallback_seconds: float | None = None
    load_seconds: float | None = None
    prompt_eval_seconds: float | None = None
    generation_seconds: float | None = None


@dataclass(frozen=True)
class AvailableModelRecord:
    id: str
    provider: str
    location: Literal["local", "remote"]
    availability: Literal["available", "configured", "not_installed"]
    profiles: list[Literal["fast", "strong", "fallback"]]


class ModelProvider:
    async def generate(self, prompt: str, model: str) -> ProviderResult:
        raise NotImplementedError

    async def aclose(self) -> None:
        """Release owned resources after callers have cancelled/drained requests."""


class _ManagedProvider(ModelProvider):
    def _init_lifecycle(self, recorder: PerformanceRecorder | None = None) -> None:
        self.recorder = recorder or PerformanceRecorder()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._closed = False
        self._close_task: asyncio.Task | None = None
        self._owned_clients: list[Any] = []
        self._memory_executor: BoundedExecutor | None = None

    def _check_loop(self) -> None:
        loop = asyncio.get_running_loop()
        if self._loop is not None and self._loop is not loop:
            raise RuntimeError("Provider belongs to another event loop; create a new provider.")
        self._loop = loop
        if self._closed:
            raise RuntimeError("Provider is closed; create a new provider.")

    async def _request(self, call):
        self._check_loop()
        start = time.perf_counter()
        try:
            response = await call()
            return response, time.perf_counter() - start
        finally:
            self.recorder.record("request", time.perf_counter() - start)

    async def aclose(self) -> None:
        loop = asyncio.get_running_loop()
        if self._loop is not None and loop is not self._loop:
            raise RuntimeError("Provider must be closed on its owning event loop.")
        self._loop = loop
        if self._close_task is None:
            self._closed = True
            self._close_task = loop.create_task(self._close_owned())
        await asyncio.shield(self._close_task)

    async def _close_owned(self) -> None:
        try:
            if self._memory_executor is not None:
                await self._memory_executor.aclose()
        finally:
            # Attempt every close even if one resource fails.
            results = await asyncio.gather(
                *(self._close_client(client) for client in self._owned_clients),
                return_exceptions=True,
            )
            for result in results:
                if isinstance(result, BaseException):
                    raise result

    @staticmethod
    async def _close_client(client) -> None:
        close = getattr(client, "aclose", None) or getattr(client, "close", None)
        if close is not None:
            await close()


class _BorrowedTransport(httpx.AsyncBaseTransport):
    """HTTPX may close its client without taking ownership of an injected transport."""

    def __init__(self, transport: httpx.AsyncBaseTransport) -> None:
        self.transport = transport

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        return await self.transport.handle_async_request(request)


class MockProvider(ModelProvider):
    async def generate(self, prompt: str, model: str) -> ProviderResult:
        objective = prompt.split("Objective:", maxsplit=1)[-1].strip().splitlines()[0]
        text = f"[{model} mock result] Completed: {objective}"
        return ProviderResult(
            text, max(1, len(prompt) // 4), max(1, len(text) // 4), "internally_metered"
        )


class OpenAIProvider(_ManagedProvider):
    def __init__(
        self,
        client: Any | None = None,
        *,
        own_client: bool = False,
        recorder: PerformanceRecorder | None = None,
    ) -> None:
        self._init_lifecycle(recorder)
        api_key = os.getenv("OPENAI_API_KEY")
        if client is None and not api_key:
            raise RuntimeError("OPENAI_API_KEY is required when TEAMSWARM_PROVIDER_MODE=openai.")
        self.client = client if client is not None else AsyncOpenAI(api_key=api_key)
        if client is None or own_client:
            self._owned_clients.append(self.client)

    async def generate(self, prompt: str, model: str) -> ProviderResult:
        response, duration = await self._request(
            lambda: self.client.responses.create(model=model, input=prompt)
        )
        usage = response.usage
        return ProviderResult(
            text=response.output_text,
            input_tokens=getattr(usage, "input_tokens", 0) or 0,
            output_tokens=getattr(usage, "output_tokens", 0) or 0,
            source="provider_reported",
            request_seconds=duration,
            attempts=1,
        )


_bytez_limiters: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop, dict[int, asyncio.Semaphore]
] = weakref.WeakKeyDictionary()


def _bytez_limiter(max_concurrency: int) -> asyncio.Semaphore:
    """Share the Bytez account limit across providers on the current event loop."""
    loop = asyncio.get_running_loop()
    by_limit = _bytez_limiters.setdefault(loop, {})
    return by_limit.setdefault(max_concurrency, asyncio.Semaphore(max_concurrency))


class BytezProvider(_ManagedProvider):
    """Adapter for Bytez's OpenAI-compatible hosted model API."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        client: Any | None = None,
        max_completion_tokens: int | None = None,
        max_concurrency: int | None = None,
        *,
        own_client: bool = False,
        recorder: PerformanceRecorder | None = None,
    ) -> None:
        self._init_lifecycle(recorder)
        settings = get_settings()
        configured_api_key = (
            settings.bytez_api_key.get_secret_value() if settings.bytez_api_key else None
        )
        resolved_api_key = api_key or configured_api_key
        if client is None and not resolved_api_key:
            raise RuntimeError(
                "TEAMSWARM_BYTEZ_API_KEY is required when TEAMSWARM_PROVIDER_MODE=bytez."
            )
        self.base_url = (base_url or settings.bytez_base_url).rstrip("/")
        self.client = (
            client
            if client is not None
            else AsyncOpenAI(
                base_url=self.base_url,
                api_key=resolved_api_key,
            )
        )
        if client is None or own_client:
            self._owned_clients.append(self.client)
        self.max_completion_tokens = max(
            1,
            max_completion_tokens or settings.bytez_max_completion_tokens,
        )
        self.max_concurrency = max(1, max_concurrency or settings.bytez_max_concurrency)

    async def generate(self, prompt: str, model: str) -> ProviderResult:
        self._check_loop()
        started = time.perf_counter()
        limiter = _bytez_limiter(self.max_concurrency)
        try:
            await limiter.acquire()
        finally:
            wait = time.perf_counter() - started
            self.recorder.record("limiter_wait", wait)
        try:
            response, duration = await self._request(
                lambda: self.client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=self.max_completion_tokens,
                )
            )
        finally:
            limiter.release()
        text = response.choices[0].message.content
        if not isinstance(text, str):
            raise RuntimeError("Bytez returned a response without text content.")
        usage = getattr(response, "usage", None)
        if usage is None:
            return ProviderResult(
                text=text,
                input_tokens=_estimate_tokens(prompt),
                output_tokens=_estimate_tokens(text),
                source="estimated",
                request_seconds=duration,
                attempts=1,
                limiter_wait_seconds=wait,
            )
        return ProviderResult(
            text=text,
            input_tokens=_as_nonnegative_int(getattr(usage, "prompt_tokens", 0)),
            output_tokens=_as_nonnegative_int(getattr(usage, "completion_tokens", 0)),
            source="provider_reported",
            request_seconds=duration,
            attempts=1,
            limiter_wait_seconds=wait,
        )


class OpenRouterProvider(_ManagedProvider):
    """Adapter for OpenRouter's OpenAI-compatible chat API."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        client: Any | None = None,
        max_completion_tokens: int | None = None,
        *,
        own_client: bool = False,
        recorder: PerformanceRecorder | None = None,
    ) -> None:
        self._init_lifecycle(recorder)
        settings = get_settings()
        configured_api_key = (
            settings.openrouter_api_key.get_secret_value() if settings.openrouter_api_key else None
        )
        resolved_api_key = api_key or configured_api_key
        if client is None and not resolved_api_key:
            raise RuntimeError(
                "TEAMSWARM_OPENROUTER_API_KEY or OPENROUTER_API_KEY is required "
                "when TEAMSWARM_PROVIDER_MODE=openrouter."
            )
        self.base_url = (base_url or settings.openrouter_base_url).rstrip("/")
        default_headers = {"X-OpenRouter-Title": settings.openrouter_app_name}
        if settings.openrouter_site_url:
            default_headers["HTTP-Referer"] = settings.openrouter_site_url
        self.client = (
            client
            if client is not None
            else AsyncOpenAI(
                base_url=self.base_url,
                api_key=resolved_api_key,
                default_headers=default_headers,
            )
        )
        if client is None or own_client:
            self._owned_clients.append(self.client)
        self.max_completion_tokens = max(
            1,
            max_completion_tokens or settings.openrouter_max_completion_tokens,
        )

    async def generate(self, prompt: str, model: str) -> ProviderResult:
        response, duration = await self._request(
            lambda: self.client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=self.max_completion_tokens,
            )
        )
        text = response.choices[0].message.content
        if not isinstance(text, str):
            raise RuntimeError("OpenRouter returned a response without text content.")
        usage = getattr(response, "usage", None)
        if usage is None:
            return ProviderResult(
                text=text,
                input_tokens=_estimate_tokens(prompt),
                output_tokens=_estimate_tokens(text),
                source="estimated",
                request_seconds=duration,
                attempts=1,
            )
        return ProviderResult(
            text=text,
            input_tokens=_as_nonnegative_int(getattr(usage, "prompt_tokens", 0)),
            output_tokens=_as_nonnegative_int(getattr(usage, "completion_tokens", 0)),
            source="provider_reported",
            request_seconds=duration,
            attempts=1,
        )


class OllamaProvider(_ManagedProvider):
    """Adapter for a locally running Ollama server and any pulled model."""

    def __init__(
        self,
        base_url: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        available_memory: Callable[[], int | None] = available_memory_bytes,
        *,
        client: httpx.AsyncClient | None = None,
        own_client: bool = False,
        own_transport: bool = False,
        recorder: PerformanceRecorder | None = None,
        memory_executor: BoundedExecutor | None = None,
    ) -> None:
        self._init_lifecycle(recorder)
        self.base_url = (base_url or get_settings().ollama_base_url).rstrip("/")
        self.transport = transport
        self.available_memory = available_memory
        self.client = client
        self._own_transport = own_transport
        self._borrowed_memory_executor = memory_executor
        if client is not None and own_client:
            self._owned_clients.append(client)

    def _http_client(self) -> httpx.AsyncClient:
        self._check_loop()
        if self.client is None:
            transport = self.transport
            if transport is not None and not self._own_transport:
                transport = _BorrowedTransport(transport)
            self.client = httpx.AsyncClient(
                base_url=self.base_url,
                transport=transport,
                timeout=None,
            )
            self._owned_clients.append(self.client)
        return self.client

    async def generate(self, prompt: str, model: str) -> ProviderResult:
        self._check_loop()
        if get_settings().ollama_required_free_memory_bytes(model):
            executor = self._borrowed_memory_executor
            if executor is None:
                if self._memory_executor is None:
                    self._memory_executor = BoundedExecutor(max_workers=2, max_pending=16)
                executor = self._memory_executor
            await executor.run(self._ensure_memory_available, model)
        # The orchestrator owns generation timeouts; catalog probes keep 2 seconds.
        response, duration = await self._request(
            lambda: self._http_client().post(
                "/api/generate",
                json={
                    "model": model,
                    "prompt": prompt,
                    "stream": False,
                    # Qwen 3 models otherwise expose a lengthy reasoning trace
                    # as response text, consuming the run's bounded output budget.
                    "think": get_settings().ollama_think,
                },
                timeout=None,
            )
        )
        response.raise_for_status()
        payload = response.json()
        text = payload.get("response")
        if not isinstance(text, str):
            raise RuntimeError("Ollama returned a response without text content.")
        return ProviderResult(
            text=text,
            input_tokens=_as_nonnegative_int(payload.get("prompt_eval_count")),
            output_tokens=_as_nonnegative_int(payload.get("eval_count")),
            source="provider_reported",
            request_seconds=duration,
            attempts=1,
            load_seconds=_nanoseconds(payload.get("load_duration")),
            prompt_eval_seconds=_nanoseconds(payload.get("prompt_eval_duration")),
            generation_seconds=_nanoseconds(payload.get("eval_duration")),
        )

    def _ensure_memory_available(self, model: str) -> None:
        required = get_settings().ollama_required_free_memory_bytes(model)
        if not required:
            return
        available = self.available_memory()
        if available is None:
            raise RuntimeError(
                "Unable to determine available host memory; refusing the configured local model."
            )
        if available < required:
            gib = 1024**3
            raise RuntimeError(
                f"Insufficient host memory for {model}: {available / gib:.1f} GiB available, "
                f"but the configured safety floor is {required / gib:.1f} GiB."
            )

    async def list_models(self) -> list[str]:
        """Return locally pulled models, or an empty list when Ollama is unavailable."""
        try:
            response = await self._http_client().get("/api/tags", timeout=2.0)
            response.raise_for_status()
        except httpx.HTTPError:
            return []
        models = response.json().get("models", [])
        return sorted(
            item["name"]
            for item in models
            if isinstance(item, dict) and isinstance(item.get("name"), str)
        )


class SGLangProvider(_ManagedProvider):
    """Adapter for an SGLang server's OpenAI-compatible chat API."""

    def __init__(
        self,
        base_url: str | None = None,
        client: Any | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        *,
        own_client: bool = False,
        own_transport: bool = False,
        recorder: PerformanceRecorder | None = None,
    ) -> None:
        self._init_lifecycle(recorder)
        server_url = (base_url or get_settings().sglang_base_url).rstrip("/")
        self.base_url = server_url
        self.client = (
            client
            if client is not None
            else AsyncOpenAI(base_url=f"{server_url}/v1", api_key="EMPTY")
        )
        if client is None or own_client:
            self._owned_clients.append(self.client)
        self.transport = transport
        self._own_transport = own_transport
        self._catalog_client: httpx.AsyncClient | None = None

    async def generate(self, prompt: str, model: str) -> ProviderResult:
        response, duration = await self._request(
            lambda: self.client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
            )
        )
        text = response.choices[0].message.content
        if not isinstance(text, str):
            raise RuntimeError("SGLang returned a response without text content.")
        usage = response.usage
        return ProviderResult(
            text=text,
            input_tokens=_as_nonnegative_int(getattr(usage, "prompt_tokens", 0)),
            output_tokens=_as_nonnegative_int(getattr(usage, "completion_tokens", 0)),
            source="provider_reported",
            request_seconds=duration,
            attempts=1,
        )

    async def list_models(self) -> list[str]:
        """Return models reported by SGLang, or an empty list when it is unavailable."""
        self._check_loop()
        if self._catalog_client is None:
            transport = self.transport
            if transport is not None and not self._own_transport:
                transport = _BorrowedTransport(transport)
            self._catalog_client = httpx.AsyncClient(
                base_url=self.base_url,
                transport=transport,
                timeout=2.0,
            )
            self._owned_clients.append(self._catalog_client)
        try:
            response = await self._catalog_client.get("/v1/models")
            response.raise_for_status()
        except httpx.HTTPError:
            return []
        models = response.json().get("data", [])
        return sorted(
            item["id"]
            for item in models
            if isinstance(item, dict) and isinstance(item.get("id"), str)
        )


def _nanoseconds(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if value < 0 or not math.isfinite(value):
        return None
    return value / 1_000_000_000


def _as_nonnegative_int(value: object) -> int:
    return value if isinstance(value, int) and value >= 0 else 0


def _estimate_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


async def get_model_catalog() -> list[AvailableModelRecord]:
    """Return configured remote models and models reported by local servers."""
    settings = get_settings()
    remote_profiles: dict[str, list[Literal["fast", "strong", "fallback"]]] = {}
    for profile, model in (
        ("fast", settings.fast_model),
        ("strong", settings.strong_model),
        ("fallback", settings.fallback_model),
    ):
        remote_profiles.setdefault(model, []).append(profile)  # type: ignore[arg-type]

    local_profiles: dict[str, list[Literal["fast", "strong", "fallback"]]] = {}
    for profile, model in (
        ("fast", settings.ollama_fast_model),
        ("strong", settings.ollama_strong_model),
        ("fallback", settings.ollama_fallback_model),
    ):
        local_profiles.setdefault(model, []).append(profile)  # type: ignore[arg-type]
    sglang_profiles: dict[str, list[Literal["fast", "strong", "fallback"]]] = {}
    for profile, model in (
        ("fast", settings.sglang_fast_model),
        ("strong", settings.sglang_strong_model),
        ("fallback", settings.sglang_fallback_model),
    ):
        sglang_profiles.setdefault(model, []).append(profile)  # type: ignore[arg-type]

    async def probe(provider_type, base_url):
        provider = provider_type(base_url)
        try:
            return await provider.list_models()
        finally:
            # Existing lightweight fake catalog providers need not implement close.
            close = getattr(provider, "aclose", None)
            if close is not None:
                await close()

    probes = [
        asyncio.create_task(probe(OllamaProvider, settings.ollama_base_url)),
        asyncio.create_task(probe(SGLangProvider, settings.sglang_base_url)),
    ]
    try:
        installed_local_models, installed_sglang_models = await asyncio.gather(*probes)
    finally:
        for task in probes:
            if not task.done():
                task.cancel()
        await asyncio.gather(*probes, return_exceptions=True)
    bytez_profiles: dict[str, list[Literal["fast", "strong", "fallback"]]] = {}
    for profile, model in (
        ("fast", settings.bytez_fast_model),
        ("strong", settings.bytez_strong_model),
        ("fallback", settings.bytez_fallback_model),
    ):
        bytez_profiles.setdefault(model, []).append(profile)  # type: ignore[arg-type]
    openrouter_profiles: dict[str, list[Literal["fast", "strong", "fallback"]]] = {}
    for profile, model in (
        ("fast", settings.openrouter_fast_model),
        ("strong", settings.openrouter_strong_model),
        ("fallback", settings.openrouter_fallback_model),
    ):
        openrouter_profiles.setdefault(model, []).append(profile)  # type: ignore[arg-type]

    catalog = [
        AvailableModelRecord(
            id=model,
            provider="openai",
            location="remote",
            availability="configured",
            profiles=profiles,
        )
        for model, profiles in remote_profiles.items()
    ]
    catalog.extend(
        AvailableModelRecord(
            id=model,
            provider="bytez",
            location="remote",
            availability="configured",
            profiles=profiles,
        )
        for model, profiles in bytez_profiles.items()
    )
    catalog.extend(
        AvailableModelRecord(
            id=model,
            provider="openrouter",
            location="remote",
            availability="configured",
            profiles=profiles,
        )
        for model, profiles in openrouter_profiles.items()
    )
    for model in sorted(set(installed_local_models) | set(local_profiles)):
        catalog.append(
            AvailableModelRecord(
                id=model,
                provider="ollama",
                location="local",
                availability="available" if model in installed_local_models else "not_installed",
                profiles=local_profiles.get(model, []),
            )
        )
    for model in sorted(set(installed_sglang_models) | set(sglang_profiles)):
        catalog.append(
            AvailableModelRecord(
                id=model,
                provider="sglang",
                location="local",
                availability="available" if model in installed_sglang_models else "not_installed",
                profiles=sglang_profiles.get(model, []),
            )
        )
    return catalog


def get_provider() -> ModelProvider:
    provider_mode = get_settings().provider_mode.lower()
    if provider_mode == "openai":
        return OpenAIProvider()
    if provider_mode == "ollama":
        return OllamaProvider()
    if provider_mode == "sglang":
        return SGLangProvider()
    if provider_mode == "bytez":
        return BytezProvider()
    if provider_mode == "openrouter":
        return OpenRouterProvider()
    if provider_mode == "mock":
        return MockProvider()
    raise ValueError(f"Unsupported TEAMSWARM_PROVIDER_MODE: {provider_mode}")
