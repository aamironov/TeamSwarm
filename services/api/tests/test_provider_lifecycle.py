"""Provider ownership and timing checks use only synthetic SDKs and HTTP transports."""

import asyncio
import threading
from types import SimpleNamespace

import httpx
import pytest

from services.api.app import providers
from services.api.app.config import Settings
from services.api.app.performance import PerformanceRecorder
from services.api.app.providers import (
    BytezProvider,
    MockProvider,
    OllamaProvider,
    OpenAIProvider,
    OpenRouterProvider,
    ProviderResult,
    SGLangProvider,
)


class TrackingTransport(httpx.AsyncBaseTransport):
    def __init__(self, handler=None):
        self.requests = []
        self.closes = 0
        self.handler = handler

    async def handle_async_request(self, request):
        self.requests.append(request)
        if self.handler:
            return await self.handler(request)
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "model"}]})
        return httpx.Response(
            200,
            json={
                "response": "answer",
                "prompt_eval_count": 11,
                "eval_count": 7,
                "load_duration": 100_000_000,
                "prompt_eval_duration": 200_000_000,
                "eval_duration": 300_000_000,
            },
        )

    async def aclose(self):
        self.closes += 1


class FakeSDK:
    def __init__(self):
        self.closes = 0
        self.calls = 0
        self.error = None
        self.responses = SimpleNamespace(create=self.create)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    async def create(self, **kwargs):
        self.calls += 1
        if self.error:
            raise self.error
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="answer"))],
            output_text="answer",
            usage=SimpleNamespace(
                prompt_tokens=11, completion_tokens=7, input_tokens=11, output_tokens=7
            ),
        )

    async def close(self):
        self.closes += 1


@pytest.fixture(autouse=True)
def synthetic_settings(monkeypatch):
    monkeypatch.setattr(
        providers,
        "get_settings",
        lambda: Settings(
            _env_file=None,
            ollama_model_memory_reserves_gb="",
        ),
    )


def test_result_constructor_compatibility():
    result = ProviderResult("answer", 1, 2, "estimated")
    assert result.request_seconds is None
    assert result.load_seconds is None


@pytest.mark.asyncio
async def test_ollama_lazy_reuse_timeouts_timings_and_owned_close():
    transport = TrackingTransport()
    recorder = PerformanceRecorder(enabled=True)
    provider = OllamaProvider("http://fake.test", transport, own_transport=True, recorder=recorder)
    assert provider.client is None
    first = await provider.generate("synthetic", "model")
    client = provider.client
    assert await provider.list_models() == ["model"]
    second = await provider.generate("synthetic", "model")
    assert provider.client is client
    assert first.text == second.text == "answer"
    assert (first.input_tokens, first.output_tokens, first.source) == (11, 7, "provider_reported")
    assert (first.load_seconds, first.prompt_eval_seconds, first.generation_seconds) == (
        0.1,
        0.2,
        0.3,
    )
    assert first.request_seconds >= 0
    assert first.attempts == 1
    assert recorder.snapshot()["request"]["count"] == 2
    assert transport.requests[0].extensions["timeout"] == dict.fromkeys(
        ["connect", "read", "write", "pool"]
    )
    assert set(transport.requests[1].extensions["timeout"].values()) == {2.0}
    await asyncio.gather(provider.aclose(), provider.aclose())
    await provider.aclose()
    assert transport.closes == 1
    assert client.is_closed
    with pytest.raises(RuntimeError, match="closed"):
        await provider.generate("synthetic", "model")


@pytest.mark.asyncio
async def test_injected_ollama_client_and_transport_are_borrowed_by_default():
    transport = TrackingTransport()
    provider = OllamaProvider("http://fake.test", transport)
    await provider.generate("synthetic", "model")
    await provider.aclose()
    assert transport.closes == 0
    async with httpx.AsyncClient(base_url="http://fake.test", transport=transport) as client:
        provider = OllamaProvider(client=client)
        await provider.generate("synthetic", "model")
        await provider.aclose()
        assert not client.is_closed
    assert transport.closes == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["timeout", "http", "cancel"])
async def test_error_and_cancellation_keep_client_reusable_until_explicit_close(failure):
    entered = asyncio.Event()
    release = asyncio.Event()
    fail = True

    async def handle(request):
        if fail:
            entered.set()
            if failure == "cancel":
                await release.wait()
            if failure == "timeout":
                raise httpx.ReadTimeout("synthetic timeout", request=request)
            return httpx.Response(503)
        return httpx.Response(200, json={"response": "recovered"})

    transport = TrackingTransport(handle)
    recorder = PerformanceRecorder(enabled=True)
    provider = OllamaProvider("http://fake.test", transport, own_transport=True, recorder=recorder)
    task = asyncio.create_task(provider.generate("synthetic", "model"))
    await entered.wait()
    if failure == "cancel":
        task.cancel()
        expected = asyncio.CancelledError
    else:
        expected = httpx.HTTPError
    with pytest.raises(expected):
        await task
    client = provider.client
    assert not client.is_closed
    fail = False
    assert (await provider.generate("synthetic", "model")).text == "recovered"
    assert provider.client is client
    assert recorder.snapshot()["request"]["count"] == 2
    await provider.aclose()
    assert transport.closes == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider_type", [OpenAIProvider, BytezProvider, OpenRouterProvider, SGLangProvider]
)
@pytest.mark.parametrize("owned", [False, True])
async def test_sdk_injection_ownership_reuse_and_error(provider_type, owned):
    sdk = FakeSDK()
    provider = provider_type(client=sdk, own_client=owned)
    assert (await provider.generate("synthetic", "model")).request_seconds >= 0
    sdk.error = httpx.ReadTimeout("synthetic")
    with pytest.raises(httpx.ReadTimeout):
        await provider.generate("synthetic", "model")
    sdk.error = None
    assert (await provider.generate("synthetic", "model")).text == "answer"
    assert sdk.calls == 3
    await asyncio.gather(provider.aclose(), provider.aclose())
    assert sdk.closes == int(owned)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider_type", [OpenAIProvider, BytezProvider, OpenRouterProvider, SGLangProvider]
)
async def test_sdk_created_by_provider_is_owned(provider_type, monkeypatch):
    sdk = FakeSDK()
    monkeypatch.setattr(providers, "AsyncOpenAI", lambda **kwargs: sdk)
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic")
    monkeypatch.setattr(
        providers,
        "get_settings",
        lambda: Settings(
            _env_file=None,
            bytez_api_key="synthetic",
            openrouter_api_key="synthetic",
        ),
    )
    provider = provider_type()
    await provider.generate("synthetic", "model")
    await provider.aclose()
    await provider.aclose()
    assert sdk.closes == 1


@pytest.mark.asyncio
async def test_close_waiter_cancellation_does_not_cancel_cleanup():
    entered = asyncio.Event()
    release = asyncio.Event()
    sdk = FakeSDK()

    async def close():
        sdk.closes += 1
        entered.set()
        await release.wait()

    sdk.close = close
    provider = OpenAIProvider(client=sdk, own_client=True)
    close_task = asyncio.create_task(provider.aclose())
    await entered.wait()
    close_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await close_task
    release.set()
    await provider.aclose()
    assert sdk.closes == 1


def test_provider_rejects_cross_loop_use_and_new_lifecycle_works():
    provider = OllamaProvider("http://fake.test", TrackingTransport())

    async def first_loop():
        await provider.generate("synthetic", "model")
        await provider.aclose()

    asyncio.run(first_loop())

    async def second_loop():
        with pytest.raises(RuntimeError, match="another event loop"):
            await provider.generate("synthetic", "model")
        with pytest.raises(RuntimeError, match="owning event loop"):
            await provider.aclose()
        fresh = OllamaProvider("http://fake.test", TrackingTransport())
        assert (await fresh.generate("synthetic", "model")).text == "answer"
        await fresh.aclose()

    asyncio.run(second_loop())


@pytest.mark.asyncio
async def test_enabled_memory_probe_is_off_loop_and_close_drains_cancelled_probe(monkeypatch):
    monkeypatch.setattr(
        providers,
        "get_settings",
        lambda: Settings(
            _env_file=None,
            ollama_model_memory_reserves_gb="model=1",
        ),
    )
    entered = threading.Event()
    release = threading.Event()
    probe_thread = []

    def memory():
        probe_thread.append(threading.get_ident())
        entered.set()
        release.wait(2)
        return 2 * 1024**3

    transport = TrackingTransport()
    provider = OllamaProvider("http://fake.test", transport, memory)
    task = asyncio.create_task(provider.generate("synthetic", "model"))
    try:
        async with asyncio.timeout(1):
            while not entered.is_set():
                await asyncio.sleep(0.001)
        assert probe_thread == [probe_thread[0]]
        assert probe_thread[0] != threading.get_ident()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert provider._memory_executor.pending == 1
        close = asyncio.create_task(provider.aclose())
        await asyncio.sleep(0)
        assert not close.done()
        release.set()
        await close
        assert provider._memory_executor.pending == 0
        assert transport.requests == []
    finally:
        release.set()
        await provider.aclose()


@pytest.mark.asyncio
async def test_disabled_memory_probe_does_not_create_executor():
    def memory():
        pytest.fail("disabled probe must not run")

    provider = OllamaProvider("http://fake.test", TrackingTransport(), memory)
    await provider.generate("synthetic", "model")
    assert provider._memory_executor is None
    await provider.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "available,match", [(None, "Unable to determine"), (0, "Insufficient host memory")]
)
async def test_memory_refusal_precedes_any_http_request(monkeypatch, available, match):
    monkeypatch.setattr(
        providers,
        "get_settings",
        lambda: Settings(
            _env_file=None,
            ollama_model_memory_reserves_gb="model=1",
        ),
    )
    provider = OllamaProvider("http://fake.test", TrackingTransport(), lambda: available)
    try:
        with pytest.raises(RuntimeError, match=match):
            await provider.generate("synthetic", "model")
        assert provider.client is None
    finally:
        await provider.aclose()


@pytest.mark.asyncio
async def test_bytez_measures_limiter_wait_separately_from_request():
    sdk = FakeSDK()
    recorder = PerformanceRecorder(enabled=True)
    provider = BytezProvider(client=sdk, max_concurrency=1, recorder=recorder)
    limiter = providers._bytez_limiter(1)
    await limiter.acquire()
    task = asyncio.create_task(provider.generate("synthetic", "model"))
    await asyncio.sleep(0.01)
    assert sdk.calls == 0
    limiter.release()
    result = await task
    assert result.limiter_wait_seconds >= 0.005
    assert result.request_seconds < result.limiter_wait_seconds
    assert set(recorder.snapshot()) == {"limiter_wait", "request"}
    await provider.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["success", "error", "cancel"])
async def test_catalog_probes_concurrently_and_closes_both_on_all_paths(monkeypatch, outcome):
    entered = set()
    both = asyncio.Event()
    closed = []

    class FakeProbe:
        def __init__(self, base_url):
            self.url = base_url

        async def list_models(self):
            entered.add(self.url)
            if len(entered) == 2:
                both.set()
            await both.wait()
            if outcome == "error":
                raise ValueError("synthetic")
            if outcome == "cancel":
                await asyncio.Event().wait()
            return ["model"]

        async def aclose(self):
            closed.append(self.url)

    monkeypatch.setattr(providers, "OllamaProvider", FakeProbe)
    monkeypatch.setattr(providers, "SGLangProvider", FakeProbe)
    task = asyncio.create_task(providers.get_model_catalog())
    await asyncio.wait_for(both.wait(), 1)
    if outcome == "cancel":
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    elif outcome == "error":
        with pytest.raises(ValueError, match="synthetic"):
            await task
    else:
        catalog = await task
        assert [row.provider for row in catalog][:4] == ["openai", "openai", "bytez", "openrouter"]
    assert len(closed) == 2
    assert len(set(closed)) == 2


@pytest.mark.asyncio
async def test_mock_close_contract_is_noop():
    await MockProvider().aclose()


@pytest.mark.parametrize("value", [None, -1, "100", True, float("nan"), float("inf")])
def test_invalid_ollama_timing_is_omitted(value):
    assert providers._nanoseconds(value) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("owned", [False, True])
async def test_sglang_catalog_client_reuses_and_closes_transport_once(owned):
    async def models(request):
        assert request.url.path == "/v1/models"
        assert set(request.extensions["timeout"].values()) == {2.0}
        return httpx.Response(200, json={"data": [{"id": "model"}]})

    transport = TrackingTransport(models)
    sdk = FakeSDK()
    provider = SGLangProvider("http://fake.test", sdk, transport, own_transport=owned)
    assert await provider.list_models() == ["model"]
    first = provider._catalog_client
    assert await provider.list_models() == ["model"]
    assert provider._catalog_client is first
    assert not first.is_closed
    await asyncio.gather(provider.aclose(), provider.aclose())
    assert first.is_closed
    assert sdk.closes == 0
    assert transport.closes == int(owned)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider_type", [OpenAIProvider, BytezProvider, OpenRouterProvider, SGLangProvider]
)
async def test_sdk_request_cancellation_still_allows_cleanup(provider_type):
    entered = asyncio.Event()
    sdk = FakeSDK()

    async def create(**kwargs):
        entered.set()
        await asyncio.Event().wait()

    sdk.responses.create = create
    sdk.chat.completions.create = create
    recorder = PerformanceRecorder(enabled=True)
    provider = provider_type(client=sdk, own_client=True, recorder=recorder)
    task = asyncio.create_task(provider.generate("synthetic", "model"))
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert recorder.snapshot()["request"]["count"] == 1
    await provider.aclose()
    assert sdk.closes == 1


@pytest.mark.asyncio
async def test_cancelled_bytez_limiter_wait_does_not_send_or_leak_permit():
    sdk = FakeSDK()
    provider = BytezProvider(client=sdk, max_concurrency=1)
    limiter = providers._bytez_limiter(1)
    await limiter.acquire()
    task = asyncio.create_task(provider.generate("synthetic", "model"))
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert sdk.calls == 0
    limiter.release()
    assert (await provider.generate("synthetic", "model")).text == "answer"
    await provider.aclose()


@pytest.mark.asyncio
async def test_borrowed_memory_executor_remains_usable(monkeypatch):
    from services.api.app.background import BoundedExecutor

    monkeypatch.setattr(
        providers,
        "get_settings",
        lambda: Settings(
            _env_file=None,
            ollama_model_memory_reserves_gb="model=1",
        ),
    )
    executor = BoundedExecutor(max_workers=2, max_pending=16)
    provider = OllamaProvider(
        "http://fake.test", TrackingTransport(), lambda: 2 * 1024**3, memory_executor=executor
    )
    try:
        await provider.generate("synthetic", "model")
        await provider.aclose()
        assert await executor.run(lambda: 42) == 42
    finally:
        await executor.aclose()
