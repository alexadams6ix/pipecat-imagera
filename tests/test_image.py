"""The service against a small copy of the Imagera API that runs on this machine. Nothing here costs money."""

import asyncio
import io
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import aiohttp
import pytest
from aiohttp import web
from PIL import Image
from pipecat.frames.frames import ErrorFrame, InterruptionFrame, ServiceUpdateSettingsFrame, TextFrame, URLImageRawFrame
from pipecat.services.settings import TTSSettings
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.utils.errors import ErrorCategory

from pipecat_imagera import ImageraImageGenService

KEY = "ima_sk_test_" + "0" * 64


def png(size: tuple[int, int] = (64, 36), mode: str = "RGB") -> bytes:
    out = io.BytesIO()
    Image.new(mode, size, (200, 30, 90) if mode == "RGB" else (200, 30, 90, 0)).save(out, "PNG")
    return out.getvalue()


async def half_an_answer(request: web.Request) -> web.StreamResponse:
    """Accept the request, begin to answer, and drop the line."""
    reply = web.StreamResponse(headers={"Content-Type": "application/json", "Content-Length": "500"})
    await reply.prepare(request)
    await reply.write(b'{"request_id": "run-1"')
    assert request.transport
    request.transport.close()
    return reply


class Api:
    """Answers like https://api.imagera.ai and remembers what it was asked."""

    def __init__(self) -> None:
        self.statuses = deque(["COMPLETED"])
        self.refusals: deque[tuple[int, dict[str, Any], dict[str, str]]] = deque()
        self.pictures = [png()]
        self.submits: list[tuple[str, dict[str, Any], dict[str, str]]] = []
        self.cancelled: list[str] = []
        self.error: dict[str, str] | None = None
        self.slow = 0.0
        self.lost_starts = 0
        self.lost_looks = 0

    def app(self) -> web.Application:
        app = web.Application()
        app.router.add_post("/v1/queue/{model}", self.submit)
        app.router.add_get("/v1/queue/requests/{id}/status", self.status)
        app.router.add_put("/v1/queue/requests/{id}/cancel", self.cancel)
        app.router.add_get("/v1/queue/requests/{id}", self.result)
        app.router.add_get("/file/{n}", self.file)
        return app

    def next_status(self) -> str:
        return self.statuses.popleft() if len(self.statuses) > 1 else self.statuses[0]

    async def submit(self, request: web.Request) -> web.Response:
        self.submits.append((request.match_info["model"], await request.json(), dict(request.headers)))
        await asyncio.sleep(self.slow)
        if self.lost_starts:
            self.lost_starts -= 1
            return await half_an_answer(request)
        if self.refusals:
            status, body, headers = self.refusals.popleft()
            return web.json_response(body, status=status, headers=headers, content_type="application/problem+json")
        return web.json_response({"request_id": "run-1", "status": self.next_status()}, status=202)

    async def status(self, request: web.Request) -> web.Response:
        if self.lost_looks:
            self.lost_looks -= 1
            return await half_an_answer(request)
        answer: dict[str, Any] = {"request_id": request.match_info["id"], "status": self.next_status()}
        return web.json_response({**answer, "error": self.error} if self.error else answer)

    async def cancel(self, request: web.Request) -> web.Response:
        self.cancelled.append(request.match_info["id"])
        return web.json_response({"request_id": request.match_info["id"], "status": "CANCELLED"})

    async def result(self, request: web.Request) -> web.Response:
        base = f"{request.scheme}://{request.host}"
        return web.json_response({"images": [{"url": f"{base}/file/{n}"} for n in range(len(self.pictures))]})

    async def file(self, request: web.Request) -> web.Response:
        return web.Response(body=self.pictures[int(request.match_info["n"])], content_type="image/png")


@asynccontextmanager
async def service(api: Api, **options: Any) -> AsyncIterator[ImageraImageGenService]:
    runner = web.AppRunner(api.app())
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    try:
        async with aiohttp.ClientSession() as session:
            yield ImageraImageGenService(
                aiohttp_session=session,
                api_key=KEY,
                base_url=f"http://127.0.0.1:{port}",
                poll_interval_secs=0.01,
                **options,
            )
    finally:
        await runner.cleanup()


async def draw(made: ImageraImageGenService, prompt: str = "a paper boat") -> list[Any]:
    return [frame async for frame in made.run_image_gen(prompt)]


async def test_a_prompt_becomes_a_picture_in_a_pipeline() -> None:
    api = Api()
    api.statuses = deque(["IN_QUEUE", "IN_PROGRESS", "COMPLETED"])
    async with service(api) as made:
        down, _ = await run_test(
            made,
            frames_to_send=[TextFrame("a paper boat")],
            expected_down_frames=[TextFrame, URLImageRawFrame],
        )
    picture = down[1]
    assert isinstance(picture, URLImageRawFrame)
    assert (picture.size, picture.format, len(picture.image)) == ((64, 36), "RGB", 64 * 36 * 3)
    assert picture.url and picture.url.endswith("/file/0")
    model, body, headers = api.submits[0]
    assert (model, body) == ("z-image", {"prompt": "a paper boat"})
    assert headers["Authorization"] == f"Key {KEY}"
    assert headers["Idempotency-Key"]


async def test_settings_reach_the_model_and_can_change_while_it_runs() -> None:
    api = Api()
    Settings = ImageraImageGenService.Settings
    first = Settings(model="seedream-5-5", aspect_ratio="16:9", inputs={"size": "2K"})
    async with service(api, settings=first) as made:
        await run_test(
            made,
            frames_to_send=[
                TextFrame("one"),
                ServiceUpdateSettingsFrame(delta=Settings(model="z-image", inputs={})),
                TextFrame("two"),
            ],
            expected_down_frames=[TextFrame, URLImageRawFrame, TextFrame, URLImageRawFrame],
        )
    assert [(model, body) for model, body, _ in api.submits] == [
        ("seedream-5-5", {"prompt": "one", "aspect_ratio": "16:9", "size": "2K"}),
        ("z-image", {"prompt": "two", "aspect_ratio": "16:9"}),
    ]


async def test_settings_for_another_service_pass_through() -> None:
    api = Api()
    async with service(api) as made:
        frame = ServiceUpdateSettingsFrame(delta=TTSSettings(voice="x"))
        await run_test(made, frames_to_send=[frame], expected_down_frames=[ServiceUpdateSettingsFrame])


async def test_every_picture_of_a_run_arrives_as_rgb() -> None:
    api = Api()
    api.pictures = [png(), png((10, 10), "RGBA")]
    async with service(api, settings=ImageraImageGenService.Settings(inputs={"num_images": 2})) as made:
        frames = await draw(made)
    assert [(f.size, f.format, len(f.image)) for f in frames] == [((64, 36), "RGB", 6912), ((10, 10), "RGB", 300)]


async def test_a_refused_prompt_is_an_error_frame_that_names_the_field() -> None:
    api = Api()
    problem = {
        "title": "Invalid request",
        "detail": "One input is not accepted.",
        "code": "invalid_request",
        "retryable": False,
        "errors": [{"path": "/aspect_ratio", "rule": "enum", "message": "must be one of 1:1, 4:3"}],
    }
    api.refusals.append((422, problem, {}))
    async with service(api) as made:
        (frame,) = await draw(made)
    assert isinstance(frame, ErrorFrame)
    assert frame.error == "Imagera: One input is not accepted. aspect_ratio: must be one of 1:1, 4:3"
    assert len(api.submits) == 1


@pytest.mark.parametrize(
    ("status", "problem", "category", "still_usable"),
    [
        (401, {"code": "unauthorized"}, ErrorCategory.AUTHENTICATION, False),
        (402, {"code": "insufficient_balance"}, ErrorCategory.QUOTA, True),
        (422, {"code": "invalid_request", "errors": [{"path": "/size"}]}, ErrorCategory.INVALID_REQUEST, False),
        (422, {"code": "invalid_request", "errors": [{"path": "/prompt"}]}, ErrorCategory.APPLICATION, True),
        (429, {"code": "spend_limit_exceeded", "retryable": False}, ErrorCategory.QUOTA, True),
        (451, {"code": "content_policy"}, ErrorCategory.CONTENT_FILTERED, True),
    ],
)
async def test_pipecat_learns_what_kind_of_refusal_it_was(
    status: int, problem: dict[str, Any], category: ErrorCategory, still_usable: bool
) -> None:
    api = Api()
    api.refusals.append((status, problem, {"Retry-After": "3600"}))
    async with service(api) as made:
        _, up = await run_test(
            made,
            frames_to_send=[TextFrame("a paper boat")],
            expected_down_frames=[TextFrame],
            expected_up_frames=[ErrorFrame],
        )
        assert made.is_usable is still_usable
    assert isinstance(up[0], ErrorFrame)
    assert up[0].category is category


async def test_a_busy_api_is_asked_again_with_the_same_key() -> None:
    api = Api()
    api.refusals.append((429, {"title": "Too many requests"}, {"Retry-After": "0"}))
    api.refusals.append((409, {"code": "idempotency_conflict", "title": "Still being accepted"}, {"Retry-After": "0"}))
    async with service(api) as made:
        (frame,) = await draw(made)
    assert isinstance(frame, URLImageRawFrame)
    keys = [headers["Idempotency-Key"] for _, _, headers in api.submits]
    assert len(keys) == 3 and len(set(keys)) == 1


async def test_a_start_whose_answer_is_lost_is_found_again_under_the_same_key() -> None:
    api = Api()
    api.lost_starts = 1
    async with service(api) as made:
        (frame,) = await draw(made)
    assert isinstance(frame, URLImageRawFrame)
    assert len({headers["Idempotency-Key"] for _, _, headers in api.submits}) == 1


@pytest.mark.parametrize("last", ["lost", "refused"])
async def test_a_start_without_a_clear_answer_is_never_called_free(last: str) -> None:
    api = Api()
    api.lost_starts = 3 if last == "lost" else 1
    api.refusals.append((401, {"title": "The key was revoked."}, {}))
    async with service(api) as made:
        _, up = await run_test(
            made,
            frames_to_send=[TextFrame("a paper boat")],
            expected_down_frames=[TextFrame],
            expected_up_frames=[ErrorFrame],
        )
    assert isinstance(up[0], ErrorFrame)
    assert up[0].error.endswith("so a picture may have been made and charged.")
    assert up[0].category is (ErrorCategory.CONNECTIVITY if last == "lost" else ErrorCategory.AUTHENTICATION)


async def test_a_start_that_never_reached_the_api_says_only_that() -> None:
    async with aiohttp.ClientSession() as session:
        made = ImageraImageGenService(aiohttp_session=session, api_key=KEY, base_url="http://127.0.0.1:1")
        (frame,) = await draw(made)
    assert isinstance(frame, ErrorFrame)
    assert "no connection to the API" in frame.error and "charged" not in frame.error


async def test_a_run_nobody_can_look_at_any_more_is_cancelled_and_named() -> None:
    api = Api()
    api.statuses = deque(["IN_QUEUE"])
    api.lost_looks = 3
    async with service(api) as made:
        (frame,) = await draw(made)
        await made.cleanup()
    assert isinstance(frame, ErrorFrame)
    assert frame.error.endswith("(request run-1)")
    assert api.cancelled == ["run-1"]


async def test_a_failed_run_is_an_error_frame() -> None:
    api = Api()
    api.statuses = deque(["IN_PROGRESS", "FAILED"])
    api.error = {"code": "provider_error", "message": "The model could not finish this picture."}
    async with service(api) as made:
        (frame,) = await draw(made)
    assert isinstance(frame, ErrorFrame)
    assert frame.error == "Imagera: The model could not finish this picture. (request run-1)"


async def test_a_file_that_is_no_picture_is_an_error_frame() -> None:
    api = Api()
    api.pictures = [b"<svg xmlns='http://www.w3.org/2000/svg'/>"]
    async with service(api) as made:
        (frame,) = await draw(made)
    assert isinstance(frame, ErrorFrame)


async def test_a_run_that_takes_too_long_is_cancelled() -> None:
    api = Api()
    api.statuses = deque(["IN_QUEUE"])
    async with service(api, timeout_secs=0.1) as made:
        (frame,) = await draw(made)
        await asyncio.sleep(0.1)
    assert isinstance(frame, ErrorFrame)
    assert frame.error == "Imagera: no picture after 0.1 seconds (request run-1)"
    assert api.cancelled == ["run-1"]


@pytest.mark.parametrize("slow", [0.0, 0.2], ids=["while it waits", "while it submits"])
async def test_an_interruption_cancels_the_run(slow: float) -> None:
    api = Api()
    api.statuses = deque(["IN_QUEUE"])
    api.slow = slow
    async with service(api) as made:
        await run_test(
            made,
            frames_to_send=[TextFrame("a paper boat"), SleepFrame(0.1), InterruptionFrame(), SleepFrame(0.3)],
            expected_down_frames=[TextFrame, InterruptionFrame],
        )
    assert api.cancelled == ["run-1"]


async def test_the_end_of_the_pipeline_waits_for_the_cancellation() -> None:
    api = Api()
    api.statuses = deque(["IN_QUEUE"])
    api.slow = 0.3
    async with service(api) as made:
        task = asyncio.create_task(draw(made))
        await asyncio.sleep(0.1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await made.cleanup()
        assert api.cancelled == ["run-1"]


async def test_an_empty_key_is_never_replaced_by_the_one_of_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IMAGERA_API_KEY", KEY)
    async with aiohttp.ClientSession(raise_for_status=True) as session:
        with pytest.raises(ValueError, match="platform.imagera.ai/keys"):
            ImageraImageGenService(aiohttp_session=session, api_key="")


async def test_no_key_is_said_at_the_start(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("IMAGERA_API_KEY", raising=False)
    async with aiohttp.ClientSession() as session:
        with pytest.raises(ValueError, match="platform.imagera.ai/keys"):
            ImageraImageGenService(aiohttp_session=session)
