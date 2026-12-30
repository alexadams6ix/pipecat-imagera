"""Pictures for Pipecat pipelines, made by the text-to-image models on the Imagera API."""

from __future__ import annotations

import asyncio
import io
import os
import uuid
from collections.abc import AsyncGenerator, Sequence
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote

import aiohttp
from loguru import logger
from PIL import Image
from pipecat.frames.frames import ErrorFrame, Frame, ServiceUpdateSettingsFrame, URLImageRawFrame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.image_service import ImageGenService
from pipecat.services.settings import ImageGenSettings
from pipecat.utils.errors import ErrorCategory
from pipecat.utils.types import NOT_GIVEN, NotGiven

__all__ = ["ImageraError", "ImageraImageGenService", "ImageraImageGenSettings"]
__version__ = "0.1.1"

API_URL = "https://api.imagera.ai"
KEYS_URL = "https://platform.imagera.ai/keys"

_FINISHED = {"COMPLETED", "FAILED", "CANCELLED"}
_ATTEMPTS = 3
_CLEANUP_SECS = 5.0
# Codes of 5xx answers that say: nothing is running and nothing was charged.
_NOT_CHARGED = {"price_unavailable", "wallet_unavailable", "not_implemented", "provider_error"}
_LOST = (aiohttp.ClientConnectionError, aiohttp.ClientPayloadError)
_UNCLEAR = "The start got no clear answer, so a picture may have been made and charged."


class ImageraError(Exception):
    """A refused request or a run that made no picture.

    Attributes:
        status: The HTTP status of a refusal.
        code: The API's name for the reason, for example ``"content_policy"``.
        fields: The inputs the API refused.
        unclear: The request may have been carried out although it got no clear answer.
    """

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        code: str | None = None,
        fields: Sequence[str] = (),
        unclear: bool = False,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.fields = tuple(fields)
        self.unclear = unclear


@dataclass
class ImageraImageGenSettings(ImageGenSettings):
    """What to draw with. Every field can change while the pipeline runs.

    Parameters:
        model: Id of a text-to-image model, for example ``"z-image"`` or ``"seedream-5-5"``.
        aspect_ratio: Shape of the picture, for example ``"16:9"``. ``None`` keeps the model's own default.
        inputs: Other inputs of the chosen model, for example ``{"size": "2K"}``. An update replaces them all.
    """

    aspect_ratio: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    inputs: dict[str, Any] | NotGiven = field(default_factory=lambda: NOT_GIVEN)


class ImageraImageGenService(ImageGenService):
    """Turns every ``TextFrame`` into a picture with a model on the Imagera API.

    A picture arrives as a ``URLImageRawFrame`` in RGB, with the link to the original file. A refused prompt, a failed
    run or a lost connection arrives as an ``ErrorFrame`` and the pipeline goes on.
    """

    Settings = ImageraImageGenSettings
    _settings: ImageraImageGenSettings

    def __init__(
        self,
        *,
        aiohttp_session: aiohttp.ClientSession,
        api_key: str | None = None,
        settings: ImageraImageGenSettings | None = None,
        timeout_secs: float = 120.0,
        poll_interval_secs: float = 1.0,
        base_url: str = API_URL,
        **kwargs: Any,
    ) -> None:
        """Create the service.

        Args:
            aiohttp_session: The session for all requests and downloads.
            api_key: An Imagera API key. Defaults to the environment variable ``IMAGERA_API_KEY``.
            settings: The model and its inputs. Defaults to ``z-image`` with the model's own defaults.
            timeout_secs: How long one prompt may take, download included.
            poll_interval_secs: Pause between two looks at a run.
            base_url: Address of the API.
            **kwargs: Passed on to ``ImageGenService``.
        """
        chosen = self.Settings(model="z-image", aspect_ratio=None, inputs={})
        if settings is not None:
            chosen.apply_update(settings)
        super().__init__(settings=chosen, **kwargs)
        self._api_key = (os.environ.get("IMAGERA_API_KEY", "") if api_key is None else api_key).strip()
        if not self._api_key:
            raise ValueError(f"Set IMAGERA_API_KEY or pass api_key. Create a key at {KEYS_URL}")
        self._session = aiohttp_session
        self._timeout_secs = timeout_secs
        self._poll_interval_secs = poll_interval_secs
        self._base_url = base_url.rstrip("/")
        self._leftovers: set[asyncio.Task[None]] = set()

    def can_generate_metrics(self) -> bool:
        """The time from prompt to picture is reported as a processing metric."""
        return True

    async def cleanup(self) -> None:
        """Give the last cancellations a moment before the pipeline and its session are gone."""
        await super().cleanup()
        if self._leftovers:
            await asyncio.wait(self._leftovers, timeout=_CLEANUP_SECS)

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        """Draw ``TextFrame``s, and take new settings from a ``ServiceUpdateSettingsFrame``."""
        if (
            isinstance(frame, ServiceUpdateSettingsFrame)
            and isinstance(frame.delta, self.Settings)
            and frame.service in (None, self)
        ):
            await self._update_settings(frame.delta)
        else:
            await super().process_frame(frame, direction)

    async def run_image_gen(self, prompt: str) -> AsyncGenerator[Frame, None]:
        """Draw one prompt.

        Args:
            prompt: What the picture should show.

        Yields:
            One ``URLImageRawFrame`` per picture, or one ``ErrorFrame`` that says what went wrong.
        """
        started: list[str] = []
        try:
            async with asyncio.timeout(self._timeout_secs):
                frames = await self._draw(prompt, started)
        except (ImageraError, aiohttp.ClientError, OSError) as error:
            late = isinstance(error, TimeoutError) and not isinstance(error, aiohttp.ClientError)
            text = f"no picture after {self._timeout_secs:g} seconds" if late else str(error) or type(error).__name__
            run = f" (request {started[0]})" if started else ""
            yield ErrorFrame(error=f"Imagera: {text}{run}", exception=error)
        else:
            for frame in frames:
                yield frame

    async def _draw(self, prompt: str, started: list[str]) -> list[URLImageRawFrame]:
        model = str(self._settings.model)
        inputs: dict[str, Any] = {**(self._settings.inputs or {}), "prompt": prompt}
        if self._settings.aspect_ratio:
            inputs["aspect_ratio"] = self._settings.aspect_ratio
        submit = asyncio.create_task(
            self._call(
                "POST",
                f"/v1/queue/{quote(model, safe='')}",
                json=inputs,
                headers={"Idempotency-Key": str(uuid.uuid4())},
            )
        )
        try:
            run = await asyncio.shield(submit)
            started.append(run["request_id"])
            path = f"/v1/queue/requests/{run['request_id']}"
            while run["status"] not in _FINISHED:
                await asyncio.sleep(self._poll_interval_secs)
                run = await self._call("GET", f"{path}/status")
        except ImageraError as error:
            if started:
                self._drop(submit)
            elif error.unclear:
                error.args = (f"{error} {_UNCLEAR}",)
            raise
        except asyncio.CancelledError:
            self._drop(submit)
            raise
        if run["status"] != "COMPLETED":
            error = run.get("error") or {}
            raise ImageraError(error.get("message") or f"{model} ended as {run['status']}.", code=error.get("code"))
        pictures = (await self._call("GET", path)).get("images") or []
        if not pictures:
            raise ImageraError(f"{model} sent no picture. Choose a text-to-image model.")
        logger.debug(f"{self}: {model} made {len(pictures)} picture(s)")
        return [await self._download(picture["url"]) for picture in pictures]

    def _classify_error(self, exception: Exception) -> ErrorCategory | None:
        """Tell a refused prompt from a broken service: after a refused prompt the next one may work."""
        if isinstance(exception, ImageraError):
            if exception.code == "connection_lost":
                return ErrorCategory.CONNECTIVITY
            if exception.code == "content_policy":
                return ErrorCategory.CONTENT_FILTERED
            if exception.code == "spend_limit_exceeded":
                return ErrorCategory.QUOTA
            if exception.fields == ("prompt",):
                return ErrorCategory.APPLICATION
        return None

    def _drop(self, submit: asyncio.Task[Any]) -> None:
        """Nobody waits for this picture any more: ask for a cancellation, free while the run is still queued."""

        async def cancel() -> None:
            run: dict[str, Any] = {}
            try:
                run = await submit
                await self._call("PUT", f"/v1/queue/requests/{run['request_id']}/cancel")
            except Exception as error:
                logger.warning(f"{self}: run {run.get('request_id', 'without an id')} was not cancelled: {error}")

        task = asyncio.create_task(cancel())
        self._leftovers.add(task)
        task.add_done_callback(self._leftovers.discard)

    async def _download(self, url: str) -> URLImageRawFrame:
        async with self._session.get(url) as reply:
            reply.raise_for_status()
            data = await reply.read()
        pixels, size = await asyncio.to_thread(_to_rgb, data)
        return URLImageRawFrame(url=url, image=pixels, size=size, format="RGB")

    async def _call(self, method: str, path: str, *, headers: dict[str, str] | None = None, **request: Any) -> Any:
        """One request, repeated when the line drops or the API is busy. A submit repeats with the same key."""
        sent = {
            "Authorization": f"Key {self._api_key}",
            "User-Agent": f"pipecat-imagera/{__version__}",
            **(headers or {}),
        }
        unclear = False
        for attempt in range(1, _ATTEMPTS + 1):
            pause = float(attempt)
            try:
                async with self._session.request(
                    method, self._base_url + path, headers=sent, raise_for_status=False, **request
                ) as reply:
                    if reply.ok:
                        return await reply.json()
                    refusal, may_repeat = await _refusal(reply)
                    # Once a try got no clear answer, a later refusal says nothing about that one.
                    refusal.unclear = unclear = unclear or refusal.unclear
                    if attempt == _ATTEMPTS or not may_repeat:
                        raise refusal
                    after = reply.headers.get("Retry-After", "")
                    pause = float(after) if after.isdigit() else pause
            except _LOST as error:
                unclear = unclear or not isinstance(error, aiohttp.ClientConnectorError)
                if attempt == _ATTEMPTS:
                    text = f"no connection to the API: {error or type(error).__name__}."
                    raise ImageraError(text, code="connection_lost", unclear=unclear) from error
            await asyncio.sleep(pause)
        raise AssertionError("unreachable")


async def _refusal(reply: aiohttp.ClientResponse) -> tuple[ImageraError, bool]:
    """The API's problem document as an error that names every wrong input, and whether a repeat may help."""
    try:
        problem = await reply.json(content_type=None)
    except ValueError:
        problem = None
    if not isinstance(problem, dict):
        problem = {}
    wrong = [(str(e.get("path", "")).strip("/"), e.get("message")) for e in problem.get("errors") or []]
    text = problem.get("detail") or problem.get("title") or f"HTTP {reply.status}"
    # A conflict: the first try under the same key is still being accepted.
    code = problem.get("code")
    unclear = (
        reply.status == 408 or code == "idempotency_conflict" or (reply.status >= 500 and code not in _NOT_CHARGED)
    )
    error = ImageraError(
        " ".join([text, *(f"{name}: {message}" for name, message in wrong)]),
        status=reply.status,
        code=code,
        fields=[name for name, _ in wrong],
        unclear=unclear,
    )
    return error, bool(problem.get("retryable", unclear or reply.status == 429 or reply.status >= 500))


def _to_rgb(data: bytes) -> tuple[bytes, tuple[int, int]]:
    with Image.open(io.BytesIO(data)) as image:
        rgb = image.convert("RGB")
    return rgb.tobytes(), rgb.size
