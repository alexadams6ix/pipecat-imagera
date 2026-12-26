"""A bot that draws one picture as soon as you connect.

    export IMAGERA_API_KEY=...
    uv run --extra example examples/picture.py "a paper boat on a dark green lake, early morning, photo"

Then open http://localhost:7860 and press Connect.
"""

import sys

import aiohttp
from loguru import logger
from pipecat.frames.frames import TextFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.workers.runner import WorkerRunner

from pipecat_imagera import ImageraImageGenService

PROMPT = "a paper boat on a dark green lake, early morning, photo"


async def bot(runner_args: RunnerArguments) -> None:
    transport = await create_transport(
        runner_args,
        audio_in_enabled=False,
        audio_out_enabled=False,
        video_out_enabled=True,
        video_out_width=1024,
        video_out_height=1024,
    )
    async with aiohttp.ClientSession() as session:
        imagery = ImageraImageGenService(aiohttp_session=session)
        worker = PipelineWorker(
            Pipeline([transport.input(), imagery, transport.output()]),
            idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
        )
        runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
        await runner.add_workers(worker)

        @transport.event_handler("on_client_connected")
        async def on_client_connected(transport, client):
            logger.info(f"Drawing: {PROMPT}")
            await worker.queue_frame(TextFrame(PROMPT))

        @transport.event_handler("on_client_disconnected")
        async def on_client_disconnected(transport, client):
            await runner.cancel()

        await runner.run()


if __name__ == "__main__":
    from pipecat.runner.run import main

    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        PROMPT = sys.argv.pop(1)
    main()
