# pipecat-imagera

Image generation for [Pipecat](https://github.com/pipecat-ai/pipecat), so a voice agent can show what it talks about. `ImageraImageGenService` turns a text frame into a picture with any of the text-to-image models on the [Imagera](https://imagera.ai) API, among them Z-Image, Seedream 5.5, FLUX 3.1, GPT Image 2 and Nano Banana 3. One key works for all of them.

We are the team behind Imagera and we maintain this package. It is a community integration, not a part of Pipecat.

## Install

```bash
uv add pipecat-imagera
```

Create a key at [platform.imagera.ai/keys](https://platform.imagera.ai/keys) and set it as `IMAGERA_API_KEY`. The API is paid from a prepaid balance in US dollars, from $5. The default model, Z-Image, cost $0.008 a picture on 26 December 2026.

## Use

```python
import aiohttp
from pipecat.frames.frames import TextFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat_imagera import ImageraImageGenService

async with aiohttp.ClientSession() as session:
    imagery = ImageraImageGenService(
        aiohttp_session=session,
        settings=ImageraImageGenService.Settings(
            model="seedream-5-5",
            aspect_ratio="16:9",
            inputs={"size": "2K"},
        ),
    )
    pipeline = Pipeline([transport.input(), imagery, transport.output()])
    # ... start the pipeline, then send a prompt:
    await worker.queue_frame(TextFrame("a paper boat on a dark green lake"))
```

The service draws every `TextFrame` that reaches it. What the user says and what the agent answers also travel as text frames, so in a voice agent put it where only your prompts arrive, for example in a branch of its own that you feed from a function call.

## Settings

| Setting        | Default     | What it does                                                                           |
| -------------- | ----------- | -------------------------------------------------------------------------------------- |
| `model`        | `"z-image"` | Id of a text-to-image model.                                                           |
| `aspect_ratio` | `None`      | Shape of the picture, for example `"16:9"`. `None` keeps the model's own default.      |
| `inputs`       | `{}`        | Other inputs of the model, for example `{"size": "2K"}`. An update replaces them all.  |

All three can change while the pipeline runs:

```python
from pipecat.frames.frames import ServiceUpdateSettingsFrame

await worker.queue_frame(ServiceUpdateSettingsFrame(delta=ImageraImageGenService.Settings(aspect_ratio="9:16")))
```

[The list of models](https://api.imagera.ai/v1/models?capability=text-to-image) is public and shows today's prices. A model's own address, such as [/v1/models/seedream-5-5](https://api.imagera.ai/v1/models/seedream-5-5), shows its inputs under `input_schema`. Models with `vector` in their id return SVG files, which a video frame cannot hold, so they end in an error.

The constructor also takes `api_key`, `timeout_secs` (120), `poll_interval_secs` (1) and `base_url`.

## What comes back

A picture arrives as a `URLImageRawFrame` in RGB, with a link to the original file in `url`. If a model makes several pictures, each one is a frame.

Anything that goes wrong arrives as an `ErrorFrame` in the API's own words, and its `category` says what kind of problem it is:

- `CONTENT_FILTERED`: the content check refused the prompt.
- `APPLICATION`: something is wrong with the prompt itself. Z-Image, for example, takes at most 1,000 characters.
- `QUOTA`: the balance is too low, or a spending limit you set on the key is reached.
- `AUTHENTICATION`: the key is wrong or revoked.

When the user interrupts, or after `timeout_secs`, the service asks the API to cancel the run. A run that was still in the queue then costs nothing. One that had already started or finished is charged. Refused and failed runs are free.

Once the API has accepted a run, an error names its request id. If a start gets no clear answer, for example because the line drops, the service asks again under the same key, so it is never charged twice. If no try is answered, the error says that a picture may have been made and charged.

## Example

[examples/picture.py](https://github.com/alexadams6ix/pipecat-imagera/blob/main/examples/picture.py) draws one picture as soon as you connect:

```bash
git clone https://github.com/alexadams6ix/pipecat-imagera
cd pipecat-imagera
export IMAGERA_API_KEY=...
uv run --extra example examples/picture.py "a paper boat on a dark green lake"
```

Open http://localhost:7860 and press Connect.

## Compatibility

Tested with Pipecat 1.17.0, 1.18.0 and 1.19.0 on Python 3.11, 3.13 and 3.14. The example needs Pipecat 1.19. The tests run against a small copy of the API on your own machine, so they need no key and cost nothing:

```bash
uv run --extra dev pytest
```

Changes are in [CHANGELOG.md](https://github.com/alexadams6ix/pipecat-imagera/blob/main/CHANGELOG.md). Problems and wishes: [open an issue](https://github.com/alexadams6ix/pipecat-imagera/issues).

BSD 2-Clause, like Pipecat.
