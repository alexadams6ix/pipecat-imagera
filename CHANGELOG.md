# Changelog

## 0.1.1 (29 December 2026)

- If a start gets no clear answer, the error says that a picture may have been made and charged. Before, it only named the lost connection.
- An answer that breaks off halfway is asked for again.
- Errors name the request id once the API has accepted the run.
- A run whose state can no longer be read is cancelled, and the end of the pipeline waits up to five seconds for open cancellations.
- An empty `api_key` is an error. Before, the key from the environment took its place.
- The example asks for Pipecat 1.19, which it needs.

## 0.1.0 (29 December 2026)

First version on PyPI: `ImageraImageGenService` for Pipecat 1.17 and newer.
