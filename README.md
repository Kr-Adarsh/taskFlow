# TaskFlow; Autonomous AI Task Worker

TaskFlow takes an objective in plain language and works through it using a browser, local documents and a Python sandbox. You describe the outcome; the agent plans the steps, chooses tools and checks what actually happened before reporting the result.

It is one reusable agent runtime, with different capabilities available to it. The current workspace includes Finance, CRM and Support apps, along with source documents and datasets. These give it somewhere to perform real actions: fill forms, save records, retrieve information and generate analysis files. The same runtime handles the different objectives without a separate scripted workflow for each demo.

I also brought in work from two of my other projects: [whisper-dictate](https://github.com/Kr-Adarsh/whisper-dictate) for voice input and [voice_assistant](https://github.com/Kr-Adarsh/voice_assistant) for spoken replies. This locally built voice layer lets you dictate an objective, review the text and hear the outcome. Speech models run on the app server without a separate speech API; planning and decisions use the selected Gemini or Groq provider.

*This is a first prototype.*

## What it can do

- **Answer simple questions:** respond naturally to general questions, explain available capabilities and list registered files before deciding whether a task needs tools.
- **Work through web apps:** inspect pages, look up accounts and submit forms through Playwright, with changes saved in the workspace.
- **Read local sources:** search PDFs and text documents, then use the relevant excerpts to carry out a task.
- **Run Python in a sandbox:** generate and execute code for data analysis, returning calculated results, tables and downloadable files. Full datasets stay local; the model sees a bounded profile and compact results.
- **Keep you informed:** stream actions, observations and verification results to the dashboard, with screenshots, run history and generated artifacts available to inspect.
- **Accept voice input and speak back:** use the same dashboard control for dictation and spoken outcomes. Typed input works independently of the optional voice layer.

## System flow

![System workflow](image.png)

Type or dictate a request, review it and choose **Start task**. A short LLM intake can answer directly, explain an unavailable action or ask for clarification. Requests that need tools continue into the agent, which plans the steps and carries observations forward as it works. The dashboard shows progress throughout the run.

Completion goes through independent checks of the saved records, source documents or calculated output, followed by a check for unintended database changes. The final report shows whether the task was verified, failed or needs clarification, with a short spoken reply when voice is enabled.

A few practical choices help keep this loop grounded. Only controls from the current browser page remain actionable, while information gathered earlier stays available as evidence. A saved record is checked before the agent continues, and a successful Python run supplies the actual result rather than relying on the model to repeat it correctly. These decisions, along with the runtime structure and sandbox boundaries, are explained in [the architecture](docs/architecture.md).

## Run locally

Tested with Python 3.12 on Linux, Chrome, bubblewrap and libseccomp. On Debian/Ubuntu:

```bash
sudo apt install bubblewrap libseccomp2
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env
```

Set your provider credentials in `.env`. The example configuration uses Gemini:

```bash
LLM_PROVIDER=gemini
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_API_KEY=your-key
```

To use Groq instead, set `LLM_PROVIDER=groq`, `GROQ_MODEL=openai/gpt-oss-120b` and `GROQ_KEY`. Provider selection is explicit; TaskFlow does not automatically switch providers or models.

For voice input and spoken replies, install the optional assistant dependencies and cache both models once:

```bash
.venv/bin/pip install -r requirements-assistant.txt
.venv/bin/python -m backend.app.voice.stt --download-model
.venv/bin/python -m backend.app.voice.tts --download-model
```

Prepare the models as the user running the server. Speech settings are listed in `.env.example`; pass them through the server environment when changing the defaults. Typed tasks work without the assistant dependencies.

Then start the server:

```bash
.venv/bin/uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/dashboard. Use one server process and one active run. **Reset Demo** restores synthetic records while preserving run history.

Chrome defaults to `/usr/bin/google-chrome`; change `TASKFLOW_CHROME_PATH` if needed. For a different address or storage location, see [configuration and limits](docs/architecture.md#configuration-and-limits).

## Examples and validation (synthesized)

The current demos cover three kinds of work:

- Find the latest invoice from Acme Corp, enter its amount and due date into Finance, and verify the saved record.
- Read complaint 4821, check the customer's CRM account, and create a high-priority support ticket if they are an Enterprise customer.
- Analyze `sales.csv` to find the region with the largest absolute revenue decline between August and September 2026, including the calculated decline.

These objectives passed live tests with both Groq and Gemini. The latest recorded full regression suite passed 533 tests; the final conversation, dashboard and speech checks passed 81 tests. See [validation results](docs/validations.md) for the live outcomes, usage and timing.

Run deterministic tests without model calls:

```bash
TASKFLOW_RUN_REAL=0 .venv/bin/pytest -q tests
```

Live acceptance tests consume provider quota and are [opt-in](docs/architecture.md#validation).

## Live deployment

TaskFlow is also running as a small hosted demo on AWS EC2:

**Live demo:** https://ai-worker.duckdns.org/dashboard

The current deployment uses:

- Ubuntu 24.04 on EC2
- 2 vCPU / 4 GB RAM
- Docker for the application runtime
- Headless Chromium + Playwright for browser actions
- Bubblewrap + seccomp for isolated Python execution
- Caddy as the HTTPS reverse proxy
- DuckDNS for the public hostname

FastAPI runs inside the container on port `8000`, while Caddy exposes the app over HTTPS.

The Python sandbox also runs inside Docker, so the container needs the namespace/mount permissions required by Bubblewrap. API keys remain outside the image and are supplied through environment variables.

For a voice-enabled deployment, install `requirements-assistant.txt` in the image, include the bundled browser VAD assets, and persist the Whisper and Kokoro model caches. Microphone capture and playback happen in the browser over HTTPS; STT and TTS run on the app server.

It's deployed as a public demo of the prototype rather than a production multi-user service..

## Scope

Currently it's just a synthetic local prototype for one trusted operator, without production authentication or deployment guarantees. Verification supports the current applications, labelled sources and grouped numeric comparisons; arbitrary domains, layouts and analyses are not universally supported. Ties, ambiguous identities and missing fields stay unresolved.

Company-name aliases and other feature improvs have been leftout, will work on them later. Thus use the vendor or customer name shown in the source records.

## Author

This was a great project to build and learn from. In the future, once it's running even more smoothly and supports broader desktop-level tools and actions, at this point I'd love to integrate my [whisper-dictate](https://github.com/kr-adarsh/whisper-dictate) project into this to turn it into a full Jarvis-like assistant..haha, maybe later. 
[Update: `whisper-dictate` integrated!]

*~Kr-Adarsh*
