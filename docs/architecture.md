# TaskFlow architecture

TaskFlow uses one LangGraph runtime to plan and execute objectives across a synthetic company workspace. The model selects actions; the surrounding code controls tool access, state, execution limits and verification. There are no separate invoice, complaint or sales workflow scripts.

The [README](../README.md) introduces the capabilities and local setup. This document covers how the components work together and where their authority ends.

```mermaid
flowchart TD
    subgraph UI_Layer ["Interface & Control"]
        UI["Execution<br/>Dashboard"]
        API["FastAPI<br/>Run API"]
        Mic["Browser Microphone<br/>Silero VAD"]
        Playback["Browser<br/>Speech Playback"]
        UI --> Mic
        UI <-->|Stream / Control| API
    end

    subgraph Voice ["Voice Assistance — STT and TTS"]
        VoiceAPI["FastAPI<br/>Voice API"]
        STT["Faster-Whisper<br/>Self-hosted STT"]
        TTS["Kokoro<br/>Self-hosted TTS"]
        Mic -->|Recorded audio| VoiceAPI
        VoiceAPI -->|Transcribe| STT
        STT -->|Transcript to review| UI
        UI -->|Final-report text| VoiceAPI
        VoiceAPI -->|Synthesize| TTS
        TTS -->|WAV audio| Playback
    end

    subgraph Core ["Agent Runtime"]
        Graph["LangGraph<br/>Runtime"]
        Model["Selected LLM<br/>Provider"]
        Intake["Conversational<br/>Intake"]
        UI --> Intake
        Intake <--> Model
        Intake -->|Reply / Clarification| UI
        Intake -->|Execute original request| API
        API --> Graph
        Graph <--> Model
    end

    subgraph Tools_Layer ["Capability Registry"]
        Tools["Capability<br/>Registry"]
        Browser["Browser<br/>Actions"]
        Docs["Local Document<br/>Retrieval"]
        Python["Isolated<br/>Python Worker"]

        Graph --> Tools
        Tools --> Browser
        Tools --> Docs
        Tools --> Python
    end

    subgraph Workspace ["Target Applications"]
        Apps[("Company Apps<br/>& SQLite")]
        Browser --> Apps
    end

    subgraph Assurance ["Independent Verification & Audit"]
        Verify["Independent<br/>Verification"]
        Audit["Final Mutation<br/>Audit"]

        Graph --> Verify
        Verify -.->|Inspect State| Apps
        Verify -.->|Read Sources| Docs
        Verify -.->|Validate Output| Python
        Verify --> Audit
    end

    Audit -.->|Results & Evidence| UI
```

## Component ownership

| Component | Location | Responsibility |
| --- | --- | --- |
| Dashboard | `backend/app/static/dashboard.html` | Objective input, live progress, workspace views, reports and artifacts |
| Conversational intake | `backend/app/conversation.py`, `backend/app/api/conversation.py` | LLM routing and direct replies using capability descriptions and registered-file metadata |
| Run API | `backend/app/api/runs.py` | Reserve runs, expose persisted history and stream events over SSE |
| Agent runtime | `backend/app/agent_v2/` | Typed planning, execution, evidence, recovery and verification transitions |
| Provider adapter | `backend/app/agent/provider.py` | Gemini/Groq transport, structured generation, validation, usage and rate limits |
| Tool registry | `backend/app/tools/` | Browser actions and local document retrieval through declared tool contracts |
| Python capability | `backend/app/capabilities/python/` | Dataset profiles, code validation, isolated execution and calculation checks |
| Workspace | `backend/app/workspace/` | SQLite records, application services, seeding/reset and run ownership |
| Voice layer | `backend/app/voice/`, `backend/app/api/voice.py` | Optional speech inference and audio endpoints, separate from agent execution |

The run API imports `AgentRunner` from `agent_v2/graph.py`, with shared provider and verification code under `agent/`.

## Conversational intake

The dashboard first sends the request to `POST /api/conversation`. One structured call through the selected provider chooses `reply`, `clarify` or `execute`; there are no phrase-matching rules. The prompt includes current tool descriptions and a bounded catalogue of registered filenames, titles and types, without file contents or private filesystem paths.

General questions, capability explanations, file listings and clear capability limitations can receive a direct response. Questions requiring document contents, saved records or computed results go through the existing verified execution path. Mixed requests retain their full objective. If part of a request is unsupported, intake asks about the scope rather than quietly executing a reduced task.

Direct replies appear in the Outcome area as assistant replies, with verification marked not applicable. They can use the same speech playback as task reports. They do not create run history, dispatch tools, reserve the workspace or modify business records. The exchange is standalone; multi-turn conversation memory is not implemented.

For `execute`, the browser sends the unchanged objective to `POST /api/runs`. That endpoint and the agent runtime remain independently usable by existing API clients. Intake failures and timeouts do not fall back to execution. The intake has a 90-second server deadline and uses the existing provider validation, bounded repair and quota handling. It adds a model request before a dashboard-started run; that usage is separate from the run's report. Direct replies display their own provider usage.

## Run lifecycle and ownership

Starting a run reserves the workspace before execution begins. One process owns one active run; competing starts, business writes and resets from other clients are rejected while that ownership is held. Resetting demo data preserves run history.

The planner produces typed subtasks with capabilities and dependencies. The executor selects one tool action at a time from the available observations. The runtime validates the action against the tool schema, dispatches it and records the outcome before deciding the next transition.

A confirmed mutation together with an observed persisted change routes directly to independent verification before another executor decision. A submit message alone is insufficient. Read-only actions, unchanged records and writes with an unknown outcome do not establish a successful mutation. Tasks that correctly require no write, such as a non-Enterprise complaint, still need verification.

Failures are returned to the executor as observations. A known pre-commit failure, such as the demo's injected 503, lets the model decide whether to retry. An unknown write outcome requires inspecting state. Verification findings can return to the execution loop within its existing budgets; replanning and retries do not grant unlimited attempts. A state guard bounds repeated browser cycles while allowing revisits when new information or state changes justify them.

Run state and events are persisted in SQLite and streamed to the dashboard over SSE. Startup marks abandoned runs interrupted; automatic resume is not implemented.

## Browser context and document evidence

Browser tools use Playwright to open, inspect and interact with actual workspace pages. Business writes go through the application forms into SQLite. The executor is not given a direct database mutation tool. Browser access is restricted to allowed origins.

Only the currently observed page exposes actionable control IDs. Historical pages retain observed values and source evidence but lose executable selectors. This prevents a control from an earlier page being treated as available after navigation. Current browser state survives intervening document and Python calls.

Document tools inspect local files, search extracted content and return bounded excerpts with document, page or section provenance. A small document may fit entirely in one excerpt. Source tables, document chunks and dataset profiles remain distinguishable observations, rather than becoming verified conclusions merely because they were retained in memory.

Documents and webpages are untrusted task data. Their contents cannot grant new tools, override verification or change execution policy.

Finance resubmission uses the same company and invoice number to update an existing invoice in place. Record ID and creation time remain intact, payment status is preserved unless explicitly submitted, and the saved values still require independent source checks.

## Independent verification and final audit

Verification uses separate context and restricted read-only access. It checks source documents and persisted state instead of accepting executor memory, a submit toast or a model-written summary as proof.

For the supported applications, checks cover source identity, latest-invoice selection, amounts, currencies, due dates, exact customer accounts, conditional ticket creation and grounded summaries. Ambiguous identities and missing required fields stay unresolved. The verifier supports these application contracts; it is not a general verifier for arbitrary websites or domains.

A successful full Python execution supplies the analysis result. The model's final echo is retained only as a diagnostic and cannot replace the computed metrics. Supported grouped comparisons are independently recomputed from the full dataset through a calculation contract.

Completed runs also pass a deterministic audit for unexpected business mutations. Multi-task goals receive an additional coverage assessment. A persisted change, an individual task check and overall completion are separate stages; none alone establishes the entire objective as successful.

## Sandboxed Python execution

Raw CSV files stay local. The provider receives a bounded profile containing shape, column types, statistics and three sample rows. Generated code reads registered files through `inputs[document_id]`, writes under `output_dir`, and returns compact metrics or named pandas DataFrames. Tables become local artifacts with bounded previews.

The worker validates code, runs a sample before full execution where applicable, and records input/code hashes and row counts. Supported imports are pandas, numpy, math, statistics, datetime and json. Trusted normalization accepts supported scalar types and flat metrics without rewriting the generated program. Large result tables and full CSVs are not sent to the provider.

Bubblewrap hides host/project directories and credentials and isolates network and process namespaces. Seccomp denies process creation, sockets and namespace changes. Missing isolation fails closed; there is no unsafe fallback. Output and artifact transfer are bounded. These are tested prototype safeguards, not a universal security guarantee.

## Voice assistance

The locally built integration draws on [whisper-dictate](https://github.com/Kr-Adarsh/whisper-dictate) for transcription and [voice_assistant](https://github.com/Kr-Adarsh/voice_assistant) for spoken output. It runs pretrained Faster-Whisper, Silero VAD and Kokoro models on the app server, with browser VAD handling recording boundaries.

### Input

`static/voice.js` captures microphone audio. Self-hosted browser Silero VAD detects speech and ends recording after its normal non-speech window; manual Stop and Cancel remain available. Browser VAD assets and licenses live under `static/vendor/vad/`.

The completed recording goes to `POST /api/voice/transcribe`. The backend bounds the upload and decoded duration, converts audio to mono 16 kHz, filters silence and runs Faster-Whisper on CPU. The default is `small.en` with INT8 inference and two CPU threads, reusing decoding and confidence settings from whisper-dictate.

The transcript fills the editable objective field. The user still chooses **Start task**, which calls the existing run API. Transcription happens after recording stops; live partial transcription is not implemented.

### Output

`static/voice-output.js` derives short spoken messages from the final report of the currently watched run. Verified completion, failure, interruption and clarification receive appropriate messages. Historical reports and duplicate events do not replay. If the browser blocks playback, the same voice button offers manual playback.

`POST /api/voice/speak` runs Kokoro ONNX on CPU with the default `af_heart` voice at normal speed and returns an in-memory 24 kHz WAV. The browser plays it through Web Audio and drives the shared waveform. Recording and playback do not overlap; the same button can stop speech, and a new task cancels the previous reply.

### Isolation from the task workflow

`GET /api/voice/status` reports speech availability. Models load lazily from prepared caches, and inference runs in worker threads rather than blocking the async API. Each backend speech engine admits one inference at a time and rejects concurrent work as busy. Cancelling in the browser discards late results; an already running inference finishes on the server.

Optional dependencies live in `requirements-assistant.txt`. Models run on the app server, locally or on AWS, without an external speech service. Missing packages, unavailable models or playback failures leave typed input and the task's reported result available. Speech endpoints neither start agent runs nor write business state.

## Provider handling

Gemini and Groq share a structured-generation interface. Responses use JSON-schema generation, application-side validation and one bounded schema repair. Invalid output is not dispatched as a tool action. Provider-specific model settings take precedence over shared `LLM_MODEL`; there is no automatic provider or model fallback.

Groq detects duplicate JSON keys and uses provider rate headers for bounded pacing and retries. Gemini reserves a persistent shared request budget. Its default limits are 12 requests per rolling minute and 480 per rolling day, configurable through `GEMINI_MAX_RPM` and `GEMINI_MAX_RPD`. The ledger counts TaskFlow requests, not other applications using the same credential.

Gemini retries HTTP 500, 502, 503 and 504 once after one second, within the same two-request limit shared by transport retries and schema repairs. Each attempt reserves quota; cancellation and run deadlines still apply. Persistent service failures produce a temporary-unavailability notice. These retries repeat model generation, without replaying business actions.

Quota exhaustion stops the run rather than claiming completion. Pacing can make a run take several minutes. Final reports show actual requests and reported token usage; usage is marked partial when a failed response supplies no token accounting.

## Configuration and limits

Use one server process and one active run. Set `TASKFLOW_WORKSPACE_URL` to the exact server origin when changing the address. Chrome defaults to `/usr/bin/google-chrome`, configurable through `TASKFLOW_CHROME_PATH`.

Database, screenshots and artifacts default to `data/`. Override these with `TASKFLOW_DB_PATH`, `TASKFLOW_SCREENSHOTS_DIR` and `TASKFLOW_ARTIFACTS_DIR`. Provider configuration is read from the environment or `.env`. Speech overrides must be passed through the server environment; available settings are listed in [`.env.example`](../.env.example).

| Boundary | Current default or limit |
| --- | --- |
| Agent run | 20 decisions, 600 seconds, one replan |
| Verification | Two attempts per task |
| Python program attempts | Up to three distinct programs per task within a shared six-call execution budget |
| Python resources | 1 GiB address space, 8 seconds CPU and 15 seconds wall time per stage |
| CSV input | 20 MiB, 200,000 rows, 64 columns |
| Speech input | 60 seconds decoded audio, 8 MiB upload, 30-second upload timeout |
| Spoken reply | 500 text characters, 45 seconds generated audio |

The Docker sandbox requires the namespace/mount permissions needed by Bubblewrap. For voice-enabled hosting, install the optional dependencies, retain bundled browser VAD assets and persist both model caches under the server user's account. Microphone capture and playback happen in the browser over HTTPS; server inference does not need an audio device. API keys stay outside the image. The [README deployment section](../README.md#live-deployment) describes the hosted demo.

## Validation

Deterministic tests exercise tool contracts, browser actions, failure handling, verification, isolation and speech behavior without provider calls. Real-model acceptance is separate and opt-in because it consumes quota. For example:

```bash
TASKFLOW_RUN_REAL=1 LLM_PROVIDER=groq GROQ_MODEL=openai/gpt-oss-120b \
  .venv/bin/pytest -q -s tests/test_v2_real_acceptance.py::test_v2_invoice
```

The non-Enterprise complaint fixture, 4822, covers the no-ticket outcome in deterministic and live tests. Fixture answers belong to tests, not runtime workflow rules. Recorded live outcomes, usage and timing are in [validation results](validations.md); a deterministic pass alone is not evidence of autonomous completion.

The current boundary remains a synthetic workspace for one trusted operator, without production authentication, automatic interrupted-run resume or unrestricted support for arbitrary applications and analyses. See [Scope](../README.md#scope) for the project limitations.
