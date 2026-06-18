# clinical-scribe

> Event-driven AI copilot for clinical encounters. **3rd-Party
> Observer**: listens passively to a doctor–patient conversation,
> runs AI-based speaker diarization, holds multi-tier context, and
> emits real-time role-aware insights for the practitioner via a
> pub/sub pipeline backed by **PydanticAI + Gemini**.

This is a POC built on the architecture described in
[docs/architecture.md](#architecture) — modeled on the
"3rd-Party Observer" event-driven copilot pattern.

The pipeline now includes two new workers that make the live-mic
flow practical:

* **Semantic Gatekeeper** (`src/workers/gatekeeper_worker.py`) — buffers
  low-value transcript utterances locally and only fires the extractor
  when a segment crosses a length or clinical-keyword threshold. Zero
  API cost on filler.
* **Incremental LLM Extractor** (`src/workers/extraction_worker.py`) —
  maps each gatekeeper release into a partial JSON payload
  (`chief_complaint`, `symptoms`, `diagnosis`, …) that the UI
  auto-fills into the Outpatient Examination Form in real time.

```
 audio (WebSocket)
     │
     ▼
 ┌─────────────────────────────────────────────────────────────────┐
 │  FastAPI ingress  →  audio_stream.*  →  STT worker              │
 │                                       (mock | Deepgram Nova-3)  │
 │                                              │                  │
 │                                              ▼                  │
 │                                       transcript.*               │
 │                                              │                  │
 │                ┌─────────────────────────────┼─────────────┐    │
 │                ▼                             ▼             ▼    │
 │         context worker           gatekeeper → extractor        │
 │         (3-tier memory)           worker       worker          │
 │                │                  │  │           │             │
 │                │                  ▼  ▼           ▼             │
 │                │          trigger_llm_      form_update.*       │
 │                │          extraction.*      (auto-fill UI)      │
 │                ▼                             │             ▼    │
 │            memory store                insight.*   memory store  │
 │                              (PydanticAI+Gemini copilot)        │
 └─────────────────────────────────────────────────────────────────┘
                                              │
                                              ▼
                                    insights (WebSocket)
```

---

## 3rd-Party Observer · speaker diarization

The scribe is a **passive observer**, not a participant. The live agent
is the **practitioner** (the doctor with the UI); the AI co-works with
them. Audio typically comes in as a single mixed stream from an
ambient mic or a recorded call, so the pipeline needs **AI-based
speaker diarization** to attribute every utterance.

**Wire model.** Every transcript segment carries two speaker fields:

* `speaker` — the raw label returned by the STT engine
  (`SPEAKER_00`, `SPEAKER_01`, … from Deepgram / AssemblyAI; or
  `agent_01` / `patient_01` from a channel-separated PBX).
* `speaker_role` — the semantic role, decided by `RoleMapper`
  (`practitioner` | `patient` | `other`).

`MockRoleMapper` (in `src/diarization/mock_mapper.py`) does two things
in order:

1. **Per-session override** — the practitioner clicks "I am SPEAKER_00"
   in the UI (or it's inferred from "Hello, I'm Dr. X" in production);
   that label becomes `practitioner`, every other label becomes
   `patient`. The override is set via
   `POST /api/v1/test/set-speaker` (or the `I am speaker N` control
   in the UI).
2. **Heuristic fallback** — labels containing `doctor` / `dr` /
   `nurse` / `practitioner` map to `practitioner`; `patient` /
   `customer` / `client` map to `patient`; everything else is
   `other`.

The copilot tailors insights by role:

| Speaker role | Copilot behaviour |
|---|---|
| `practitioner` | `suggested_response` (verify decision, surface guideline) or `summary` |
| `patient` | `suggested_question` for the practitioner or `action_item` (lab, exam, follow-up) |
| `other` | `summary` with any context that may matter |

For production, swap in `DeepgramRoleMapper` (or equivalent) that
combines Deepgram's built-in `diarize=true` output with a one-tap
"you're speaker N" UI gesture from the practitioner.

---



```bash
# 1. install
uv sync --all-groups --extra redis

# 2. configure
cp .env.example .env
# set GEMINI_API_KEY in .env
# set STT_DEEPGRAM_API_KEY in .env (only needed when STT_BACKEND=deepgram)

# 3a. run with the mock STT (no API keys needed; scripted doctor-patient dialogue)
STT_BACKEND=mock uv run clinical-scribe
# → http://localhost:8000   (OpenAPI at /docs)

# 3b. run with real Deepgram STT (live mic + Vietnamese / English)
STT_BACKEND=deepgram uv run clinical-scribe
# open http://localhost:8000/ui/ → click 🎙 Start Listening → speak

# 4. in another shell, push a fake audio stream (mock backend only)
uv run python -m src.scripts.push_audio \
    --session-id demo-001 --turns 8 --chunks-per-turn 2

# 5. tail the insights the copilot produces
uv run python -m src.scripts.tail_insights --session-id demo-001

# or open the operator console
open http://localhost:8000/ui/
```

You should see a stream of `TranscriptSegment` panels (live captions) and
`CopilotInsight` panels (action items like *"Initiate Acute Chest Pain
Workup"*) flowing through. With `STT_BACKEND=deepgram`, the **🎙 Start
Listening** button in the UI captures your microphone in real time;
transcripts stream into the live feed and clinically meaningful
sentences auto-fill the **Outpatient Examination Form** panel on the
right.

---

## What's in the box

| Component | Where | Purpose |
|-----------|-------|---------|
| Audio ingress | `src/api/v1/ingress.py` | WebSocket `/sessions/{id}/audio`, validates `AudioChunk`, publishes to `audio_stream.{id}`. |
| Insights egress | `src/api/v1/egress.py` | WebSocket `/sessions/{id}/insights`, fans in `transcript.{id}` + `insight.{id}` + `form_update.{id}` and ships them to the dashboard as one merged stream. |
| Pub/sub broker | `src/pubsub/` | `MessageBroker` protocol with `MemoryBroker` (POC default) and `RedisBroker` (scale-out). Topics: `audio_stream.*`, `transcript.*`, `insight.*`, `form_update.*`, `trigger_llm_extraction.*`, `context.summarize.*`. |
| Multi-tier memory | `src/memory/` | Tier 1 ring buffer of recent turns; Tier 2 Gemini-generated rolling summaries (fired every N turns); Tier 3 static knowledge base. |
| STT service | `src/transcription/` | `SttService` protocol with `MockSttService` (canned clinical dialogue, paced), `NoopSttService` (load tests), and **`DeepgramSttService`** (real streaming STT against Deepgram Nova-3 with diarization + adaptive VAD). |
| Gemini copilot | `src/agents/copilot.py` | PydanticAI `Agent` with structured `CopilotAgentOutput` → `CopilotInsight` (summary / action item / coding hint / sentiment alert). |
| Gemini summarizer | `src/agents/summarizer.py` | PydanticAI `Agent` with structured `SummaryAgentOutput` → `MidTermSummary`. |
| Gemini extractor | `src/agents/extractor.py` | PydanticAI `Agent` with structured `ExtractionAgentOutput` → `FormUpdate`. Receives a gatekeeper release, returns a partial JSON to auto-fill the Outpatient Examination Form. |
| Semantic gatekeeper | `src/workers/gatekeeper_worker.py` | Per-session buffer that holds low-value utterances (length < 4 words, no clinical keyword) and only releases to the extractor on a meaningful utterance. Zero LLM cost on filler. |
| Live-mic UI | `src/static/index.html` + `src/static/audio-worklet.js` | Operator console + Outpatient Examination Form panel. `🎙 Start Listening` captures the browser mic via `AudioWorklet` (downsamples to 16 kHz PCM16), streams it to the ingress WebSocket, listens on the egress for `form_update.*`, and patches the form fields in real time. |
| Workers | `src/workers/` | `SttWorker` (per session), `ContextWorker`, `CopilotWorker`, `SummarizationWorker`, **`GatekeeperWorker`**, **`ExtractionWorker`**. All driven by the broker. |
| Worker manager | `src/workers/manager.py` | Owns worker lifecycles. Started by the FastAPI lifespan. |
| Mock audio source | `src/scripts/push_audio.py` | CLI that streams a fake doctor–patient encounter to the ingress. |
| Insight tail | `src/scripts/tail_insights.py` | CLI that subscribes to the egress and pretty-prints the insights. |

---

## Architecture

The pipeline is a directed acyclic graph of topics. Each worker is a
narrow, stateless process that subscribes to one or more topics and
publishes to others. The broker decouples them.

| Topic | Publisher | Subscribers |
|-------|-----------|-------------|
| `audio_stream.{session_id}` | ingress | per-session `SttWorker` |
| `transcript.{session_id}` | `SttWorker` | `ContextWorker`, `CopilotWorker`, `GatekeeperWorker`, dashboard |
| `trigger_llm_extraction.{session_id}` | `GatekeeperWorker` | `ExtractionWorker` |
| `form_update.{session_id}` | `ExtractionWorker` | dashboard |
| `insight.{session_id}` | `CopilotWorker` | dashboard |
| `context.summarize.{session_id}` | `ContextWorker` (control) | `SummarizationWorker` |

**Why pub/sub?** A 2-second Gemini call must never block the STT
pipeline. With pub/sub, the slowest worker can fall behind without
starving the faster ones. The in-process `MemoryBroker` keeps the POC
self-contained; flip `PUBSUB_BACKEND=redis` to scale workers across
processes.

### Multi-tier memory

* **Short-term (Tier 1).** Ring buffer of the last 10 turns, kept in
  `MemoryStore._short`. Every final transcript segment lands here.
* **Mid-term (Tier 2).** After every N turns (config:
  `MEMORY_SUMMARIZE_EVERY_N_TURNS`, default 8) the `ContextWorker`
  fires a `context.summarize.*` control message. The
  `SummarizationWorker` reads the short-term window, calls Gemini, and
  writes a `MidTermSummary` back to memory.
* **Long-term (Tier 3).** Static protocol / coding knowledge base, used
  as context for the copilot. Replace with a vector DB at production
  scale.

### Speaker separation

The design doc recommends **physical channel separation** rather than
AI diarization. The `AudioChunk` schema therefore carries a `speaker`
field (`"agent"` or `"patient"`) that the source (PBX, dual-mono
capture, browser) is expected to stamp. The copilot agent can then
distinguish doctor vs. patient turns in its prompts.

When using the live mic (single ambient channel), the browser tags
every chunk as `"MIC"`. If the STT backend is `Deepgram` with
`diarize=true`, Deepgram returns per-word `speaker: int` labels which
`DeepgramSttService` maps to the `SPEAKER_NN` form. The `RoleMapper`
then resolves those to `practitioner` / `patient` / `other` exactly
the same way it does for any other STT.

### Live-mic flow

```
  Browser mic ─► AudioWorklet (downsample → 16 kHz PCM16)
                      └─► WebSocket /sessions/{id}/audio
                              └─► audio_stream.* ─► SttWorker
                                                     └─► transcript.*
                                                            ├─► CopilotWorker   → insight.*
                                                            └─► GatekeeperWorker
                                                                   └─► trigger_llm_extraction.*
                                                                          └─► ExtractionWorker
                                                                                 └─► form_update.*
                                                                                        └─► WebSocket /sessions/{id}/insights
                                                                                               └─► Auto-fill the Outpatient Examination Form
```

The Gatekeeper holds short non-clinical utterances (length < 4 words,
no clinical keyword) and only flushes the buffer to the extractor on
a meaningful sentence, so filler ("yes, doctor", "uh huh") never hits
the LLM. The extractor is prompt-engineered to return *only the keys*
it can confidently fill from the snippet, so the UI's incremental
auto-fill never overwrites fields the doctor already typed.

### Race-free startup

Workers and egress subscriptions are registered on the broker from
inside their `run()` coroutine. A caller that publishes immediately
after starting a worker can lose the first message because the
subscription doesn't exist yet. Every `Worker` exposes
`await worker.wait_ready()` and every `Subscription` exposes
`await sub.ready.wait()` for callers that need that guarantee.

---

## HTTP / WebSocket API

| Method | Path | Description |
|--------|------|-------------|
| `GET`  | `/` | Redirects to `/ui/`. |
| `GET`  | `/ui/` | Operator console (single-page dashboard with Live Mode and Outpatient Examination Form panels). |
| `GET`  | `/ui/audio-worklet.js` | AudioWorklet processor loaded by the live-mic flow. |
| `GET`  | `/docs` | OpenAPI / Swagger UI. |
| `GET`  | `/api/v1/health` | Liveness. |
| `GET`  | `/api/v1/status` | Component snapshot: broker, STT, memory, workers, Gemini. |
| `GET`  | `/api/v1/sessions` | Session ids currently in memory. |
| `GET`  | `/api/v1/sessions/{id}/memory` | Snapshot of all three memory tiers. |
| `DELETE` | `/api/v1/sessions/{id}/memory` | Clear memory for a session. |
| `POST` | `/api/v1/test/push` | Inject mock audio into the pipeline (used by the UI). |
| `POST` | `/api/v1/test/clear-memory` | Same as `DELETE /memory` but POST for ergonomic UI use. |
| `POST` | `/api/v1/test/set-speaker` | Tell the role mapper which raw label belongs to the practitioner. |
| `WS`   | `/api/v1/sessions/{id}/audio` | Ingress. Send `AudioChunk` JSON. Receive `AudioAck` per chunk. |
| `WS`   | `/api/v1/sessions/{id}/insights` | Egress. Receive `{stream, payload}` JSON for each `TranscriptSegment`, `CopilotInsight`, **and `FormUpdate`** — the UI auto-fills the Outpatient Examination Form from the last stream. |

OpenAPI docs at `/docs`, JSON schema at `/openapi.json`.

### Wire format

**Ingress → server** (one `AudioChunk` per WebSocket text frame):

```json
{
  "session_id": "demo-001",
  "speaker": "agent",
  "seq": 1,
  "audio_b64": "<base64 PCM bytes>",
  "sample_rate": 16000,
  "is_final": true
}
```

**Server → dashboard** (one `{stream, payload}` per WebSocket text frame):

```json
{
  "stream": "insight",
  "payload": {
    "session_id": "demo-001",
    "type": "action_item",
    "urgency": "high",
    "title": "Initiate acute chest pain workup",
    "body": "Order ECG, troponin, BMP, CBC. Consider aspirin 162-325 mg PO.",
    "rationale": "Patient reports pressure-like chest pain that worsens with ambulation.",
    "source": {"session_id": "demo-001", "speaker": "patient", "start_ms": 0, "end_ms": 4000},
    "produced_at": "2026-06-17T02:55:29.906Z"
  }
}
```

For incremental extraction the dashboard also receives `form_update`
events:

```json
{
  "stream": "form_update",
  "payload": {
    "session_id": "demo-001",
    "fields": {
      "chief_complaint": "chest pain for three days",
      "symptoms": ["pressure-like pain", "shortness of breath"]
    },
    "source_text": "...for the last three days, I've had a sharp pain in my left chest...",
    "produced_at": "2026-06-17T02:56:01.123Z"
  }
}
```

The UI merges each `fields` entry into the Outpatient Examination Form
(chief complaint, symptoms, medical history, clinical findings,
diagnosis, lab/test orders, prescriptions), with a brief blue flash
on every patched field so the doctor can see what just changed.

---

## Configuration

All settings live in `src/config/*.py` and are read from environment
variables (or a local `.env` file). See `.env.example` for the full
list.

| Var | Default | Notes |
|-----|---------|-------|
| `APP_HOST` / `APP_PORT` | `0.0.0.0` / `8000` | API bind. |
| `GEMINI_API_KEY` | — | Required for copilot, summarizer, and extractor agents. |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Used by all three Gemini agents. |
| `PUBSUB_BACKEND` | `memory` | `memory` or `redis`. |
| `PUBSUB_REDIS_URL` | `redis://localhost:6379/0` | Only used when `redis`. |
| `MEMORY_SHORT_TERM_TURNS` | `10` | Tier 1 capacity. |
| `MEMORY_SUMMARIZE_EVERY_N_TURNS` | `8` | Tier 2 trigger. |
| `STT_BACKEND` | `mock` | `mock`, `noop`, or `deepgram`. |
| `STT_CHUNK_DURATION_MS` | `600` | Mock pacing. |
| `STT_DEEPGRAM_API_KEY` | — | Required when `STT_BACKEND=deepgram`. |
| `STT_DEEPGRAM_MODEL` | `nova-3` | `nova-2`, `nova-2-medical`, `nova-3`, … |
| `STT_DEEPGRAM_LANGUAGE` | `en` | e.g. `vi`, `en-US`. |
| `STT_DEEPGRAM_SAMPLE_RATE` | `16000` | Hz. |
| `STT_DEEPGRAM_ENCODING` | `linear16` | `linear16` only (validated). |
| `STT_DEEPGRAM_INTERIM` | `true` | Yield partial transcripts. |
| `STT_DEEPGRAM_UTTERANCE_END_MS` | `1000` | Adaptive VAD silence threshold (Deepgram fires `is_final=true` after this much silence). |
| `STT_DEEPGRAM_KEYWORDS` | — | Comma-separated clinical keyterms; emitted as `keyterm=KW` (Nova-3) or `keywords=KW:2` (Nova-2/1). |
| `GATEKEEPER_MIN_WORDS` | `4` | Segments with fewer words are buffered. |
| `GATEKEEPER_MAX_BUFFER_MS` | `8000` | Force a flush if the buffer has been held this long. |
| `GATEKEEPER_KEYWORDS` | (long list) | Comma-separated substring list — English + Vietnamese clinical terms by default. |

---

## Tests

```bash
uv run pytest -q        # all tests, runs in <2s
uv run pytest -v        # verbose
```

The pipeline test (`tests/test_pipeline.py`) monkey-patches
`src.agents.build_copilot_agent` so it doesn't hit Gemini. The
Deepgram unit + integration tests (`tests/test_stt_deepgram_*.py`)
monkey-patch `AsyncDeepgramClient` so they never make a network call
either — they exercise the protocol-marshalling and end-to-end wiring
through the real broker and `SttWorker`.

---

## Docker (scale-out)

The default POC runs in one process with the in-memory broker. To run
the workers out-of-process with Redis, use the included compose file:

```bash
export GEMINI_API_KEY=...
docker compose up --build
```

This brings up Redis and the API, with `PUBSUB_BACKEND=redis`. Workers
can be split into separate processes by overriding the `command` to
`uv run clinical-scribe-worker` (stub included for the architecture;
not implemented in the POC).

---

## What's intentionally out of scope (POC)

* Real speaker diarization on a single-channel mic — the live mic tags
  every chunk as `"MIC"`. Deepgram's per-word diarization can
  attribute utterances when the audio carries two distinct voices,
  but a noisy single-mic room is not a reliable diarization source.
* Rule 3 of the gatekeeper (local quantized BERT for semantic-
  completeness scoring) — the two-rule filter (length + clinical
  keyword) is sufficient for the demo.
* Long-term RAG — the static `LongTermFact` list stands in for a
  vector DB; replace `MemoryStore._long` with a Pinecone/Milvus
  client.
* Auth / TLS — the API is open. Add OAuth2 + a reverse proxy before
  any non-local deployment.
* Durable storage — `MemoryStore` is in-process. The Redis broker is
  the natural place to back the three memory tiers.
* Production frontend — the bundled `src/static/index.html` is a
  single-page operator console with the live-mic + form panel. A real
  React/Next.js UI is a separate workstream.
