# MekongPCS — AI Media Engineering Showcase

An engineering portfolio for a human-directed, AI-assisted media production system. The broader project combines LLM-based research and scripting, specialized review agents, speech-to-text alignment, computer vision, motion graphics, deterministic QA checks, and repeatable rendering workflows.

This repository publishes selected technical components—not the channel's private content, business strategy, scripts or full automation system.

## System architecture

```mermaid
flowchart LR
    A[Research and sourcing] --> B[LLM-assisted script]
    B --> C[Human review]
    C --> D[Recording and assets]
    D --> E[Transcription and alignment]
    E --> F[Motion and render]
    F --> G{Review and QA}
    G -->|Revise| F
    G -->|Approved| H[Release]
    I[Durable workflow ledger] --- C
    I --- G
```

The full pipeline uses stage-specific contracts, human review, and specialized AI reviewers. Deterministic checks complement model-based feedback instead of relying on an LLM to be the sole judge of quality.

## Public technical components

| Module | Purpose |
| --- | --- |
| [Depth estimation](scripts/depth_map.py) | Monocular relative-depth inference using Depth Anything V2 Small through ONNX Runtime, with image preprocessing, robust percentile normalization, alpha-aware boundary filling and temporal smoothing for 2.5D motion. |
| [Scene-cut checks](scripts/scene_cuts.py) | FFmpeg-based scene detection and interval checks to catch unintended short visual flashes. |
| [Durable workflow ledger](scripts/durable_ledger.py) | Append-only JSONL events, deterministic deduplication, legacy reconciliation, timestamp ordering and fail-closed handling of malformed records. |

### Design goals

- **Multi-agent orchestration:** separate research, creative production, and review responsibilities; preserve human approval of key decisions.
- **Multimodal AI:** combine language-model workflows with speech recognition, computer vision, and local model inference.
- **Reliable automation:** use reproducible artifacts, explicit state, quality gates, and offline regression tests.
- **Privacy-conscious development:** publish only general-purpose technical components and synthetic fixtures.

## Run the included examples and tests

Python 3.10+ is recommended. Install dependencies into a virtual environment:

```sh
python -m pip install -r requirements.txt
python scripts/test_durable_ledger.py
python scripts/test_depth_map.py
```

No API key, channel login, private footage, or model weights are required for the offline math and ledger tests. The optional model test runs only if the model is cached. FFmpeg and FFprobe are required for video-based operations.

For depth estimation on your own image:

```sh
python scripts/depth_map.py input.png output.png
```

This optional command downloads the third-party ONNX model if it is not present; you can use `DEPTH_MODEL` to specify a local model file. Use assets you have permission to process.

**Verification:** the four ledger tests and three offline depth math checks passed on the curated source. The model-inference test was skipped because model weights were not cached; scene-cut code was syntax-checked, not tested against real footage.

## Scope

This is a technical showcase, not a turnkey video-production product. The full editorial workflow, agent prompts, channel analytics, credentials, private configurations, source footage and unpublished creative assets remain private. The included depth utility has a generalized module description; the underlying processing implementation is retained from the original project.

**Technical areas:** LLM agents · multimodal AI · computer vision · ONNX Runtime · Python · FFmpeg · workflow orchestration · quality assurance · reproducible automation.
