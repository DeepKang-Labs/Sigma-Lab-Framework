# SIGMA Live — v0.8 (development integration)

SIGMA Live is an optional loopback companion to SIGMA Local Assistant. It shares the running llama.cpp endpoint, not the existing agent's state database or its action authority. No public live broadcast is enabled by this change.

## Architecture / local setup

| Service | Default port | Responsibility |
|---|---:|---|
| SIGMA Local Assistant | 18760 | Existing Gradio conversation and diagnostics |
| llama.cpp | 18081 | Existing Qwen GGUF inference |
| Pocket TTS | 18761 | Local voice |
| SIGMA Live | 18762 | Voice, text, continuous listening, Orbital scene, optional local document retrieval |

Run Qwen and Pocket TTS as before. Use the existing SIGMA Live installation root containing the local session and ASR environment.

```powershell
.\scripts\launch_sigma_live.ps1 -Root "H:\DeepKang-Labs\SIGMA-Live"
```

If Qwen is running using a separate session directory, add `-Session <directory containing local-api-key.txt>` and the matching `-LlmPort`.
The launcher does not start or duplicate inference. It neither changes the current Git working tree nor edits agent configuration. Keep the helper server bound to 127.0.0.1. Open http://127.0.0.1:18762 or the optional link in the existing local assistant.
If PowerShell script execution is restricted, use Python directly:

```powershell
& "H:\DeepKang-Labs\SIGMA-Live\asr-venv\Scripts\python.exe" -B ".\scripts\run_sigma_live.py" --root "H:\DeepKang-Labs\SIGMA-Live"
```

## Implemented

- v0.1–0.5: local streaming chat, Pocket TTS voice selection, Orbit / Orbital visual with voice amplitude, prosody, and optional rhetorical emphasis. Rhetorical emphasis does not establish truth.
- v0.6–0.7: multilingual CPU Whisper base, bounded manual capture and continuous listening with pause detection; automatic response opt-in and gated during playback. Music/singing transcription is experimental.
- v0.8: readable full-response dialog, copy, responsive message layout, increased token budgets (220/350/500), upstream `finish_reason` surfaced, manual continuation as another turn, partial status/export marker when token cap reached. Longer replies may cost additional time on CPU/GPU.
- v0.8: opt-in lexical retrieval over explicitly imported UTF-8 text/Markdown files (512 KB each; at most 100 documents). Local SQLite database under `<root>/memory/sigma_live.sqlite3`, SHA-256 of decoded UTF-8 text, removable sources, bounded excerpt payload (up to 420 text characters plus labels). Search is lexical, not semantic or proof validating. Imported text is untrusted data. No archive, PDF, private Git or conversation bulk ingestion; no automatic ingestion of chat history.

## Evidence and limits

User PC reports: Qwen 35B initially took 70.96 s (719 input tokens, 69 generated); the second UI request took 46.78 s; compact direct API trials took 8.02/7.78 s. Pocket TTS generated 7.84 s of speech in 3.03 s (7.52 s total CLI initial load). Whisper transcribed a 24.96 s French video excerpt in 6.09 s, with recognition errors. These measurements are observations, not performance guarantees. The current snapshot is qualified against simulated services, not yet validated end-to-end on Windows; continuous listening needs a live user trial. No evidence of external causality follows from these technical experiments.

## Verification

Run `python tests/test_sigma_live.py` (stdlib, synthetic fixtures, loopback only).
Confirm on Windows: read long response in full in narrow view, continuation after length limit, upload a non-sensitive test .md, verify document retrieval and removal, verify auto response and audio interruption. Never paste secrets into the UI or import an unreviewed archive.

## Next milestones

1. Windows validation of v0.8 and continuous turn-taking, latency and resource use.
2. Curated conversational/documentary memory: local ingestion of selected project material, source manifests, multilingual retrieval, scoring and benchmark. Distinguish hypotheses from verified evidence.
3. Explicit provider switching (Qwen / optional OpenAI API), common memory with separate authorization and cost limits; external sending requires opt-in.
4. Moderated live debate simulation, interruption/echo tests, then OBS/TikTok integration with disclosure of synthetic voice.
5. Existing Local Assistant/runtime agents: evaluate shared governed memory adapters, keep action authority bounded. This branch adds a launcher and access link; no agent autonomy or shared action state is enabled.

No private user data, local model weights, API keys, voice recordings or raw transcripts are included in Git.
