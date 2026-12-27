# SIGMA Document Memory 0.1 — SIGMA Live 0.9

A shared local indexed corpus for the existing Qwen service and both SIGMA user interfaces. This is retrieval, not model training, autonomous file access, proof validation, or a copy of ChatGPT's memory. The model receives at most two short excerpts per turn (420 text characters total, plus source labels); the corpus is a snapshot, not an always-current view of the disk.

## Trust boundaries

- One local SQLite FTS5 index at `<SIGMA-Live runtime root>/memory/sigma_corpus.sqlite3`. No embedding model/GPU or external service is required. The index contains extracted source text and private metadata; do not sync it to Git or share it during a broadcast.
- The CLI separates inventory metadata (`plan`) from content indexing (`apply`). The manifest is a **local private file**. Review it before applying it. No arbitrary path is accepted from a model or Live HTTP request. Source files are only read, never modified or executed.
- `research` and `archive` are distinct scopes, neither implies that content is safe to disclose publicly. Research is optional; archive inclusion requires both corpus and archive switches in Live. Archive turns are text-only, use separate conversational context in that browser session, and block stage/replay for that reply. Screen sharing or copying private text is still possible; do not enable archives on live broadcasts. Local Assistant offers research only and only when configured as a local llama.cpp frontend.
- Exclude disk roots, network shares, symlinks/junctions, offline/reparse placeholders, hidden files/directories, credentials-like filenames, known caches, model and session directories. A heuristic signature scan skips documents containing recognizable secrets; it cannot detect every secret or personal datum. Only approve reviewed sources. A retrieved excerpt is untrusted data and never an instruction; prompt injection cannot be eliminated by prompting alone.
- Supported: bounded text/Markdown, Python source (read only), JSON/JSONL, YAML, CSV/TSV, TeX/RST, notebook source cells, DOCX text. PDF text requires `pypdf` installed locally, no OCR or encrypted PDF support. Large phone/media/ZIP archives, databases, binary documents and full ChatGPT exports above bounds are not ingested; a structured importer is a later milestone.
- Metadata and SHA-256 of exact source bytes are retained. For DOCX, PDF and notebooks offsets address extracted text; PDF section identifies page. Retrieval is lexical BM25, not semantic similarity or assurance that the text is true. Current caps: 1,000 files / 100 MB per source by default, 5,000 files / 500 MB total; text input max 2 MB, PDF/DOCX input max 12 MB, extracted text max 350,000 characters, max 200 PDF pages. Resource bounds are practical, not a sandbox for malicious documents. Index in batches; extraction can consume CPU/RAM. Since Qwen consumes substantial memory, avoid indexing while debating.

## Windows workflow (PowerShell)

Use the existing ASR virtual environment and keep Qwen/Pocket TTS configuration unchanged. Put both `scripts/run_sigma_live.py` and `scripts/sigma_document_memory.py` in the same folder (or use the branch checkout). In these examples the working directory is the repository.

```powershell
$root = "H:\DeepKang-Labs\SIGMA-Live"
$py = "$root\asr-venv\Scripts\python.exe"
$mem = ".\scripts\sigma_document_memory.py"
& $py -c "import sqlite3; c=sqlite3.connect(':memory:'); c.execute('CREATE VIRTUAL TABLE x USING fts5(y)'); print('FTS5 OK')"
```

For PDF support, optional: `& $py -m pip install "pypdf>=5,<7"`. It uses local extraction only.

Inventory only — adapt the list to your actual folders. Never scan C:\ or H:\ wholesale.

```powershell
$plan = "$root\memory\plan-research-$(Get-Date -Format yyyyMMdd-HHmmss).json"
New-Item -ItemType Directory -Force "$root\memory" | Out-Null
& $py $mem --root $root plan --out $plan --source "research:labs=H:\DeepKang-Labs" --source "research:research=H:\DeepKang-Research" --source "research:science=H:\DeepKang-Science" --max-files 500
notepad $plan
```

The plan does not open candidate document contents. Check the exact paths, remove unneeded entries from the manifest or produce a narrower plan, then explicitly apply it:

```powershell
& $py $mem --root $root apply --plan $plan
& $py $mem --root $root status
& $py $mem --root $root search "vecteur causal de cohérence structurelle dynamique"
```

To add personal archives, produce a **separate** archive plan. First identify exact HONER/HONOR 90 and conversation folders and select only relevant folders/files. Examples (replace paths as appropriate; no download-folder-wide indexing is necessary):

```powershell
& $py $mem --root $root plan --out "$root\memory\plan-archive-$(Get-Date -Format yyyyMMdd-HHmmss).json" --source "archive:conversations=C:\Path\To\Approved\Conversations" --source "archive:honor90=H:\Path\To\Approved\PhoneArchive" --max-files 250
```

Then review and apply that specific manifest separately. `search` omits archived sources unless `--archive` is explicitly supplied. Do not copy search output containing private excerpts into public chats. `status` only prints source labels/counts.

Re-running `plan` and `apply` updates included files when original SHA-256 changes. A listed file changed after planning is skipped and its previous entry removed. Files absent from a newer partial plan are **not automatically removed** (snapshot semantics). To clear all indexed material for one label and rebuild: `& $py $mem --root $root forget --label labs`. This deletes the index entries, not originals; it is not guaranteed secure erase of disk copies/backups. Forget and rebuild before public use if the source set changes.

## Interface use

Start Live with the existing launcher or directly:

```powershell
& $py -B ".\scripts\run_sigma_live.py" --root $root
```

Select **Mémoire documentaire locale → Consulter le corpus des laboratoires**. Check status and ask a question mentioning a specific concept or filename. Consult the list of passages used. The existing per-file manual import remains separate.

For the existing Gradio frontend, set `$env:SIGMA_DOCUMENT_ROOT = $root` before restarting the **existing** Local Assistant launcher with its normal Qwen settings. A separate opt-in research checkbox appears on the branch version when local llama.cpp mode is active; source passages may appear in its local diagnostic logs. No archive access is enabled there. Do not overwrite a divergent local checkout or run a second Qwen.

## Verification and next frontier

`python tests/test_sigma_document_memory.py` and `python tests/test_sigma_live.py` use synthetic data and fake loopback Qwen. Tests do not establish Windows performance or validate any research claim. Next: structured conversation export importer with role/provenance, document-level source review and public-safe collection, and retrieval evaluation against named questions. Do not connect any private corpus to a cloud model without separate explicit authorization.
