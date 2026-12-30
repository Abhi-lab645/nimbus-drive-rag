# Nimbus Drive RAG

Ask questions about a Google Drive folder and get answers with filenames, page numbers where available, and quotations from the source. FastAPI serves two endpoints, `POST /sync-drive` and `POST /ask`. Ollama runs both models locally. A bundled fictional Nimbus Retail dataset lets you try the whole pipeline before connecting Drive.

## Demo video

Watch the [Nimbus demo video](https://drive.google.com/file/d/19ByMlvt7Bus80Tqe3HmxZf0YbRlwPny1/view?usp=sharing).

## Recent capabilities

- Multi-turn follow-up questions keep the previous question as context. The API can resolve references and short changes such as a different employee type, grade, city tier, or expense category.
- Answers include source passages and Google Drive links when the source file is available.
- Structured travel and leave tables use exact row and column matches. Unsupported grades and tiers return an abstention.
- Grounding checks compare answer claims with quoted records, including prompt-injection attempts and unsupported updates.
- A 154-question live question set covers supported and unsupported questions, follow-ups, scenarios, and injection attempts. Run it and review its saved results using the instructions below.

## Browser workspace and Google Drive setup

Open [Nimbus](http://127.0.0.1:8765/) after starting the server. The frontend provides chat with expandable source passages, document counts, sync controls, and a **Set up Google Drive** form. The frontend and API share one server.

Follow-up questions such as “What happens if I don’t use it?” use the previous answered question to resolve the subject. The API accepts an optional `previous_query` and returns `resolved_query` for subsequent turns. Clearing the chat or changing the source resets the context. Answers still require document evidence. Pronoun resolution uses the chat model and can be ambiguous, so naming the subject is useful when a follow-up refers to several things.

Short follow-ups can also replace a grade, city tier, leave type, or employment type. Structured travel and leave rows are matched by their exact labels, and comparisons use the stored values. Drive citations include links to the original files when available.

To connect your own folder through the form, complete these steps once.

1. Open [Google Cloud Console](https://console.cloud.google.com/), select or create a project, and [enable the Google Drive API](https://console.cloud.google.com/apis/library/drive.googleapis.com).
2. Open [Service Accounts](https://console.cloud.google.com/iam-admin/serviceaccounts). Choose **Create service account**, enter a name such as `nimbus-reader`, and finish creation. Access to your Drive files is granted through folder sharing.
3. Open that account and choose **Keys → Add key → Create new key → JSON**. Google downloads the credential file. [Google key creation instructions](https://cloud.google.com/iam/docs/creating-managing-service-account-keys)
4. In Nimbus, select **Set up Google Drive** and choose the downloaded JSON file. The form displays the service-account email from that file.
5. In Google Drive, share your document folder with that exact email as **Viewer**. Copy the folder URL, paste it into Nimbus, and select **Test & connect**.
6. Once access is verified, select **Sync documents**. When sync finishes, ask a question. Repeat sync after editing, renaming, adding, or deleting source files.

The server tests the full folder inventory before saving a connection. Failed tests retain the previous source. Successful settings are saved in `.state/connection.json` with file mode `0600` and restored on restart. This file contains the credential and is covered by `.gitignore`. The browser clears the file picker on closing the form. An existing server credential can also be reused by leaving the picker blank. Google Cloud credential creation and Drive sharing require access to your Google account.

Choose **Use local sample** in the same form to return to the bundled documents. Source changes clear chat and isolate answer caches. Environment settings `SOURCE_MODE` and `DRIVE_FOLDER_ID` take precedence over saved settings on restart. Run a single server worker for interactive connection management. The server accepts localhost hosts and checks browser origins on the credential endpoint.

## Run the sample on macOS

Use Python 3.11, Poppler, Tesseract with English data, and Ollama. On a Mac with Homebrew, install any missing prerequisites.

```sh
brew install python@3.11 poppler tesseract ollama
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Start Ollama with `ollama serve` if it is not already running. In a terminal in this repository, download the models once and launch the API.

```sh
ollama pull nomic-embed-text
ollama pull qwen2.5:7b-instruct
.venv/bin/uvicorn api.main:app --host 127.0.0.1 --port 8765
```

Open [the API explorer](http://127.0.0.1:8765/docs), or use a second terminal.

```sh
curl -sS -X POST http://127.0.0.1:8765/sync-drive
curl -sS http://127.0.0.1:8765/ask -H 'Content-Type: application/json' \
  -d '{"query":"How many earned leaves does an intern get?"}'
```

The sample answer is **6 earned leaves**, sourced to `Leave_Policy.docx`. The response includes `answer`, `sources`, `citations`, the index `generation`, and whether the response was `cached`. Each citation identifies the document and chunk and includes a verbatim passage. When supporting evidence is missing, the API returns an abstention with empty sources.

## Connect Google Drive

1. Enable the Google Drive API in a Google Cloud project and create or select a service account. Give its email Viewer access to the intended Drive folder. The connector requests the `drive.readonly` scope.
2. For the assignment demo, upload the contents of `nimbus_sample_data/drive_upload/` into that folder, keeping the subfolders. To exercise native Google Docs export, convert the two DOCX files to Google Docs and keep the converted copies in place of the originals.
3. Set the folder ID from its Drive URL and configure Application Default Credentials. For a service-account JSON, set the path to a file outside this checkout. On infrastructure with an attached service account, use its ambient credentials. [Google credential setup](https://cloud.google.com/docs/authentication/provide-credentials-adc)

```sh
export DRIVE_FOLDER_ID='your-folder-id'
export GOOGLE_APPLICATION_CREDENTIALS='/absolute/path/outside/repository/service-account.json'
export SOURCE_MODE=gdrive
.venv/bin/uvicorn api.main:app --host 127.0.0.1 --port 8766
curl -sS -X POST http://127.0.0.1:8766/sync-drive
```

Run the curl command in a second terminal. Check `GET /health` for `"source":"gdrive"` and the number of indexed documents. Repeat the sync after a Drive edit, move, rename or trash operation. Local and Drive sources get separate index files. Native Docs export as DOCX so table cells retain their column associations. [Drive downloads and exports](https://developers.google.com/workspace/drive/api/guides/manage-downloads)

## Architecture

| Component | Role |
| --- | --- |
| `connectors/` | Recursively inventory the configured folder. Drive follows pagination, skips shortcuts, and tracks file IDs and versions. The local connector reads filesystem identities and revisions. |
| `processing/` | Extract PDF pages with Poppler and OCR image-only pages with Tesseract. Preserve table labels, normalize Unicode, decode UTF-8 or Latin-1, and split prose into bounded fragments. |
| `embedding/` | Generate normalized vectors using Nomic document and query prefixes, batching up to 32 texts per request. |
| `api/store.py` | Persist text, vectors, metadata and exclusions in SQLite. Compare revisions on sync, reuse identical content for same-document updates, and commit one atomic snapshot. |
| `search/rag.py` | Build a FAISS inner-product index over the eligible rows for each uncached question. Blend cosine similarity with rarity-weighted term matches, pass ranked evidence to Qwen, and verify quoted passages and record IDs. |
| `api/main.py` | Validate requests, expose sync status, and cache up to 256 answers per process keyed by request, model and committed generation. |

SQLite WAL allows queries to read the last committed generation during sync. The request waits for the sync result, with blocking work handled by FastAPI's worker threads. A second writer may receive HTTP 409. A failed listing, download or embedding run rolls back the update. Unchanged files bypass parsing and embedding. An embedding model tag or pipeline version change triggers a rebuild on the next sync.

### Answer grounding

User statements are unverified and do not update the index. When a statement precedes a question, Nimbus extracts the question for retrieval and generation. The answer layer checks that quoted passages exist in the retrieved records, checks numeric values against the cited records, and asks a separate model pass whether the evidence supports the answer to the specific question. Unsupported answers are replaced with an abstention. For example, leave entitlements cannot establish the number of interns.

The verifier is model-based and can make mistakes. These checks reduce unsupported answers and prompt injection risk without guaranteeing that every response is correct. Update the source documents and sync to make a new fact available to Nimbus.

### Retrieval scope

The default search excludes `Archive`, so superseded policy versions and archived duplicates do not compete with active policy documents. Every connector skips folders named `Restricted` (case-insensitive) before ingestion. The API is a single-user, loopback service using one source identity. The folder exclusion is a demo policy. A shared deployment would require authentication and per-user authorization enforced during retrieval.

Use exact metadata filters to limit a question to a document or source. To query an archived policy explicitly, include it in the filter.

```json
{
  "query": "What was the refund window?",
  "top_k": 5,
  "filters": {"include_archive": true, "file_name": "Refund_Policy_2024.pdf"}
}
```

`top_k` accepts 1–16 and defaults to 8. The other exact filters are `doc_id` and `source` (`local` or `gdrive`). Filenames come from the source. Google Docs may have no extension.

### Configuration

| Variable | Default or effect |
| --- | --- |
| `SOURCE_MODE` | `gdrive` when a Drive folder ID is configured, otherwise `local` |
| `LOCAL_SOURCE_DIR` | Bundled `nimbus_sample_data/drive_upload` directory |
| `DRIVE_FOLDER_ID` | Root of the Drive inventory |
| `GOOGLE_APPLICATION_CREDENTIALS` | Optional path for Google's credential loader |
| `STATE_DIR` | `.state/` inside the project, containing the persistent database |
| `OLLAMA_HOST` | `http://127.0.0.1:11434` |
| `EMBED_MODEL` | `nomic-embed-text` |
| `CHAT_MODEL` | `qwen2.5:7b-instruct` |

The exact FAISS search fits a small single-user corpus in memory. Sync limits each file to 32 MiB. OCR uses English language data. An encrypted, unreadable, empty or unsupported document is reported in the sync result. Source quotations can be inspected alongside answers because an exact quote check alone cannot verify every claim a model makes.

## Reproduce the checks

```sh
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
.venv/bin/python examples/evaluate.py
.venv/bin/python -m examples.sync_demo
.venv/bin/python examples/check_question_set.py --workers 4 > /tmp/nimbus-qa-results.jsonl
```

The question-set runner uses the 154 prompts in [qa_stress_questions.txt](examples/qa_stress_questions.txt). A leading `+` marks a follow-up in the same conversation. Each output row includes the answer, sources, resolved query, and HTTP status for review. It exercises the configured live source and models and can take several minutes.

[Reviewed live results](examples/qa_stress_results.jsonl) contain the full run and targeted retests after fixes. The `validation_stage` field identifies which rows were retested. A successful HTTP status means the request completed, and the answer and sources still need review. The suite includes questions with no documented answer, malicious instructions, and ambiguous follow-ups.

The answer layer matches structured grade and leave rows exactly, applies explicit policy thresholds, and checks for commonly confused topics such as payroll and refunds. Where generation fails verification, it can return a directly relevant source sentence. These checks can still miss ambiguous wording or gaps in the source documents.

The test suite uses real sample files, a simulated Drive API and deterministic model doubles. The last two commands use real Ollama models. The evaluator expects a running API with the original sample dataset synced, either locally or in Drive. The sync demo creates a temporary copy, edits the refund PDF, renames the SOP, deletes the leave policy and checks the answers. It leaves the bundled files intact.

The reference run indexed 11 documents into 127 chunks. Four additional files were reported as encrypted, corrupt, empty or unsupported. All 11 sample questions passed their expected-source and answer checks, including abstentions for CEO salary and stock options. After incremental sync, the refund window changed from 14 to 10 days, the SOP citation used its new filename, and the deleted leave policy yielded an abstention. [Recorded sample questions and outputs](examples/sample-answers.json)

A live Google Drive run also indexed 11 documents into 127 chunks. A repeat sync reported 15 unchanged files and skipped the four edge cases above. All 11 questions passed the answer and source checks in the live run. [Live Drive answers](examples/live-drive-answers.json) include the refund, compliance, leave and abstention examples. Drive pagination, media reads and native Docs exports are covered by simulated API tests. Folder IDs and service-account credentials are kept out of the repository.
