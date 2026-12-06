# Kestrel Nova Company Policy Q&A Assistant

A Retrieval-Augmented Generation (RAG) REST API for answering employee questions strictly from Kestrel Nova Ltd's Markdown policy documents (`policies/`). Every answer includes verbatim citations (`doc_id`, `section`, `quote`), and questions not covered by the policies receive a structured refusal instead of a guess.

## Tech Stack & Models Used

- **API Framework:** FastAPI + Uvicorn + Pydantic v2
- **Embedding Model:** `BAAI/bge-small-en-v1.5` (384-dim, local CPU inference via `fastembed`)
- **Vector Store / Search:** In-memory NumPy cosine similarity matrix
- **LLM:** `openai/gpt-oss-120b` via Groq API (`temperature=0`, strict JSON schema structured outputs; overridable via `GROQ_MODEL`)

## Project Structure

```text
.
├── app/
│   ├── constants.py       # Shared refusal message constant
│   ├── generation.py      # Prompt construction, Groq structured output, citation deduplication
│   ├── ingestion.py       # Markdown policy loading and numbered-section extraction
│   ├── main.py            # FastAPI app, lifespan indexing, error handlers, endpoints
│   ├── retrieval.py       # Embedding generation and cosine similarity ranking
│   ├── schemas.py         # Pydantic request/response models (1–1000 char validation)
│   └── validation.py      # Verbatim quote and source-section verification
├── policies/              # 10 fictional Kestrel Nova Markdown policy documents
├── scripts/
│   ├── evaluate_api.py    # Runs all 15 questions against POST /ask and writes results.csv
│   ├── evaluate_retrieval.py
│   ├── test_generation.py
│   ├── test_retrieval.py
│   ├── test_retrieval_batch.py
│   └── test_validation.py
├── test_questions.csv     # 15 provided assessment questions
├── results.csv            # Evaluated API outputs and manual grades for all 15 questions
├── requirements.txt
├── .env.example
└── README.md
```

## Setup

### 1. Clone and create a virtual environment

```bash
git clone https://github.com/maadan-dev/company-policy-rag.git
cd company-policy-rag
python -m venv .venv
```

Activate the virtual environment:

- **macOS / Linux:** `source .venv/bin/activate`
- **Windows PowerShell:** `.\.venv\Scripts\Activate.ps1`

### 2. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 3. Configure environment variables

Copy `.env.example` to `.env` and set your `GROQ_API_KEY`:

- **macOS / Linux:** `cp .env.example .env`
- **Windows PowerShell:** `Copy-Item .env.example .env`

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b
PORT=8000
```

> Never commit `.env` or any real API keys. Internet access is required on the first run to download `BAAI/bge-small-en-v1.5` into the local FastEmbed cache and to reach the Groq API.

## Running the Service

From the repository root, start the service (listens on port `8000` by default, configurable via `PORT`):

```bash
python -m app.main
```

Or directly via Uvicorn:

```bash
python -m uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}
```

## API Reference

All requests and responses use `Content-Type: application/json`.

### `GET /health`

Returns `200 OK`:

```json
{ "status": "ok" }
```

### `POST /ask`

Request body (`question` required, 1–1000 non-whitespace characters):

```json
{
  "question": "How much paternity leave do I get?"
}
```

**`200 OK` — answered:**

```json
{
  "question": "How much paternity leave do I get?",
  "answered": true,
  "answer": "Fathers and partners receive 10 working days of paternity leave at full pay. The leave must be taken within 3 months of the child's birth or adoption and may be taken in up to two blocks.",
  "citations": [
    {
      "doc_id": "08_parental_leave_policy",
      "section": "2",
      "quote": "Fathers and partners receive **10 working days** of paternity leave at full pay. It must be taken within **3 months** of the child's birth or adoption and may be taken in up to two blocks."
    }
  ]
}
```

**`200 OK` — refused (answer not in documents):**

```json
{
  "question": "Can I bring my dog to the office?",
  "answered": false,
  "answer": "The policy documents do not contain information about this.",
  "citations": []
}
```

**Error responses:**

- `422` (missing, empty, whitespace-only, or >1000-character `question`): `{ "error": "<short message>" }`
- `500` (upstream LLM failure or citation validation error): `{ "error": "<short message>" }` — never masked as `200` with `answered: false`.

## Design Choices

1. **Document Splitting (Section-based chunking):**
   Each Markdown file is split on level-2 numbered headings (`## <n>. <title>`) rather than fixed character/token windows. Each policy section is already short (typically 40–100 words) and self-contained, so section-based splitting avoids cutting rules or numeric thresholds mid-sentence and maps 1-to-1 to the contract's `doc_id#section` citation scheme.
2. **Embedding Model & Indexing (`BAAI/bge-small-en-v1.5` + in-memory NumPy):**
   `BAAI/bge-small-en-v1.5` via FastEmbed runs locally with ONNX (fast startup, no second API key, strong English semantic retrieval) and supports asymmetric `passage_embed` / `query_embed`. Each passage embeds `doc_title + section_title + content` so headings like *"Expense Reimbursement Policy / Approvals"* remain searchable even when the bullet body does not repeat those terms. With 10 policy files (~48 sections), an in-memory NumPy matrix built once during FastAPI `lifespan` gives exact cosine similarity in under a millisecond with zero external database setup.
3. **Chunks Retrieved (`top_k = 8`):**
   An initial `top_k = 5` setting missed relevant sections on phrasing-mismatch and multi-document questions (for example, Q4's hybrid work section and Q11's expense approval section both ranked 6th). Increasing retrieval to `top_k = 8` adds only ~500–700 tokens of context while achieving 100% section recall across all 12 answerable test questions.
4. **Refusal & Citation Verification:**
   Refusal is enforced at two layers: (a) the system prompt and strict JSON schema (`temperature=0`) instruct the LLM to answer strictly from supplied context and return `answered: false` with the exact refusal text and `citations: []` when unsupported; (b) post-generation validation in `app/validation.py` verifies that every `doc_id` and `section` came from the retrieved context and that every `quote` appears verbatim in that section (ignoring Markdown symbols `**`, `__`, `#`, `-` and extra whitespace). If validation fails or the LLM provider errors, the API returns HTTP `500` with `{"error": "..."}` rather than faking a refusal.

## Running the Evaluation

Start the API in one terminal (`python -m app.main`), then run:

```bash
python -m scripts.evaluate_api
```

This sends all 15 questions from `test_questions.csv` to `POST /ask` and writes responses to `results.csv`. Run unit checks on citation verification with:

```bash
python -m scripts.test_validation
```

## Limitations & Failure Analysis

- **Cross-document reasoning under cautious prompting (Q11):** Even with `04_business_travel_policy#2`, `#4`, `#6` and `05_expense_reimbursement_policy#3` all retrieved in the top 8, the model answered the NGN 80,000 hotel limit correctly but declined to apply the Expense Reimbursement Policy approval rule (`> NGN 50,000` -> line manager and Finance approval) and omitted the Travel Desk booking requirement. Because the Travel Policy states hotels are booked via the Travel Desk while non-Travel-Desk costs fall under the Expense Policy, the model was overly conservative about bridging the two policies.
- **Minor nuance sensitivity:** On Q12, the model got the repayment calculation (50% = NGN 150,000), the *"where possible"* salary deduction qualifier, and unused leave payout right, though it did not repeat *"for the current year"* on unused leave.
- **No hybrid lexical/BM25 retrieval or reranker:** Dense retrieval alone can rank exact policy-term matches slightly lower when user phrasing differs from policy terminology (partially mitigated by embedding titles and using `top_k = 8`).
- **Small benchmark:** 15 test questions is useful for sanity checking but does not guarantee performance on unseen paraphrases or adversarial prompts.

## Evaluation Summary

Manual review of `results.csv` against all 10 policy documents (15 questions total):

| Metric | Count | Questions |
| --- | ---: | --- |
| **Correct answers** | **11** | Q1–Q10, Q12 |
| **Correct refusals** | **3** | Q13, Q14, Q15 |
| **Failures** (`partially_correct`) | **1** | Q11 |
| **Failures** (`incorrect` / `wrong_refusal` / `missed_refusal`) | **0** | — |
| **Total fully correct (answers + refusals)** | **14 / 15 (93.3%)** | — |
