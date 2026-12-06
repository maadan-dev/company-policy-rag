# Kestrel Nova Company Policy Assistant

A question-answering API for Kestrel Nova's company policies. It uses retrieval-augmented generation (RAG): it finds the relevant sections of the policy documents, has an LLM write an answer from them, and returns citations with the source document, section number and a supporting quote.

It answers from the policy documents and nothing else. If the documents don't cover a question, it returns a standard refusal instead of guessing.

## What it does

- Loads the Markdown policy documents and splits them into numbered sections.
- Embeds each section and retrieves the closest matches to a question by semantic similarity.
- Passes the retrieved sections to the LLM as context.
- Returns JSON with the answer and its citations.
- Checks that every citation points to a retrieved section and that the quoted text really appears in that section.
- Refuses questions the policies can't answer.
- Serves a REST API with a health endpoint and a question endpoint.
- Includes a script that runs the 15 assessment questions against the API.

## Tech stack

- Python
- FastAPI and Uvicorn
- FastEmbed for embeddings
- NumPy for similarity calculations
- Groq API for answer generation
- Pydantic for request and response schemas

## Project structure

```text
.
├── app/
│   ├── constants.py       # Shared constants, including the refusal response
│   ├── generation.py      # Prompt construction and LLM answer generation
│   ├── ingestion.py       # Markdown policy loading and section extraction
│   ├── main.py            # FastAPI application and endpoints
│   ├── retrieval.py       # Embedding and semantic retrieval logic
│   ├── schemas.py         # Pydantic API schemas
│   └── validation.py      # Citation and response validation
├── policies/              # Source Markdown policy documents
├── scripts/               # Retrieval, generation, validation and evaluation scripts
├── test_questions.csv     # The 15 assessment questions
├── results.csv            # Responses from the API evaluation
├── requirements.txt
├── .env.example
└── README.md
```

## Requirements

- Python
- A Groq API key
- Internet access on the first run, in case the embedding model has to be downloaded

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/maadan-dev/company-policy-rag.git
cd company-policy-rag
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Add your Groq API key

Copy `.env.example` to `.env` and put your own key in it. Don't commit `.env` or share the key.

Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

macOS / Linux:

```bash
cp .env.example .env
```

Then edit `.env`:

```env
GROQ_API_KEY=your_groq_api_key
```

The app reads its configuration from the environment. If the variable name in your checkout is different, `.env.example` has the right one.

## Run the API

From the repository root:

```bash
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

The API runs at `http://127.0.0.1:8000`, and the interactive docs are at `http://127.0.0.1:8000/docs`.

## API

### `GET /health`

Confirms the API is running.

```json
{
  "status": "ok"
}
```

### `POST /ask`

Request body:

```json
{
  "question": "How many days of annual leave do full-time employees receive?"
}
```

A successful response:

```json
{
  "question": "How many days of annual leave do full-time employees receive?",
  "answered": true,
  "answer": "Full-time employees receive 20 working days of paid annual leave per calendar year after completing probation.",
  "citations": [
    {
      "doc_id": "01_annual_leave_policy",
      "section": "3",
      "quote": "- Full-time employees receive **20 working days** of paid annual leave per calendar year after completing probation."
    }
  ]
}
```

If the policies don't contain the answer, you get a refusal with no citations:

```json
{
  "question": "What percentage of my salary does the company contribute to my pension?",
  "answered": false,
  "answer": "The policy documents do not contain information about this.",
  "citations": []
}
```

Malformed requests are rejected by request validation. Application and provider errors come back as server errors, not as refusals.

## How it works

1. **Ingestion.** The app reads the Markdown files in `policies/` and pulls out the numbered sections and their text.
2. **Embedding.** Each section is turned into an embedding.
3. **Retrieval.** The question is embedded too and compared against every section. The closest sections become the context.
4. **Generation.** The question and context go to the language model, which is told to answer only from that context and return structured output.
5. **Validation.** The response is checked so that its citations point to retrieved sections and its quotes appear in those sections. Anything unsupported falls back to the standard refusal.
6. **Response.** The answer, the refusal flag and the citations go back as JSON.

## Evaluation

`test_questions.csv` holds the 15 assessment questions. To run them, start the API in one terminal and run this in another:

```bash
python -m scripts.evaluate_api
```

The script sends each question to the running API and writes the responses to `results.csv`. It doesn't grade anything. A 200 status or `answered: true` doesn't mean the answer is right, so check the answers and citations against the policies yourself.

### Latest results

I reviewed the most recent 15-question run by hand:

| Outcome | Questions | Count |
|---|---|---:|
| Correct answers | 9 questions | 9 |
| Partially correct | 4, 11, 12 | 3 |
| Correct refusals | 13, 14, 15 | 3 |
| **Fully correct, refusals included** | **12 of 15** | **80%** |

The three partial answers each missed something:

- **Q4, office attendance.** The Tuesday/Thursday anchor days apply to hybrid roles, and the answer should say so.
- **Q11, hotel expenses.** It gives the domestic hotel limit and doesn't invent an approver, but it leaves out the Travel Desk booking requirement. The policies don't make clear who approves a hotel claim booked through the Travel Desk.
- **Q12, certification repayment.** The repayment math is right, but the policy says the amount is deducted from final salary *where possible*, and the answer drops that condition.

These numbers come from one manual review of this test set. They say little about how it will do on questions it hasn't seen.

## Limitations

- It only knows what's in `policies/`. Ask about anything outside those documents and it can't answer reliably.
- Retrieval can miss relevant sections, especially when a question mixes several topics or words things differently from the policy text.
- The LLM can leave out conditions, exceptions or qualifications even when the right text was retrieved. Q4 and Q12 are examples.
- Validation confirms that citations point to real retrieved sections and that quotes match exactly. It doesn't prove the answer follows from the citations.
- Fifteen questions is a small test set.

## Security

- Keep API keys in `.env` or another secure place for environment variables.
- Never commit `.env`, keys or other credentials.
- The policy documents are the assistant's only source of knowledge, so update them whenever the underlying policies change.

## License

No license is included yet. Add one before redistributing this project. Until then, treat the repository as having no open-source license.