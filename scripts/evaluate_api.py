
import csv
import json
import os
import time

from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


PROJECT_ROOT = Path(__file__).resolve().parent.parent

QUESTION_FILE = PROJECT_ROOT / "test_questions.csv"
OUTPUT_FILE = PROJECT_ROOT / "results.csv"

PORT = os.getenv("PORT", "8000")
API_URL = os.getenv("API_URL", f"http://127.0.0.1:{PORT}/ask")

DELAY_SECONDS = 12

UNANSWERABLE_IDS = {13, 14, 15}

FIELDNAMES = [
    "id",
    "question",
    "answered",
    "answer",
    "citations",
    "outcome",
    "notes",
]


def load_questions() -> list[dict]:
    with QUESTION_FILE.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        reader = csv.DictReader(file)

        question_column = next(
            (
                col for col in reader.fieldnames or []
                if "question" in col.lower()
            ),
            None,
        )

        id_column = next(
            (
                col for col in reader.fieldnames or []
                if col.lower().strip() in {"id", "question_id"}
            ),
            None,
        )

        if question_column is None:
            raise ValueError("Question column not found in CSV.")

        questions = []

        for index, row in enumerate(reader, start=1):
            question = (row.get(question_column) or "").strip()

            if not question:
                raise ValueError(f"Question {index} is empty.")

            questions.append({
                "id": row.get(id_column, str(index)) if id_column else str(index),
                "index": index,
                "question": question,
            })

    if len(questions) != 15:
        raise ValueError(
            f"Expected 15 questions, found {len(questions)}."
        )

    return questions


def ask_api(question: str) -> dict:
    payload = json.dumps({
        "question": question
    }).encode("utf-8")

    request = Request(
        API_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urlopen(request, timeout=120) as response:
        return json.loads(response.read().decode("utf-8"))


def evaluate_response(
    test_index: int,
    response: dict,
) -> tuple[str, str]:

    expected_answerable = test_index not in UNANSWERABLE_IDS
    answered = response.get("answered")

    if answered is None:
        return "incorrect", "Response missing answered field."

    if not expected_answerable and answered is False:
        return "correct_refusal", "Expected refusal."

    if not expected_answerable and answered is True:
        return "missed_refusal", "Unsupported question was answered."

    if expected_answerable and answered is False:
        return "wrong_refusal", "Answerable question was refused."

    # An answer isn't automatically correct just because answered=True.
    return "", "Manual review required: verify answer and citations."


def main():
    questions = load_questions()

    print(f"Loaded {len(questions)} assessment questions.")
    print(f"Requests will be spaced {DELAY_SECONDS} seconds apart.")
    print("Starting API evaluation...\n")

    # Write each result immediately so completed work isn't lost.
    with OUTPUT_FILE.open(
        "w", encoding="utf-8", newline=""
    ) as file:

        writer = csv.DictWriter(file, fieldnames=FIELDNAMES)
        writer.writeheader()

        for test in questions:
            question_id = test["id"]
            question = test["question"]
            index = test["index"]

            print(f"\nQuestion {question_id}: {question}")

            try:
                response = ask_api(question)

                citations = response.get("citations", [])

                seen_refs: set[str] = set()
                unique_refs: list[str] = []
                for item in citations:
                    ref = f"{item['doc_id']}#{item['section']}"
                    if ref not in seen_refs:
                        seen_refs.add(ref)
                        unique_refs.append(ref)

                citation_string = ";".join(unique_refs)

                outcome, notes = evaluate_response(
                    index,
                    response,
                )

                # Additional human-review flags for tricky questions.
                if index == 4:
                    notes += (
                        " Check that office attendance is qualified "
                        "as applying to hybrid roles."
                    )

                elif index == 11:
                    notes += (
                        " Check Travel Desk booking and expense "
                        "approval ambiguity."
                    )

                elif index == 12:
                    notes += (
                        " Check certification repayment calculation "
                        "and unused leave treatment."
                    )

                answered_val = response.get("answered")
                answered_str = (
                    "true"
                    if answered_val is True
                    else "false"
                    if answered_val is False
                    else ""
                )

                row = {
                    "id": question_id,
                    "question": question,
                    "answered": answered_str,
                    "answer": response.get("answer", ""),
                    "citations": citation_string,
                    "outcome": outcome,
                    "notes": notes,
                }

                print(f"Answered: {response.get('answered')}")
                print(f"Outcome: {outcome or 'NEEDS MANUAL REVIEW'}")

            except (HTTPError, URLError, TimeoutError, ValueError) as exc:
                row = {
                    "id": question_id,
                    "question": question,
                    "answered": "",
                    "answer": str(exc),
                    "citations": "",
                    "outcome": "incorrect",
                    "notes": "API request failed. Inspect server logs.",
                }

                print(f"ERROR: {exc}")

            writer.writerow(row)
            file.flush()

            print(f"Saved result for question {question_id}.")

            if index < len(questions):
                time.sleep(DELAY_SECONDS)

    print("\n" + "=" * 65)
    print("API EVALUATION COMPLETED")
    print(f"Results saved to: {OUTPUT_FILE}")
    print("=" * 65)


if __name__ == "__main__":
    main()
