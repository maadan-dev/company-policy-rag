
from typing import Any

from app.constants import REFUSAL_ANSWER


def normalize_quote(text: str) -> str:
    """
    Normalize Markdown symbols (**, __, #, -) and whitespace before comparison,
    matching the API contract quote verification rules.
    """

    for symbol in ("**", "__", "#", "-"):
        text = text.replace(symbol, " ")
    return " ".join(text.split())


def validate_citations(
    response: dict[str, Any],
    records: list[dict[str, Any]],
) -> None:
    """
    Verify that every citation references an existing policy section
    and contains a quotation supported by that section.

    Raises ValueError when validation fails.
    """

    if not response["answered"]:
        if response["answer"] != REFUSAL_ANSWER:
            raise ValueError("Invalid refusal message.")

        if response["citations"]:
            raise ValueError("Refusals must not contain citations.")

        return

    if not response["citations"]:
        raise ValueError("Answered responses must contain citations.")

    # Build a lookup for fast source identification.
    policy_lookup = {
        (record["doc_id"], record["section"]): record["content"]
        for record in records
    }

    for citation in response["citations"]:
        doc_id = citation["doc_id"]
        section = citation["section"]
        quote = citation["quote"]

        source_key = (doc_id, section)

        # Check whether the document and section exist.
        if source_key not in policy_lookup:
            raise ValueError(
                f"Unknown citation source: {doc_id}, section {section}"
            )

        source_content = policy_lookup[source_key]

        # Check whether the quotation exists in the source.
        normalized_quote = normalize_quote(quote)
        normalized_content = normalize_quote(source_content)

        if not normalized_quote:
            raise ValueError("Citation quotation cannot be empty.")

        if normalized_quote not in normalized_content:
            raise ValueError(
                f"Fabricated or unsupported quotation in "
                f"{doc_id}, section {section}: {quote}"
            )
