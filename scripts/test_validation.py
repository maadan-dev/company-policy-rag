from app.ingestion import load_policy_sections
from app.validation import validate_citations


def main():
    records = load_policy_sections("policies")

    # Find the actual annual leave entitlement section.
    source = next(
        record for record in records
        if record["doc_id"] == "01_annual_leave_policy"
        and record["section"] == "3"
    )

    valid_response = {
        "answered": True,
        "answer": "Full-time employees receive 20 working days.",
        "citations": [
            {
                "doc_id": source["doc_id"],
                "section": source["section"],
                "quote": (
                    "Full-time employees receive **20 working days** "
                    "of paid annual leave per calendar year after "
                    "completing probation."
                ),
            }
        ],
    }

    # Test a genuine citation.
    validate_citations(valid_response, records)
    print("Valid citation: PASSED")

    # Now deliberately introduce a fabricated quotation.
    invalid_response = {
        **valid_response,
        "citations": [
            {
                **valid_response["citations"][0],
                "quote": "Employees receive 50 working days of annual leave.",
            }
        ],
    }

    try:
        validate_citations(invalid_response, records)
    except ValueError as error:
        print(f"Fabricated citation correctly rejected: {error}")
    else:
        raise AssertionError("Fabricated citation was not rejected!")


if __name__ == "__main__":
    main()