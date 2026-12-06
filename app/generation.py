from typing import Any


def build_policy_context(
    sections: list[dict[str, Any]],
) -> str:
    """
    Format retrieved policy sections into context for the LLM.
    Preserve source metadata for citation generation.
    """

    context_parts = []

    for index, section in enumerate(sections, start=1):
        context_parts.append(
            f"[SOURCE {index}]\n"
            f"Document ID: {section['doc_id']}\n"
            f"Section: {section['section']}\n"
            f"Section title: {section['section_title']}\n"
            f"Policy content:\n{section['content']}"
        )

    return "\n\n".join(context_parts)