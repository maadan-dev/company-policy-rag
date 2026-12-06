from pathlib import Path
import re


def load_policy_sections(policy_dir: str | Path) -> list[dict[str, str]]:
    records = []
    title_pattern = re.compile(r"^#\s+(.+)$")
    heading_pattern = re.compile(r"^##\s+(\d+)\.\s+(.+)$")

    for file_path in sorted(Path(policy_dir).glob("*.md")):
        doc_id = file_path.stem
        doc_title = doc_id.replace("_", " ")
        current_section = None
        current_lines = []

        for line in file_path.read_text(encoding="utf-8").splitlines():
            title_match = title_pattern.match(line)
            if title_match and current_section is None:
                doc_title = title_match.group(1).strip()
                continue

            match = heading_pattern.match(line)
            if match:
                if current_section is not None:
                    current_section["content"] = "\n".join(current_lines).strip()
                    records.append(current_section)

                current_section = {
                    "doc_id": doc_id,
                    "doc_title": doc_title,
                    "section": match.group(1),
                    "section_title": match.group(2).strip(),
                }
                current_lines = []
            elif current_section is not None:
                current_lines.append(line)

        if current_section is not None:
            current_section["content"] = "\n".join(current_lines).strip()
            records.append(current_section)

    return records
