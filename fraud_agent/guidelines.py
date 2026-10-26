import re
from functools import cache
from pathlib import Path

GUIDELINES_DIR = Path(__file__).resolve().parent.parent / "guidelines"


@cache
def sections() -> list[dict]:
    found = []
    for path in sorted(GUIDELINES_DIR.glob("*.md")):
        for block in path.read_text().split("\n## ")[1:]:
            heading, _, body = block.partition("\n")
            found.append({"source": path.stem, "heading": heading.strip(), "text": body.strip()})
    return found


def all_text() -> str:
    return "\n".join(s["heading"] + "\n" + s["text"] for s in sections())


def search(query: str, k: int = 2) -> list[dict]:
    words = {w for w in re.findall(r"[a-z]+", query.lower()) if len(w) > 2}

    def score(section: dict) -> int:
        text = (section["heading"] + " " + section["text"]).lower()
        return sum(text.count(w) for w in words)

    ranked = sorted(sections(), key=score, reverse=True)
    return [s for s in ranked[:k] if score(s) > 0]
