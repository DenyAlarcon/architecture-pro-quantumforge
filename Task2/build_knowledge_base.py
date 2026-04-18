from __future__ import annotations

import json
import re
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "raw_knowledge_base"
FINAL_DIR = BASE_DIR / "knowledge_base"
TERMS_MAP_PATH = BASE_DIR / "terms_map.json"

TITLE_FIXES = {
    "c-3po": "C-3PO",
    "obi-wan_kenobi": "Obi-Wan Kenobi",
    "padm_amidala": "Padmé Amidala",
    "r2-d2": "R2-D2",
    "the_force": "The Force",
    "tie_fighter": "TIE fighter",
    "x-wing_starfighter": "X-wing starfighter",
}


def slugify(text: str) -> str:
    text = text.lower().replace(" ", "_")
    return re.sub(r"[^a-z0-9_\\-]+", "", text)


def stem_to_title(stem: str) -> str:
    return TITLE_FIXES.get(stem, stem.replace("_", " ").title())


def replace_terms(text: str, terms_map: dict[str, str]) -> str:
    for old, new in sorted(terms_map.items(), key=lambda item: len(item[0]), reverse=True):
        text = re.sub(re.escape(old), new, text)
    return text


def main() -> None:
    terms_map = json.loads(TERMS_MAP_PATH.read_text(encoding="utf-8"))

    FINAL_DIR.mkdir(exist_ok=True)
    for path in FINAL_DIR.glob("*.md"):
        path.unlink()

    count = 0
    for raw_path in sorted(RAW_DIR.glob("*.md")):
        title = stem_to_title(raw_path.stem)
        final_name = slugify(replace_terms(title, terms_map)) + ".md"
        text = raw_path.read_text(encoding="utf-8").strip()
        text = replace_terms(text, terms_map)
        (FINAL_DIR / final_name).write_text(text + "\n", encoding="utf-8")
        count += 1

    print(f"Создано итоговых файлов: {count}")


if __name__ == "__main__":
    main()
