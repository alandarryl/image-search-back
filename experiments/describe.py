import json
from pathlib import Path
import ollama

MODEL = "qwen2.5vl:3b"
OUT = Path("descriptions.json")
PROMPT = (
    "Describe this image in English in 2-3 sentences for a search index. "
    "Mention: main subjects, people and their facial expression or emotion, "
    "objects, setting, colors, and any visible text."
)

paths = sorted(p for p in Path("images").rglob("*")
               if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
desc = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}

for i, p in enumerate(paths, 1):
    if p.name in desc:
        continue
    r = ollama.chat(model=MODEL, messages=[
        {"role": "user", "content": PROMPT, "images": [str(p)]}])
    desc[p.name] = r["message"]["content"].strip()
    OUT.write_text(json.dumps(desc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{i}/{len(paths)}] {p.name}: {desc[p.name][:90]}")