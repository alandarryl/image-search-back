import time
from pathlib import Path
import ollama

MODEL = "qwen2.5vl:3b"
PROMPT = (
    "Describe this image in English in 2-3 sentences for a search index. "
    "Mention: main subjects, people and their facial expression or emotion, "
    "objects, setting, colors, and any visible text."
)

paths = sorted(p for p in Path("images").rglob("*")
               if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})[:5]

times = []
for p in paths:
    t = time.perf_counter()
    ollama.chat(model=MODEL, messages=[
        {"role": "user", "content": PROMPT, "images": [str(p)]}])
    dt = time.perf_counter() - t
    times.append(dt)
    print(f"{p.name}: {dt:.1f} s")

# La 1re image inclut le chargement du modèle : on l'exclut de la moyenne
print(f"\nMoyenne (hors 1re image) : {sum(times[1:]) / len(times[1:]):.1f} s/image")