import json
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer

paths = sorted(p for p in Path("images").rglob("*")
               if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
names = [p.name for p in paths]
img_emb = np.load("embeddings.npy")
desc = json.loads(Path("descriptions.json").read_text(encoding="utf-8"))
texts = [desc.get(n, "") for n in names]

clip_txt = SentenceTransformer("sentence-transformers/clip-ViT-B-32-multilingual-v1")
txt_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
desc_emb = txt_model.encode(texts, normalize_embeddings=True, show_progress_bar=True)

def rng(*nums):
    return {f"{p}_{n:02d}" for p, n in nums}

# requête -> fichiers pertinents (à vérifier à l'œil !)
tests = {
    "un chien": ["dog_06", "dog_07", "dog_08", "dog_09", "dog_10"],
    "un chien sur la plage": ["dog_08"],
    "un chat": ["cat_01", "cat_02", "cat_03", "cat_04", "cat_05"],
    "un oiseau": ["bird_11", "bird_12", "bird_13", "bird_14", "bird_15"],
    "un coucher de soleil": ["ocean_sunset_28", "ocean_sunset_29", "ocean_sunset_30"],
    "une forêt enneigée": ["forest_nature_25"],
    "une cascade": ["forest_nature_21"],
    "une personne qui sourit": ["smiling_person_31", "smiling_person_35"],
    "une personne en colère": ["angry_face_45"],
    "un militaire en uniforme": ["smiling_person_32", "smiling_person_33", "smiling_person_34"],
    "un homme avec des lunettes": ["sad_face_46"],
    "un bébé": ["surprised_face_38"],
    "un chaton derrière un rideau": ["surprised_face_36"],
    "un écureuil": ["surprised_face_40"],
    "une peinture avec une signature": ["mountain_landscape_16", "mountain_landscape_19"],
}

def ranks(scores):
    return np.argsort(-scores)

def rrf(*score_lists, k=60):
    total = np.zeros(len(names))
    for s in score_lists:
        for rank, i in enumerate(ranks(s)):
            total[i] += 1 / (k + rank + 1)
    return total

def metrics(order, relevant):
    top5 = [names[i].rsplit(".", 1)[0] for i in order[:5]]
    hit1 = top5[0] in relevant
    recall5 = sum(t in relevant for t in top5) / len(relevant)
    return hit1, recall5

res = {"CLIP": [], "Descriptions": [], "Hybride": []}
print(f"{'requête':34} {'CLIP':>10} {'Descr.':>10} {'Hybride':>10}   (hit@1 / recall@5)")
for q, rel in tests.items():
    rel = set(rel)
    s_clip = img_emb @ clip_txt.encode(q, normalize_embeddings=True)
    s_desc = desc_emb @ txt_model.encode(q, normalize_embeddings=True)
    s_hyb = rrf(s_clip, s_desc)
    row = []
    for key, s in (("CLIP", s_clip), ("Descriptions", s_desc), ("Hybride", s_hyb)):
        h, r = metrics(ranks(s), rel)
        res[key].append((h, r))
        row.append(f"{int(h)} / {r:.1f}")
    print(f"{q:34} {row[0]:>10} {row[1]:>10} {row[2]:>10}")

print("\nMOYENNES (hit@1, recall@5)")
for k, v in res.items():
    a = np.array(v, dtype=float).mean(axis=0)
    print(f"{k:14} {a[0]:.2f}  {a[1]:.2f}")