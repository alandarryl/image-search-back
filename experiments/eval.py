from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer

paths = sorted(p for p in Path("images").rglob("*")
               if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
img_emb = np.load("embeddings.npy")

clip = SentenceTransformer("clip-ViT-B-32")
multi = SentenceTransformer("sentence-transformers/clip-ViT-B-32-multilingual-v1")

# (requête FR, requête EN, préfixe attendu dans le nom du fichier)
tests = [
    ("un chien", "a dog", "dog_"),
    ("un chien sur la plage", "a dog on the beach", "dog_"),
    ("un coucher de soleil sur l'océan", "a sunset over the ocean", "ocean_sunset"),
    ("une forêt", "a forest", "forest_nature"),
    ("un paysage de montagne", "a mountain landscape", "mountain_landscape"),
    ("une personne qui sourit", "a smiling person", "smiling_person"),
    ("une personne en colère", "an angry person", "angry_face"),
    ("un visage triste", "a sad face", "sad_face"),
    ("un visage surpris", "a surprised face", "surprised_face"),
]

def p_at_5(model, query, prefix):
    q = model.encode(query, normalize_embeddings=True)
    top = np.argsort(-(img_emb @ q))[:5]
    return sum(prefix in paths[i].name for i in top) / 5

print(f"{'requête':40} {'FR multi':>9} {'FR clip':>8} {'EN clip':>8}")
tot = np.zeros(3)
for fr, en, prefix in tests:
    r = [p_at_5(multi, fr, prefix), p_at_5(clip, fr, prefix), p_at_5(clip, en, prefix)]
    tot += r
    print(f"{fr:40} {r[0]:9.1f} {r[1]:8.1f} {r[2]:8.1f}")
print(f"{'MOYENNE':40} {tot[0]/len(tests):9.2f} {tot[1]/len(tests):8.2f} {tot[2]/len(tests):8.2f}")