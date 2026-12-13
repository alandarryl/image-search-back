from pathlib import Path
import numpy as np
from PIL import Image
from sentence_transformers import SentenceTransformer

IMG_DIR = Path("images")
EMB_FILE = Path("embeddings.npy")

img_model = SentenceTransformer("clip-ViT-B-32")
txt_model = SentenceTransformer("sentence-transformers/clip-ViT-B-32-multilingual-v1")

paths = sorted(p for p in IMG_DIR.iterdir()
               if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
print(f"{len(paths)} images trouvées")

# Indexation (seulement si le fichier n'existe pas encore)
if EMB_FILE.exists():
    img_emb = np.load(EMB_FILE)
else:
    img_emb = img_model.encode(
        [Image.open(p).convert("RGB") for p in paths],
        batch_size=32, convert_to_numpy=True,
        normalize_embeddings=True, show_progress_bar=True,
    )
    np.save(EMB_FILE, img_emb)

def search(query, k=5):
    q = txt_model.encode(query, normalize_embeddings=True)
    scores = img_emb @ q
    print(f"\n>>> {query}")
    for i in np.argsort(-scores)[:k]:
        print(f"{scores[i]:.3f}  {paths[i].name}")


def search_en(query, k=5):
    q = img_model.encode(query, normalize_embeddings=True)  # encodeur texte CLIP d'origine
    scores = img_emb @ q
    print(f"\n>>> [EN] {query}")
    for i in np.argsort(-scores)[:k]:
        print(f"{scores[i]:.3f}  {paths[i].name}")

# Boucle interactive
while True:
    query = input("\nRecherche (vide pour quitter) : ").strip()
    if not query:
        break
    search_en(query)
