import io
import json
import threading
import uuid
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from sentence_transformers import SentenceTransformer

DATA_DIR = Path("data")
IMG_DIR = Path("images")
DATA_DIR.mkdir(exist_ok=True)
IMG_DIR.mkdir(exist_ok=True)
INDEX_FILE = DATA_DIR / "index.json"
EMB_FILE = DATA_DIR / "embeddings.npy"

MAX_FILE_BYTES = 15 * 1024 * 1024
MAX_FILES_PER_REQUEST = 50

img_model = SentenceTransformer("clip-ViT-B-32")
txt_model = SentenceTransformer("sentence-transformers/clip-ViT-B-32-multilingual-v1")

lock = threading.Lock()
items: list[dict] = []                      # [{"file": "...jpg", "original": "..."}]
emb = np.zeros((0, 512), dtype=np.float32)

if INDEX_FILE.exists() and EMB_FILE.exists():
    items = json.loads(INDEX_FILE.read_text(encoding="utf-8"))
    emb = np.load(EMB_FILE)


def save_index():
    """À appeler avec le verrou déjà pris."""
    INDEX_FILE.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    np.save(EMB_FILE, emb)


app = FastAPI(title="Image search")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/images", StaticFiles(directory=IMG_DIR), name="images")


def process_upload(payloads: list[tuple[str, bytes]], errors: list[dict]) -> dict:
    """Décode, encode (CLIP), sauvegarde et indexe. Bloquant : exécuté dans un thread."""
    global emb

    decoded: list[tuple[str, Image.Image]] = []
    for filename, data in payloads:
        try:
            img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
        except Exception:
            errors.append({"file": filename, "error": "image invalide"})
            continue
        decoded.append((filename, img))

    if decoded:
        vecs = img_model.encode(
            [img for _, img in decoded], batch_size=16, convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)

        # Écriture sur disque seulement après un encodage réussi
        new_items = []
        for filename, img in decoded:
            name = f"{uuid.uuid4().hex}.jpg"
            img.save(IMG_DIR / name, "JPEG", quality=90)   # réencodage : supprime l'EXIF (GPS)
            new_items.append({"file": name, "original": filename})

        with lock:
            items.extend(new_items)
            emb = np.vstack([emb, vecs])
            save_index()

    with lock:
        total = len(items)
    return {"indexed": len(decoded), "errors": errors, "total": total}


@app.get("/health")
def health():
    with lock:
        return {"status": "ok", "images": len(items)}


@app.post("/index")
async def index_images(files: list[UploadFile] = File(...)):
    if len(files) > MAX_FILES_PER_REQUEST:
        raise HTTPException(400, f"Maximum {MAX_FILES_PER_REQUEST} fichiers par envoi")

    payloads: list[tuple[str, bytes]] = []
    errors: list[dict] = []
    for f in files:
        data = await f.read()
        if len(data) > MAX_FILE_BYTES:
            errors.append({"file": f.filename, "error": "fichier trop volumineux"})
            continue
        payloads.append((f.filename, data))

    return await run_in_threadpool(process_upload, payloads, errors)


@app.get("/search")
def search(q: str = Query(..., min_length=1, max_length=300), k: int = Query(12, ge=1, le=50)):
    with lock:
        if not items:
            return {"query": q, "results": []}
        current_emb, current_items = emb, list(items)
    qv = txt_model.encode(q, normalize_embeddings=True)
    scores = current_emb @ qv
    top = np.argsort(-scores)[:k]
    return {
        "query": q,
        "results": [
            {
                "file": current_items[i]["file"],
                "original": current_items[i]["original"],
                "score": round(float(scores[i]), 4),
                "url": f"/images/{current_items[i]['file']}",
            }
            for i in top
        ],
    }