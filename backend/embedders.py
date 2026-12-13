import os
from typing import Protocol

import numpy as np
from PIL import Image


class Embedder(Protocol):
    name: str   # identifiant stocké dans l'index
    dim: int

    def embed_images(self, images: list[Image.Image]) -> np.ndarray: ...
    def embed_text(self, text: str) -> np.ndarray: ...


def _normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


class LocalClip:
    name = "local-clip-vit-b-32"
    dim = 512

    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self._img = SentenceTransformer("clip-ViT-B-32")
        self._txt = SentenceTransformer("sentence-transformers/clip-ViT-B-32-multilingual-v1")

    def embed_images(self, images):
        return self._img.encode(images, batch_size=16, convert_to_numpy=True,
                                normalize_embeddings=True).astype(np.float32)

    def embed_text(self, text):
        return self._txt.encode(text, normalize_embeddings=True).astype(np.float32)


class RemoteEmbedder:
    """Squelette : à compléter avec la doc du fournisseur choisi."""
    name = "remote-xxx"      # à renseigner
    dim = 1024               # à renseigner selon le modèle

    def __init__(self):
        self.api_key = os.environ["EMBEDDER_API_KEY"]   # jamais dans le front ni dans Git

    def embed_images(self, images):
        # 1. réduire les images (ex. 512 px max) pour limiter coût et débit
        # 2. encoder en JPEG/base64, envoyer par lots, avec timeout et retry
        # 3. renvoyer _normalize(vecteurs)
        raise NotImplementedError

    def embed_text(self, text):
        raise NotImplementedError


def get_embedder() -> Embedder:
    kind = os.getenv("EMBEDDER", "local")
    if kind == "local":
        return LocalClip()
    if kind == "remote":
        return RemoteEmbedder()
    raise ValueError(f"EMBEDDER inconnu : {kind}")