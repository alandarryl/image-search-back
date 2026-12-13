# Image Search : recherche d'images par description

Application qui retrouve une image à partir d'une **description en langage naturel**
(« un chien sur la plage », « une forêt enneigée », « un coucher de soleil sur l'océan »),
sans tags ni noms de fichiers. Tout tourne **en local** : tes images ne quittent pas ta machine.

> **État du projet** : le backend (API FastAPI) est fonctionnel et testé.
> Le front Next.js, l'authentification et le déploiement sont prévus (voir la [feuille de route](#feuille-de-route)).

---

## Sommaire

1. [Fonctionnalités actuelles](#fonctionnalités-actuelles)
2. [Comment ça marche](#comment-ça-marche)
3. [Architecture du projet](#architecture-du-projet)
4. [Installation](#installation)
5. [Lancer l'API](#lancer-lapi)
6. [Utiliser l'API](#utiliser-lapi)
7. [Résultats des expériences](#résultats-des-expériences)
8. [Choix techniques](#choix-techniques)
9. [Limites connues](#limites-connues)
10. [Confidentialité et sécurité](#confidentialité-et-sécurité)
11. [Feuille de route](#feuille-de-route)
12. [Dépannage](#dépannage)

---

## Fonctionnalités actuelles

- **Upload et indexation** d'images (jusqu'à 50 fichiers par envoi, 15 Mo maximum chacun).
- **Recherche par description en français** (et en anglais) : l'API renvoie les images les plus proches, avec un score.
- **Persistance** : l'index est sauvegardé dans `data/` et rechargé au redémarrage.
- **Respect de la vie privée** : chaque image est réencodée en JPEG, ce qui supprime les métadonnées EXIF (position GPS, appareil, date).
- **Aucun GPU requis** : testé sur un simple CPU Intel.
- **Documentation interactive** générée automatiquement sur `/docs`.

---

## Comment ça marche

### Le principe : les embeddings

Un ordinateur ne « comprend » pas une image ou une phrase, mais on peut les transformer en une
liste de nombres (un **vecteur**, ici de 512 nombres) qui capture leur sens. Deux contenus
qui se ressemblent par le sens donnent des vecteurs proches.

Le modèle **CLIP** a été entraîné sur des millions de paires image/légende. Il place
**les images et les textes dans le même espace** : le vecteur de la phrase « un chien sur la plage »
est proche des vecteurs de photos de chiens sur une plage.

### Le déroulement

```
 INDEXATION (une fois par image)            RECHERCHE (à chaque requête)

 image ──► CLIP (image) ──► vecteur         "un chien sur la plage"
              │                                       │
              ▼                                       ▼
     stocké dans data/                   CLIP multilingue (texte) ──► vecteur
     (embeddings.npy + index.json)                    │
                                                      ▼
                                   similarité cosinus avec tous les vecteurs
                                                      │
                                                      ▼
                                      images triées par score décroissant
```

1. **Indexation** : chaque image est convertie en vecteur, normalisé (longueur 1), et stockée.
2. **Recherche** : la description est convertie en vecteur par le modèle texte, puis comparée à tous les vecteurs d'images par **similarité cosinus** (un simple produit scalaire, car les vecteurs sont normalisés).
3. **Résultat** : les `k` images les plus proches, avec leur score.

### Pourquoi deux modèles ?

- `clip-ViT-B-32` encode les **images**.
- `clip-ViT-B-32-multilingual-v1` encode les **textes** dans le même espace que CLIP, mais comprend le français et de nombreuses autres langues.

Le CLIP d'origine comprend très mal le français (voir [résultats](#résultats-des-expériences)), d'où ce modèle texte dédié.

### Comprendre les scores

Avec CLIP, les scores de similarité sont **faibles même pour de bons résultats**, typiquement entre
0,20 et 0,35. Ce qui compte, c'est **l'écart entre le premier résultat et les suivants** : un saut net
(par exemple 0,33 puis 0,24) indique un vrai match, des scores plats indiquent qu'aucune image ne correspond.
L'API renvoie toujours les `k` « moins mauvais » résultats, même s'ils sont sans rapport.

---

## Architecture du projet

```
image-search/
├── backend/
│   └── main.py            # API FastAPI (/health, /index, /search)
├── experiments/           # Scripts d'évaluation et de benchmark
│   ├── poc.py             # preuve de concept en ligne de commande
│   ├── eval.py            # précision par catégorie (FR vs EN)
│   ├── eval2.py           # CLIP vs descriptions VLM vs hybride
│   ├── describe.py        # génère des descriptions via Ollama
│   └── bench_describe.py  # mesure le temps par image du VLM
├── images/                # images uploadées (ignoré par Git)
├── data/                  # index et embeddings (ignoré par Git)
├── requirements.txt
└── README.md
```

Stockage : pour quelques centaines à quelques milliers d'images, **pas besoin de base de données vectorielle**.
Un tableau numpy (`embeddings.npy`) et un fichier JSON (`index.json`) suffisent, et la recherche reste instantanée.

---

## Installation

### Prérequis

- **Python 3.10 ou plus** (testé en 3.12)
- ~3 Go d'espace disque (PyTorch et les modèles)
- ~2 Go de RAM libres pour les deux modèles CLIP
- Aucun GPU nécessaire

### Étapes

**Windows (PowerShell)**

```powershell
git clone https://github.com/alandarryl/image-search.git
cd image-search
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Si PowerShell refuse d'exécuter le script d'activation :

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

(Cette commande ne vaut que pour la fenêtre en cours.)

**Linux / macOS**

```bash
git clone https://github.com/alandarryl/image-search.git
cd image-search
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Le **premier lancement télécharge les modèles** (~1,1 Go au total) dans le cache Hugging Face.
Les lancements suivants sont rapides.

---

## Lancer l'API

Depuis la **racine du projet**, avec le venv activé :

```bash
uvicorn backend.main:app --port 8000
```

Attends `Application startup complete`, puis ouvre **http://localhost:8000/docs** pour tester
l'API depuis le navigateur.

---

## Utiliser l'API

### `GET /health`

Vérifie que le service tourne et indique le nombre d'images indexées.

```json
{ "status": "ok", "images": 50 }
```

### `POST /index`

Envoie une ou plusieurs images (`multipart/form-data`, champ `files`).

```bash
curl -X POST http://localhost:8000/index \
  -F "files=@photo1.jpg" -F "files=@photo2.png"
```

Réponse :

```json
{ "indexed": 2, "errors": [], "total": 52 }
```

- Maximum **50 fichiers** par requête, **15 Mo** par fichier.
- Les fichiers invalides ou trop gros sont listés dans `errors`, les autres sont indexés.
- Sur CPU, compte environ 0,4 s par image.

### `GET /search`

| Paramètre | Type | Description |
|-----------|------|-------------|
| `q` | texte (1 à 300 caractères) | description recherchée |
| `k` | entier (1 à 50, défaut 12) | nombre de résultats |

```bash
curl "http://localhost:8000/search?q=un%20chien%20sur%20la%20plage&k=5"
```

Réponse :

```json
{
  "query": "un chien sur la plage",
  "results": [
    {
      "file": "3f9c...e1.jpg",
      "original": "dog_08.jpg",
      "score": 0.3271,
      "url": "/images/3f9c...e1.jpg"
    }
  ]
}
```

Pour afficher une image : `http://localhost:8000` + `url`.

---

## Résultats des expériences

Avant de construire l'application, plusieurs approches ont été comparées sur un jeu de **50 images**
(chiens, chats, oiseaux, océans, forêts, montagnes, visages). Les scripts sont dans `experiments/`.

| Méthode | hit@1 | recall@5 |
|---------|-------|----------|
| **CLIP seul (images)** | **0,87** | **0,96** |
| Descriptions générées par un VLM (texte) | 0,80 | 0,88 |
| Hybride (fusion RRF des deux) | 0,80 | 0,96 |

*hit@1 : le premier résultat est correct. recall@5 : part des images attendues présentes dans les 5 premiers.*

### Ce qu'on en retient

- **CLIP seul suffit** à cette échelle, et c'est de loin le plus simple et le plus rapide.
- **Le CLIP d'origine est mauvais en français**, d'où le modèle texte multilingue (score moyen de 0,64 avec le modèle multilingue contre 0,49 avec le CLIP d'origine sur une première série de requêtes).
- **Générer des descriptions avec un VLM local est trop lent sur CPU** : environ **160 s par image** avec `qwen2.5vl:3b` via Ollama (soit ~45 h pour 1 000 images), contre ~0,4 s par image pour CLIP. Cette approche est donc écartée du MVP.

### Précautions sur ces chiffres

- Le jeu de test est **petit** : une image de différence change les moyennes de plusieurs points. Ces résultats donnent une tendance, pas une preuve.
- La vérité terrain de la comparaison CLIP/descriptions a été construite à partir des descriptions du VLM, ce qui **avantage** cette méthode. Qu'elle ne gagne pas malgré cela est un signal en faveur de CLIP.
- Les noms de fichiers du jeu de test (`angry_face_*`, `sad_face_*`...) ne reflètent pas toujours le contenu réel. Les premiers scores sur les émotions étaient donc faussés, et ont été corrigés à partir du contenu réel des images.

---

## Choix techniques

| Choix | Raison |
|-------|--------|
| **FastAPI** | Rapide, typé, documentation `/docs` automatique |
| **CLIP via sentence-transformers** | Un seul modèle pour images et texte, tourne sur CPU |
| **Modèle texte multilingue** | Requêtes en français de bonne qualité |
| **numpy + JSON** plutôt qu'une base vectorielle | Suffisant jusqu'à quelques milliers d'images, zéro dépendance |
| **Réencodage JPEG à l'upload** | Supprime l'EXIF (GPS) et uniformise les formats |
| **Noms de fichiers aléatoires (UUID)** | Évite les collisions et les noms imprévisibles venus de l'utilisateur |
| **Verrou sur l'index** | Évite les corruptions si plusieurs requêtes écrivent en même temps |

---

## Limites connues

- **Précision sur les détails fins** : CLIP reconnaît bien les scènes et objets (chien, forêt, coucher de soleil), moins bien les petits détails (« un homme avec une casquette ») et les émotions subtiles.
- **Texte dans les images** : CLIP lit mal le texte écrit dans une image. Un OCR serait nécessaire.
- **Toujours des résultats** : la recherche renvoie les `k` meilleurs, même sans rapport. Un seuil de score reste à ajouter.
- **Pas d'authentification ni de quotas** : l'API est conçue pour un usage local.
- **Pas de suppression d'images** ni de détection de doublons pour l'instant.
- **Recherche exhaustive** : le temps de recherche croît avec le nombre d'images. Très rapide jusqu'à quelques dizaines de milliers, une base vectorielle deviendrait utile au-delà.

---

## Confidentialité et sécurité

- **Tout reste local** : aucune image, aucun texte n'est envoyé à un service tiers.
- Les métadonnées **EXIF sont supprimées** à l'upload.
- Le CORS n'autorise que `http://localhost:3000` (le futur front).
- ⚠️ **Ne pas exposer cette API sur Internet en l'état** : elle n'a ni authentification, ni quotas, ni limitation de débit.
- Le dossier `images/` et `data/` sont exclus de Git. Ne publie jamais tes photos personnelles.

---

## Feuille de route

- [x] Preuve de concept en ligne de commande
- [x] Évaluation comparée (CLIP, descriptions VLM, hybride)
- [x] API FastAPI : `/index`, `/search`, `/health`
- [ ] **Front Next.js** : barre de recherche, dépôt d'images, grille de résultats
- [ ] Seuil de score (« aucun résultat » plutôt que du bruit)
- [ ] Suppression d'images et détection de doublons
- [ ] Stockage Supabase (Postgres + pgvector) et isolation par utilisateur
- [ ] Authentification : invité anonyme, connexion GitHub/Google, mode démo
- [ ] Quotas par utilisateur et suppression automatique des données invités
- [ ] Options : OCR, descriptions via API externe, recherche par image

---

## Dépannage

**`source .venv/bin/activate` ne marche pas sous Windows**
Cette commande est pour Linux/macOS. Sous PowerShell : `.venv\Scripts\Activate.ps1`.

**`ValueError: matmul: ... size 512 is different from 0`**
Aucune image n'a été trouvée : le tableau d'embeddings est vide. Vérifie que les images sont bien dans le dossier attendu, et supprime `embeddings.npy` / `data/` avant de réindexer.

**Avertissement « symlinks » de Hugging Face sous Windows**
Sans conséquence : le cache fonctionne, il occupe juste un peu plus de place. Active le mode développeur de Windows pour le supprimer.

**Avertissement « unauthenticated requests to the HF Hub »**
Sans conséquence. Un token Hugging Face (`HF_TOKEN`) augmente seulement les limites de téléchargement.

**Le premier lancement est long**
Les modèles (~1,1 Go) sont téléchargés une seule fois.

**`404` sur `/` ou `/favicon.ico`**
Normal : l'API n'a pas de page d'accueil. Utilise `/docs`.