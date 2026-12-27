"""Optional local PDF embedding cache. The application supplies every vector."""
from functools import lru_cache
from hashlib import sha256
from threading import RLock

import numpy as np
from fastapi import HTTPException

_lock = RLock()


@lru_cache(maxsize=1)
def _client(path):
    import chromadb
    from chromadb.config import Settings
    return chromadb.PersistentClient(path=path, settings=Settings(anonymized_telemetry=False))


def _collection(path, model):
    # One vector space per model. No implicit Chroma embedding model or downloads.
    return _client(path).get_or_create_collection(
        name="lens-v1-" + sha256(model.encode()).hexdigest(), embedding_function=None)


def load_or_embed(path, model, raw, chunks, encode):
    """Keep the original passage order even if Chroma returns rows out of order."""
    key = sha256(raw).hexdigest()
    ids = [f"{key}-{i}" for i in range(len(chunks))]
    fingerprints = [sha256(text.encode()).hexdigest() for _, text in chunks]
    with _lock:
        try:
            collection = _collection(path, model)
            found = collection.get(where={"pdf": key}, include=["embeddings", "metadatas"])
            rows = {uid: (meta["text_hash"], vector) for uid, meta, vector in
                    zip(found["ids"], found["metadatas"], found["embeddings"] if found["ids"] else [])}
            if len(rows) == len(ids) and all(
                    uid in rows and rows[uid][0] == h for uid, h in zip(ids, fingerprints)):
                return np.vstack([rows[uid][1] for uid in ids]), "reused", (path, model, key)
        except Exception as exc:
            raise HTTPException(503, "Cannot read ChromaDB. Check installation and CHROMA_DIR permissions.") from exc

        vectors = np.asarray(encode(), dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(ids) or not np.isfinite(vectors).all():
            raise ValueError("Invalid embedding batch")
        metadata = [dict(pdf=key, page=page, position=i, text_hash=fingerprints[i])
                    for i, (page, _) in enumerate(chunks)]
        try:
            if rows:
                collection.delete(where={"pdf": key})
            collection.upsert(ids=ids, embeddings=vectors.tolist(), metadatas=metadata)
        except Exception as exc:
            raise HTTPException(503, "Cannot save PDF vectors to ChromaDB. Check storage and model dimensions.") from exc
        return vectors, "saved", (path, model, key)


def remove(ref):
    path, model, key = ref
    with _lock:
        try:
            _collection(path, model).delete(where={"pdf": key})
        except Exception as exc:
            raise HTTPException(503, "Could not delete the saved PDF vectors.") from exc


def remove_document(path, digest):
    """Clear this PDF across Project Lens embedding models, including old models."""
    with _lock:
        try:
            client = _client(path)
            for collection in client.list_collections():
                if collection.name.startswith("lens-v1-"):
                    client.get_collection(collection.name, embedding_function=None).delete(
                        where={"pdf": digest})
        except Exception as exc:
            raise HTTPException(503, "Could not clear saved vectors. The PDF remains in the library.") from exc
