"""Local hybrid retrieval. Only model weights are shared between sessions."""

import hashlib
import re
from collections import OrderedDict
from functools import lru_cache

import faiss
import numpy as np
from rank_bm25 import BM25Plus

from .documents import chunks

MIN_SIMILARITY = 0.38
SUMMARY = "Summarize the key findings"


@lru_cache(maxsize=1)
def encoder():
    from fastembed import TextEmbedding

    return TextEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")


def tokens(text):
    return re.findall(r"\w+", text.casefold())


class PassageIndex:
    def __init__(self, passages, embed):
        self.passages = passages
        texts = [text for _, _, text in passages]
        self.bm25 = BM25Plus([tokens(text) or [""] for text in texts])
        self.dense = None
        for start in range(0, len(texts), 64):
            vectors = np.asarray(
                list(embed(texts[start : start + 64])), dtype="float32"
            )
            faiss.normalize_L2(vectors)
            if self.dense is None:
                self.dense = faiss.IndexFlatIP(vectors.shape[1])
            self.dense.add(vectors)

    def ranked(self, query, vector, overview):
        similarity, ids = self.dense.search(vector, min(40, len(self.passages)))
        sims = dict(zip(ids[0], similarity[0]))
        words = tokens(query)
        scores = self.bm25.get_scores(words)
        # BM25Plus gives even non-matches a constant offset.
        floor = scores.min()
        lexical = [i for i in np.argsort(-scores)[:40] if scores[i] > floor]
        ranks = {idx: 1 / (60 + rank) for rank, idx in enumerate(ids[0], 1)}
        for rank, idx in enumerate(lexical, 1):
            ranks[idx] = ranks.get(idx, 0) + 1 / (60 + rank)
        candidates = []
        for idx, score in ranks.items():
            sim = sims.get(idx)
            if sim is None:
                sim = self.dense.reconstruct(int(idx)) @ vector[0]
            passage = self.passages[idx]
            exact = any(
                len(word) >= 5
                and any(c.isdigit() for c in word)
                and word in tokens(passage[2])
                for word in words
            )
            if overview or sim >= MIN_SIMILARITY or exact:
                candidates.append((score, float(sim), passage))
        return sorted(candidates, reverse=True)


class DocumentCache:
    """Bounded, session-owned LRU. Fingerprints invalidate same-name edits."""

    def __init__(self, capacity=8):
        if capacity < 1:
            raise ValueError("Cache capacity must be positive")
        self.indexes = OrderedDict()
        self.capacity = capacity

    def search(self, documents, query, limit=6, embed=None):
        encode = embed or encoder().embed
        indexes = []
        seen = set()
        names = set()
        for name, content in documents:
            digest = hashlib.sha256(content).digest()
            if digest in seen:
                continue
            seen.add(digest)
            if name in names:
                raise ValueError(
                    "Different PDFs have the same name. Rename one for clear citations."
                )
            names.add(name)
            key = (name, digest)
            if key not in self.indexes:
                self.indexes[key] = PassageIndex(chunks([(name, content)]), encode)
                if len(self.indexes) > self.capacity:
                    self.indexes.popitem(last=False)
            self.indexes.move_to_end(key)
            indexes.append(self.indexes[key])
        return search_indexes(indexes, query, encode, limit)


def search_indexes(indexes, query, encode, limit):
    vector = np.asarray(list(encode([query])), dtype="float32")
    faiss.normalize_L2(vector)
    overview = query == SUMMARY or bool(
        re.fullmatch(
            r"(summari[sz]e|compare|give an overview of) (?:(?:the|these|both|all|two|three|uploaded|attached) )*(pdfs?|documents?|reports?)\.?",
            query.strip(),
            re.IGNORECASE,
        )
    )
    ranked = [index.ranked(query, vector, overview) for index in indexes]
    # Reserve one slot per qualifying document before filling with more detail.
    best = sorted(
        (hits[0] for hits in ranked if hits), key=lambda hit: hit[1], reverse=True
    )
    extra = sorted((hit for hits in ranked for hit in hits[1:]), reverse=True)
    return [passage for _, _, passage in (best + extra)[:limit]]


def retrieve(passages, query, embed=None, limit=5):
    """Search already extracted text for offline evaluations."""
    if not passages:
        return []
    encode = embed or encoder().embed
    return search_indexes([PassageIndex(passages, encode)], query, encode, limit)
