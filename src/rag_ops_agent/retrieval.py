# Copyright 2026 Zeta4Lab
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_가-힣]+")


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_PATTERN.findall(text)]


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class SearchHit:
    document: Document
    score: float
    lexical_rank: int | None = None
    vector_rank: int | None = None


class HashEmbedding:
    """Dependency-free demo embeddings. Replace this with a real embedding provider."""

    def __init__(self, dimensions: int = 256) -> None:
        self.dimensions = dimensions

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for token in tokenize(text):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]


class HybridRetriever:
    """In-memory BM25 + vector retrieval combined with reciprocal-rank fusion."""

    def __init__(
        self,
        documents: Iterable[Document],
        *,
        embedding: HashEmbedding | None = None,
        rrf_k: int = 60,
    ) -> None:
        self.documents = list(documents)
        self.embedding = embedding or HashEmbedding()
        self.rrf_k = rrf_k
        self._tokens = [tokenize(document.text) for document in self.documents]
        self._doc_frequencies = self._build_document_frequencies(self._tokens)
        self._average_length = (
            sum(len(tokens) for tokens in self._tokens) / len(self._tokens)
            if self._tokens
            else 0.0
        )
        self._embeddings = [
            self.embedding.embed(f"{document.title}\n{document.text}")
            for document in self.documents
        ]

    @staticmethod
    def _build_document_frequencies(token_lists: list[list[str]]) -> Counter[str]:
        frequencies: Counter[str] = Counter()
        for tokens in token_lists:
            frequencies.update(set(tokens))
        return frequencies

    def _bm25(self, query: str) -> list[float]:
        query_tokens = tokenize(query)
        total_documents = len(self.documents)
        scores: list[float] = []
        for tokens in self._tokens:
            counts = Counter(tokens)
            score = 0.0
            for token in query_tokens:
                frequency = counts[token]
                if not frequency:
                    continue
                document_frequency = self._doc_frequencies[token]
                inverse_document_frequency = math.log(
                    1 + (total_documents - document_frequency + 0.5) / (document_frequency + 0.5)
                )
                length_ratio = len(tokens) / self._average_length if self._average_length else 0.0
                denominator = frequency + 1.5 * (1 - 0.75 + 0.75 * length_ratio)
                score += inverse_document_frequency * (frequency * 2.5) / denominator
            scores.append(score)
        return scores

    @staticmethod
    def _cosine(left: list[float], right: list[float]) -> float:
        return sum(a * b for a, b in zip(left, right, strict=True))

    def search(self, query: str, *, limit: int = 4) -> list[SearchHit]:
        if not query.strip() or not self.documents or limit < 1:
            return []

        lexical_scores = self._bm25(query)
        query_vector = self.embedding.embed(query)
        vector_scores = [self._cosine(query_vector, vector) for vector in self._embeddings]

        lexical_order = sorted(
            range(len(self.documents)), key=lambda index: lexical_scores[index], reverse=True
        )
        vector_order = sorted(
            range(len(self.documents)), key=lambda index: vector_scores[index], reverse=True
        )
        lexical_ranks = {index: rank for rank, index in enumerate(lexical_order, start=1)}
        vector_ranks = {index: rank for rank, index in enumerate(vector_order, start=1)}

        fused: list[SearchHit] = []
        for index, document in enumerate(self.documents):
            lexical_rank = lexical_ranks[index]
            vector_rank = vector_ranks[index]
            score = 1 / (self.rrf_k + lexical_rank) + 1 / (self.rrf_k + vector_rank)
            fused.append(
                SearchHit(
                    document=document,
                    score=score,
                    lexical_rank=lexical_rank,
                    vector_rank=vector_rank,
                )
            )
        return sorted(fused, key=lambda hit: hit.score, reverse=True)[:limit]


def load_markdown_documents(directory: Path) -> list[Document]:
    if not directory.exists():
        return []
    documents: list[Document] = []
    for path in sorted(directory.rglob("*.md")):
        text = path.read_text(encoding="utf-8")
        title = next(
            (
                line.removeprefix("# ").strip()
                for line in text.splitlines()
                if line.startswith("# ")
            ),
            path.stem.replace("-", " ").title(),
        )
        documents.append(
            Document(
                id=path.relative_to(directory).as_posix(),
                title=title,
                text=text,
                metadata={"source": path.relative_to(directory).as_posix()},
            )
        )
    return documents
