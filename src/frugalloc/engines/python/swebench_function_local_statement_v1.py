"""Local statement retrieval used by function-level coarse ranking."""

from __future__ import annotations

from collections import Counter, defaultdict

from probe_llm_behavior_seeds_v1 import identifier_terms
from swebench_multilevel_retrieval_v25 import _bm25


SKIP_KINDS = {"Import", "ImportFrom", "Pass", "Global", "Nonlocal"}
COMPOUND_KINDS = {
    "If", "For", "AsyncFor", "While", "Try", "With", "AsyncWith", "Match",
}


def statement_documents(bundle, allowed: set[int]):
    """Build one compact BM25 document per executable statement."""
    documents: dict[int, Counter[str]] = {}
    owners: dict[int, int] = {}
    texts: dict[int, str] = {}
    document_id = 0
    for graph in bundle.local_graphs:
        if graph.method_index not in allowed:
            continue
        for node_id, text in graph.statement_text.items():
            kind = str(graph.nodes[node_id][0])
            if kind in SKIP_KINDS:
                continue
            compact = " ".join(str(text).split())
            if not compact or compact.startswith(("'''", '\"\"\"')):
                continue
            # Compound AST nodes may contain the complete nested body.  Only
            # their header is local evidence; nested statements are indexed
            # independently below.
            if kind in COMPOUND_KINDS:
                compact = compact.split(":", 1)[0] + ":"
            tokens = Counter(identifier_terms(compact))
            for name in graph.definitions.get(node_id, ()):
                tokens.update(identifier_terms(name))
            for name in graph.uses.get(node_id, ()):
                tokens.update(identifier_terms(name))
            if not tokens:
                continue
            documents[document_id] = tokens
            owners[document_id] = graph.method_index
            texts[document_id] = compact[:240]
            document_id += 1
    return documents, owners, texts


def local_statement_method_scores(bundle, allowed: set[int], query: list[str]):
    """Return max local-statement BM25 per method and auditable best matches."""
    documents, owners, texts = statement_documents(bundle, allowed)
    statement_scores, terms = _bm25(documents, query) if query else ({}, {})
    method_scores: dict[int, float] = defaultdict(float)
    best: dict[int, dict] = {}
    for document_id, score in statement_scores.items():
        method_index = owners[document_id]
        if score <= method_scores[method_index]:
            continue
        method_scores[method_index] = float(score)
        best[method_index] = {
            "score": float(score),
            "statement": texts[document_id],
            "terms": terms.get(document_id, []),
        }
    return dict(method_scores), best, len(documents)
