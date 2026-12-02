# backend/search_engine.py
"""Workspace-bounded retrieval and LLM fallback orchestration."""

import logging
import re
from datetime import datetime
from typing import Any, Dict, Iterator, List, Optional

from .embeddings import EmbeddingGenerator
from .vector_db import VectorDatabase, VectorDBError
from .qa_engine import QAEngine

try:
    from config import (
        DEFAULT_TOP_K, DEFAULT_SIMILARITY_THRESHOLD,
        PRIMARY_MODEL, SECONDARY_MODEL, DEFAULT_WORKSPACE_NAME,
    )
except ImportError:
    DEFAULT_TOP_K = 12
    DEFAULT_SIMILARITY_THRESHOLD = 0.25
    PRIMARY_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"
    SECONDARY_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
    DEFAULT_WORKSPACE_NAME = "Default"

logger = logging.getLogger("smartdocs.search")


class SearchEngine:
    def __init__(
        self,
        model: str = PRIMARY_MODEL,
        workspace: str = DEFAULT_WORKSPACE_NAME,
    ):
        self.embedding_generator = EmbeddingGenerator()
        self.vector_db = VectorDatabase(workspace=workspace)
        self.qa_engine = QAEngine(model=model)
        # preferred_model is the model explicitly selected by the user. The
        # active model may temporarily change during a fallback attempt.
        self.preferred_model = model
        self.active_model = model
        self.active_workspace = workspace

    # ── Workspace / model management ─────────────────────────────────────────

    def switch_workspace(self, workspace: str) -> None:
        if workspace != self.active_workspace:
            self.vector_db.set_workspace(workspace)
            self.active_workspace = workspace
            self.qa_engine.clear_memory()
            logger.info("SearchEngine workspace switched to '%s'", workspace)

    def switch_model(self, new_model: str) -> None:
        if not new_model:
            raise ValueError("A model name is required.")
        if new_model != self.active_model:
            self.qa_engine.switch_model(new_model)
            self.active_model = new_model
        # Commit the user's preference only after the QA engine switched.
        self.preferred_model = new_model

    def _restore_preferred_model(self) -> None:
        if self.active_model != self.preferred_model:
            try:
                self.qa_engine.switch_model(self.preferred_model)
                self.active_model = self.preferred_model
            except Exception as exc:
                # The caller can still try the preferred model inside the
                # protected tier loop or fall back to the configured secondary.
                logger.warning("Could not restore preferred model '%s': %s", self.preferred_model, exc)

    def _secondary_model(self) -> Optional[str]:
        for candidate in (SECONDARY_MODEL, PRIMARY_MODEL):
            if candidate and candidate != self.preferred_model:
                return candidate
        return None

    def _no_results(
        self,
        required_sources: Optional[List[str]] = None,
        missing_sources: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        required_sources = list(required_sources or [])
        missing_sources = list(missing_sources or required_sources)
        answer = (
            "I could not find relevant information in the "
            f"**{self.active_workspace}** workspace. "
            "Try lowering the similarity threshold or check the selected documents."
        )
        if missing_sources:
            answer += (
                "\n\nRelevant passages could not be retrieved from: "
                + ", ".join(missing_sources)
                + "."
            )
        return {
            "answer": answer,
            "citations": [],
            "retrieved_chunks": [],
            "context_chunks": [],
            "retrieval_diagnostics": {
                "retrieved_count": 0,
                "source_count": 0,
                "source_counts": {},
                "average_relevance_score": None,
                "highest_relevance_score": None,
            },
            "quality_check_passed": False,
            "citation_validation_passed": False,
            "source_coverage_passed": not required_sources,
            "required_sources": required_sources,
            "missing_sources": missing_sources,
            "no_results": True,
            "fallback_used": False,
            "fallback_tier": 0,
            "model_used": self.preferred_model,
            "workspace": self.active_workspace,
            "retrieved_chunks": [],
            "context_chunks": [],
            "context_trace_available": False,
            "source_distribution": {},
            "retrieval_diagnostics": {
                "retrieved_count": 0,
                "source_count": 0,
                "source_counts": {},
                "average_relevance_score": None,
                "highest_relevance_score": None,
                "lowest_relevance_score": None,
            },
        }

    # ── High-level RAG ─────────────────────────────────────────────────────────

    def ask(
        self,
        question: str,
        top_k: int = DEFAULT_TOP_K,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        filters: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        chunks, required_sources, missing_sources = self._search_with_source_coverage(
            query=question,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
            filters=filters,
            rerank=True,
        )
        if not chunks:
            return self._no_results(required_sources, missing_sources)

        primary_model = self.preferred_model
        try:
            if self.active_model != primary_model:
                self.qa_engine.switch_model(primary_model)
                self.active_model = primary_model
            result = self.qa_engine.generate_answer(
                question,
                chunks,
                required_sources=required_sources,
                missing_sources=missing_sources,
            )
            result.update({
                "fallback_used": False,
                "fallback_tier": 1,
                "workspace": self.active_workspace,
            })
            return self._attach_retrieval_metadata(result, chunks)
        except Exception as exc:
            tier1_error = str(exc)
            logger.warning("Tier 1 failed (%s): %s", primary_model, tier1_error)

        secondary = self._secondary_model()
        if secondary:
            try:
                logger.info("Tier 2: trying secondary model '%s'", secondary)
                self.qa_engine.switch_model(secondary)
                self.active_model = secondary
                result = self.qa_engine.generate_answer(
                    question,
                    chunks,
                    required_sources=required_sources,
                    missing_sources=missing_sources,
                )
                result.update({
                    "fallback_used": True,
                    "fallback_tier": 2,
                    "fallback_note": f"Primary model failed; answered by {secondary}.",
                    "workspace": self.active_workspace,
                })
                return self._attach_retrieval_metadata(result, chunks)
            except Exception as exc:
                tier2_error = str(exc)
                logger.error("Tier 2 failed (%s): %s", secondary, tier2_error)
        else:
            tier2_error = "No distinct secondary model is configured."

        self._restore_preferred_model()
        fallback = self._raw_chunk_fallback(
            question,
            chunks,
            f"Primary: {tier1_error}; Secondary: {tier2_error}",
            required_sources=required_sources,
            missing_sources=missing_sources,
        )
        return self._attach_retrieval_metadata(fallback, chunks)

    def stream_ask(
        self,
        question: str,
        top_k: int = DEFAULT_TOP_K,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        filters: Optional[Dict[str, Any]] = None,
    ) -> Iterator[Dict[str, Any]]:
        """Stream one model response and finalize it without a second LLM call."""
        chunks, required_sources, missing_sources = self._search_with_source_coverage(
            query=question,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
            filters=filters,
            rerank=True,
        )
        if not chunks:
            result = self._no_results(required_sources, missing_sources)
            result["done"] = True
            yield result
            return

        primary_model = self.preferred_model
        tier_errors = []
        candidates = [(1, primary_model, False)]
        secondary = self._secondary_model()
        if secondary:
            candidates.append((2, secondary, True))

        for tier, model_name, is_fallback in candidates:
            visible_parts = []
            try:
                self.qa_engine.switch_model(model_name)
                self.active_model = model_name
                for token in self.qa_engine.stream_answer(
                    question,
                    chunks,
                    required_sources=required_sources,
                    missing_sources=missing_sources,
                ):
                    visible_parts.append(token)
                    yield {"token": token, "done": False}

                result = self.qa_engine.finalize_answer(
                    question=question,
                    answer="".join(visible_parts),
                    retrieved_chunks=chunks,
                    required_sources=required_sources,
                    missing_sources=missing_sources,
                    context_chunks=self.qa_engine.get_last_context_chunks(),
                )
                result.update({
                    "fallback_used": is_fallback,
                    "fallback_tier": tier,
                    "workspace": self.active_workspace,
                })
                if is_fallback:
                    result["fallback_note"] = (
                        f"Primary model failed; answered by {model_name}."
                    )
                self._attach_retrieval_metadata(result, chunks)
                result["done"] = True
                yield result
                return
            except Exception as exc:
                message = str(exc)
                tier_errors.append(f"{model_name}: {message}")
                logger.warning("Tier %s stream failed (%s): %s", tier, model_name, message)
                if visible_parts:
                    yield {"reset": True, "done": False}

        self._restore_preferred_model()
        fallback = self._raw_chunk_fallback(
            question,
            chunks,
            " | ".join(tier_errors),
            required_sources=required_sources,
            missing_sources=missing_sources,
        )
        self._attach_retrieval_metadata(fallback, chunks)
        fallback["done"] = True
        yield fallback

    def _attach_retrieval_metadata(
        self, result: Dict[str, Any], chunks: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Attach ranked passages and compact, message-scoped retrieval metrics."""
        distribution = self.get_source_distribution(chunks)
        scores = []
        for chunk in chunks:
            try:
                value = chunk.get("relevance_score")
                if value is not None:
                    scores.append(float(value))
            except (TypeError, ValueError):
                continue
        result["source_distribution"] = distribution
        result["retrieved_chunks"] = chunks
        result["retrieval_diagnostics"] = {
            "retrieved_count": len(chunks),
            "source_count": len(distribution.get("counts", {})),
            "source_counts": dict(distribution.get("counts", {})),
            "average_relevance_score": round(sum(scores) / len(scores), 4) if scores else None,
            "highest_relevance_score": round(max(scores), 4) if scores else None,
            "lowest_relevance_score": round(min(scores), 4) if scores else None,
        }
        qa_engine = getattr(self, "qa_engine", None)
        if "context_chunks" not in result:
            getter = getattr(qa_engine, "get_last_context_chunks", None)
            result["context_chunks"] = getter() if callable(getter) else []
        result.setdefault(
            "context_trace_available",
            bool(getattr(qa_engine, "_last_context_trace_available", False)),
        )
        result.setdefault("workspace", self.active_workspace)
        return result

    def _raw_chunk_fallback(
        self,
        question: str,
        chunks: List[Dict],
        error_detail: str,
        required_sources: Optional[List[str]] = None,
        missing_sources: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        required_sources = list(required_sources or [])
        missing_sources = list(missing_sources or [])
        lines = [
            "⚠️ *Both AI models are currently unavailable. "
            "Here are the most relevant retrieved passages: *\n"
        ]
        citations = []
        chosen = []
        seen_ids = set()

        # In multi-document mode, show one passage from each requested source
        # before filling the remaining fallback slots by relevance.
        for source in required_sources:
            match = next(
                (
                    chunk for chunk in chunks
                    if self._normalise_source(chunk.get("source")) ==
                    self._normalise_source(source)
                ),
                None,
            )
            if match is not None:
                key = match.get("chunk_id") or (
                    self._normalise_source(match.get("source")),
                    match.get("page"),
                    match.get("chunk_index"),
                )
                if key not in seen_ids:
                    chosen.append(match)
                    seen_ids.add(key)

        for chunk in chunks:
            if len(chosen) >= max(3, len(required_sources)):
                break
            key = chunk.get("chunk_id") or (
                self._normalise_source(chunk.get("source")),
                chunk.get("page"),
                chunk.get("chunk_index"),
            )
            if key not in seen_ids:
                chosen.append(chunk)
                seen_ids.add(key)

        for index, chunk in enumerate(chosen, 1):
            source = chunk.get("source", "unknown")
            page = chunk.get("page", "?")
            lines.append(f"**[{index}] {source} — Page {page}**")
            lines.append(f"{chunk.get('text', '')[:400]}…\n")
            citations.append({"file": source, "page": page})
        if error_detail:
            lines.append(f"\n*Fallback details: {error_detail[:180]}*")

        retrieved_sources = {
            self._normalise_source(chunk.get("source"))
            for chunk in chunks if chunk.get("source")
        }
        cited_sources = {
            self._normalise_source(citation.get("file"))
            for citation in citations if citation.get("file")
        }
        missing = list(missing_sources)
        for source in required_sources:
            key = self._normalise_source(source)
            if key not in retrieved_sources or key not in cited_sources:
                if source not in missing:
                    missing.append(source)

        return {
            "answer": "\n".join(lines),
            "citations": citations,
            "quality_check_passed": False,
            "citation_validation_passed": bool(citations),
            "source_coverage_passed": not missing,
            "required_sources": required_sources,
            "missing_sources": missing,
            "fallback_used": True,
            "fallback_tier": 3,
            "fallback_note": "Both models failed — retrieved passages shown.",
            "model_used": "none",
            "workspace": self.active_workspace,
            "reasoning_trace": None,
        }

    @staticmethod
    def _normalise_source(value: Any) -> str:
        cleaned = str(value or "").replace("\\", "/").strip()
        return cleaned.rsplit("/", 1)[-1].casefold()

    # ── Core vector search ─────────────────────────────────────────────────────

    @staticmethod
    def _normalised_title_tokens(value: str) -> set:
        """Normalise a PDF filename/title or question fragment for source matching."""
        text = str(value or "").replace("\\", "/").rsplit("/", 1)[-1]
        text = re.sub(r"\.pdf$", "", text, flags=re.IGNORECASE)
        text = re.sub(r"['’]s\b", "s", text.casefold())
        ignored = {
            "the", "and", "of", "a", "an", "to", "in", "on",
            "book", "books", "document", "documents", "file", "files", "pdf",
        }
        return {
            token for token in re.findall(r"[a-z0-9]+", text)
            if token not in ignored and not token.isdigit()
        }

    @classmethod
    def _match_explicit_sources(cls, query: str, available_sources: List[str]) -> List[str]:
        """Find indexed filenames whose distinctive title words are named in a query."""
        query_tokens = cls._normalised_title_tokens(query)
        matched = []
        for source in available_sources:
            source_tokens = cls._normalised_title_tokens(source)
            if len(source_tokens) < 2:
                continue
            overlap = len(source_tokens & query_tokens)
            coverage = overlap / max(1, len(source_tokens))
            if overlap >= 2 and coverage >= 0.70:
                matched.append(source)
        return matched

    @staticmethod
    def _sources_from_filter(filters: Optional[Dict[str, Any]]) -> List[str]:
        """Read the app's exact source_file and source_file $in filter forms."""
        if not isinstance(filters, dict):
            return []
        value = filters.get("source_file")
        if isinstance(value, str) and value.strip():
            return [value]
        if isinstance(value, dict):
            values = value.get("$in")
            if isinstance(values, (list, tuple)):
                return list(dict.fromkeys(
                    str(item) for item in values if isinstance(item, str) and item.strip()
                ))
        return []

    @staticmethod
    def _has_multi_document_intent(query: str) -> bool:
        return bool(re.search(
            r"\b(compare|compares|compared|comparing|contrast|contrasts|"
            r"differences?|similarities|across|between|both|each|all documents|"
            r"all books|both books|both texts|two books|two documents|"
            r"these documents|these books)\b",
            str(query or ""),
            flags=re.IGNORECASE,
        ))

    @staticmethod
    def _filter_for_source(
        filters: Optional[Dict[str, Any]], source: str,
    ) -> Dict[str, Any]:
        """Combine existing non-source filters with one exact source constraint."""
        remaining = {
            key: value for key, value in (filters or {}).items()
            if key != "source_file"
        }
        source_clause = {"source_file": source}
        if not remaining:
            return source_clause
        return {"$and": [remaining, source_clause]}

    def _get_workspace_sources(self) -> List[str]:
        try:
            return list(self.vector_db.get_workspace_docs() or [])
        except Exception as exc:
            logger.warning("Could not list workspace sources for source-aware retrieval: %s", exc)
            return []

    def _candidate_rows(
        self,
        query_embedding: List[float],
        n_results: int,
        where: Optional[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        raw = self.vector_db.query_documents(
            query_embedding=query_embedding,
            n_results=n_results,
            where=where,
        )
        if not raw or not raw.get("ids") or not raw["ids"][0]:
            return []

        ids = raw["ids"][0]
        documents = (raw.get("documents") or [[]])[0]
        metadatas = (raw.get("metadatas") or [[]])[0]
        distances = (raw.get("distances") or [[]])[0]
        transformed = []
        for index, chunk_id in enumerate(ids):
            transformed.append({
                "id": chunk_id,
                "text": documents[index] if index < len(documents) else "",
                "metadata": metadatas[index] if index < len(metadatas) else {},
                "distance": distances[index] if index < len(distances) else None,
            })
        return transformed

    @staticmethod
    def _deduplicate_candidates(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        unique = []
        seen = set()
        for item in results:
            key = item.get("id")
            if key is None:
                metadata = item.get("metadata") or {}
                key = (
                    metadata.get("source_file"),
                    metadata.get("page_number"),
                    metadata.get("chunk_index"),
                    item.get("text", ""),
                )
            if key not in seen:
                seen.add(key)
                unique.append(item)
        return unique

    @classmethod
    def _select_source_balanced(
        cls,
        ranked_results: List[Dict[str, Any]],
        top_k: int,
        required_sources: List[str],
    ) -> List[Dict[str, Any]]:
        """Reserve relevant passages for every requested source, then fill by score."""
        if not required_sources:
            return ranked_results[:top_k]

        source_keys = {
            cls._normalise_source(source): source for source in required_sources
        }
        quota = max(1, min(3, top_k // max(1, len(required_sources))))
        selected = []
        selected_keys = set()

        for source_key in source_keys:
            source_items = [
                item for item in ranked_results
                if cls._normalise_source(
                    (item.get("metadata") or {}).get("source_file")
                ) == source_key
            ]
            for item in source_items[:quota]:
                item_key = item.get("id") or (
                    (item.get("metadata") or {}).get("source_file"),
                    (item.get("metadata") or {}).get("page_number"),
                    (item.get("metadata") or {}).get("chunk_index"),
                    item.get("text", ""),
                )
                if item_key not in selected_keys:
                    selected.append(item)
                    selected_keys.add(item_key)

        effective_top_k = max(top_k, len(source_keys))
        for item in ranked_results:
            if len(selected) >= effective_top_k:
                break
            item_key = item.get("id") or (
                (item.get("metadata") or {}).get("source_file"),
                (item.get("metadata") or {}).get("page_number"),
                (item.get("metadata") or {}).get("chunk_index"),
                item.get("text", ""),
            )
            if item_key not in selected_keys:
                selected.append(item)
                selected_keys.add(item_key)

        selected.sort(key=lambda item: item.get("relevance_score", 0.0), reverse=True)
        return selected[:effective_top_k]

    def _resolve_required_sources(
        self,
        query: str,
        filters: Optional[Dict[str, Any]],
    ) -> List[str]:
        selected_sources = self._sources_from_filter(filters)
        available_sources = selected_sources or self._get_workspace_sources()
        explicit_matches = self._match_explicit_sources(query, available_sources)

        # Exact source mentions are strongest evidence that the question needs
        # those documents. A compare/across/both question also needs all selected
        # sources, or all sources when the workspace contains exactly two PDFs.
        if len(explicit_matches) >= 2:
            return explicit_matches
        if self._has_multi_document_intent(query):
            if len(selected_sources) >= 2:
                return selected_sources
            if len(available_sources) == 2:
                return available_sources
        return []

    def _search_with_source_coverage(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        filters: Optional[Dict[str, Any]] = None,
        rerank: bool = True,
    ) -> tuple:
        top_k = int(top_k)
        threshold = float(similarity_threshold)
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("similarity_threshold must be between 0 and 1.")
        if filters is not None and not isinstance(filters, dict):
            raise ValueError("filters must be a metadata-filter dictionary.")

        required_sources = self._resolve_required_sources(query, filters)
        logger.info(
            "Search: %r | workspace='%s' | top_k=%s | threshold=%s | required_sources=%s%s",
            query, self.active_workspace, top_k, threshold, required_sources,
            f" | filter={filters}" if filters else "",
        )
        query_embedding = self.embedding_generator.generate_embedding(
            query, input_type="query",
        )
        candidate_count = max(top_k * 4, top_k)

        if required_sources:
            # Query each requested PDF independently so one large document cannot
            # crowd every other requested source out of the global nearest-neighbour list.
            candidates = []
            for source in required_sources:
                source_filter = self._filter_for_source(filters, source)
                try:
                    candidates.extend(self._candidate_rows(
                        query_embedding=query_embedding,
                        n_results=candidate_count,
                        where=source_filter,
                    ))
                except Exception as exc:
                    logger.warning(
                        "Source-scoped retrieval failed for '%s': %s", source, exc
                    )
            transformed = self._deduplicate_candidates(candidates)
        else:
            transformed = self._candidate_rows(
                query_embedding=query_embedding,
                n_results=candidate_count,
                where=filters,
            )

        if not transformed:
            return [], required_sources, list(required_sources)

        scored = self.calculate_relevance_score(transformed)
        filtered = self.filter_by_threshold(scored, threshold)
        if rerank:
            filtered = self.rerank_results(filtered)

        if required_sources:
            selected = self._select_source_balanced(filtered, top_k, required_sources)
            formatted = self.format_search_results(selected)
            retrieved_keys = {
                self._normalise_source(chunk.get("source")) for chunk in formatted
            }
            missing_sources = [
                source for source in required_sources
                if self._normalise_source(source) not in retrieved_keys
            ]
            return formatted, required_sources, missing_sources

        return self.format_search_results(filtered[:top_k]), [], []

    def search_similar_chunks(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        filters: Optional[Dict[str, Any]] = None,
        rerank: bool = True,
    ) -> List[Dict[str, Any]]:
        """Public retrieval method; also used by diagnostics and existing callers."""
        chunks, _, _ = self._search_with_source_coverage(
            query=query,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
            filters=filters,
            rerank=rerank,
        )
        return chunks

    def calculate_relevance_score(self, results: List[Dict]) -> List[Dict]:
        """Convert the exact Chroma distance into a monotonic similarity score."""
        metric = getattr(self.vector_db, "distance_space", "l2")
        scored = []
        for result in results:
            distance = result.get("distance")
            if distance is None:
                similarity = 0.0
            else:
                distance = float(distance)
                if metric in {"cosine", "ip"}:
                    similarity = max(-1.0, min(1.0, 1.0 - distance))
                else:  # Chroma's default/legacy squared-L2 distance.
                    similarity = 1.0 / (1.0 + max(0.0, distance))
            result["relevance_score"] = round(similarity, 4)
            scored.append(result)
        return scored

    @staticmethod
    def filter_by_threshold(results: List[Dict], threshold: float) -> List[Dict]:
        return [result for result in results if result.get("relevance_score", 0.0) >= threshold]

    @staticmethod
    def rerank_results(results: List[Dict]) -> List[Dict]:
        # Keep ranking consistent with the vector metric. A date boost could
        # reorder low-relevance passages ahead of genuinely closer matches.
        return sorted(results, key=lambda item: item.get("relevance_score", 0.0), reverse=True)

    def format_search_results(self, results: List[Dict]) -> List[Dict]:
        formatted = []
        for rank, result in enumerate(results, start=1):
            metadata = result.get("metadata") or {}
            formatted.append({
                "passage_id": f"P{rank:02d}",
                "rank": rank,
                "text": result.get("text", ""),
                "source": metadata.get("source_file"),
                "page": metadata.get("page_number"),
                "chunk_index": metadata.get("chunk_index"),
                "chunk_id": result.get("id") or metadata.get("chunk_id"),
                "relevance_score": result.get("relevance_score"),
                "distance": result.get("distance"),
                "workspace": metadata.get("workspace", self.active_workspace),
                "document_id": metadata.get("document_id"),
            })
        return formatted

    @staticmethod
    def get_source_distribution(retrieved_chunks: List[Dict]) -> Dict[str, Any]:
        counts: Dict[str, int] = {}
        for chunk in retrieved_chunks:
            source = chunk.get("source") or chunk.get("metadata", {}).get("source_file") or "Unknown"
            counts[source] = counts.get(source, 0) + 1
        total = sum(counts.values()) or 1
        percentages = {key: round(value / total * 100, 1) for key, value in counts.items()}
        return {"counts": counts, "percentages": percentages, "total_chunks": sum(counts.values())}
