import json
import re
import time
from typing import Any, Optional, TypedDict

from langgraph.graph import END, StateGraph
import numpy as np

from src.article_index import (
    article_content_hash,
    article_text_similarity,
    chunk_article_text,
    normalize_article_text,
)
from src.collectors import collect_competitor_articles, enrich_relevant_articles
from src.config import get_logger, settings
from src.database import IntelDatabase
from src.embeddings import cosine_similarities, embed_single, embed_texts, reciprocal_rank_fusion
from src.llm_client import LLMClient
from src.prompts import (
    EXTRACTION_SYSTEM_INSTRUCTION,
    GATE_SYSTEM_INSTRUCTION,
    QA_SYSTEM_INSTRUCTION,
    build_batch_gate_prompt,
    build_batch_extraction_prompt,
    build_daily_brief_prompt,
    build_extraction_prompt,
    build_qa_prompt,
    build_self_query_prompt,
)
from src.schemas import (
    ARANCA_SEGMENTS,
    BatchGateOutput,
    BatchAnalysisOutput,
    DailyBriefOutput,
    IntelEvent,
    LLMAnalysisOutput,
    RawArticle,
    SelfQueryFilter,
)
from src.security import canonicalize_url, wrap_untrusted_text

logger = get_logger(__name__)

_NUMBER_TOKEN_RE = re.compile(r"(?:\$|€|£|SAR|AED|INR|JPY)?\s*\d+(?:[.,]\d+)?%?")


class ScanState(TypedDict):
    run_type: str
    lookback_days: int
    force_baseline: bool
    run_id: int
    since_date: Optional[str]
    raw_articles: list[RawArticle]
    gated_articles: list[tuple[RawArticle, int, bool]]
    fetch_stats: dict[str, int]
    inserted_count: int
    duplicates_skipped: int
    errors: list[str]


def _normalize_segment(raw_segment: str) -> str:
    if raw_segment in ARANCA_SEGMENTS:
        return raw_segment
    lowered = (raw_segment or "").lower()
    for seg in ARANCA_SEGMENTS:
        if any(word in lowered for word in seg.lower().split()[:2]):
            return seg
    return "Market Intelligence & Competitive Benchmarking"


def _has_ungrounded_numbers(generated_text: str, source_text: str) -> bool:
    """Checks whether numeric claims in generated text appear anywhere in the source text."""
    gen_nums = {m.strip().lower() for m in _NUMBER_TOKEN_RE.findall(generated_text or "")}
    if not gen_nums:
        return False
    src_lower = (source_text or "").lower()
    for token in gen_nums:
        digits_only = re.sub(r"[^\d.]", "", token)
        if not digits_only or len(digits_only) == 4 and digits_only.startswith(("202", "201")):
            continue
        if token not in src_lower and digits_only not in src_lower:
            return True
    return False


def _build_event_embedding_text(event: IntelEvent) -> str:
    return (
        f"{event.company} ({event.region}) | {event.tracking_pillar} | "
        f"{event.aranca_segment} | {event.title} | {event.executive_summary}"
    )


def _node_collect(state: ScanState, db: IntelDatabase) -> dict[str, Any]:
    db.update_run_stage(state["run_id"], "Collecting competitor news")
    competitors = db.get_active_competitors()
    if not competitors:
        logger.warning("[Scan #%d | Collect] No active competitors found in watchlist; skipping collection.", state["run_id"])
        return {"raw_articles": [], "since_date": None}

    since_date = None if state["force_baseline"] else db.get_last_run_date()
    effective_lookback = state["lookback_days"] if state["force_baseline"] else settings.baseline_lookback_days

    comp_names = [c["name"] for c in competitors]
    logger.info(
        "[Scan #%d | Collect] Starting feed collection across %d active competitors (%s) | since_date=%s lookback_days=%d cap=%d.",
        state["run_id"],
        len(competitors),
        ", ".join(comp_names[:25]),
        since_date or "None (baseline lookback)",
        effective_lookback,
        settings.max_articles_per_run,
    )

    articles = collect_competitor_articles(
        competitors=competitors,
        since_date=since_date,
        lookback_days=effective_lookback,
        max_articles=settings.max_articles_per_run,
    )
    logger.info(
        "[Scan #%d | Collect] Complete: fetched=%d raw articles (since_date=%s).",
        state["run_id"],
        len(articles),
        since_date,
    )
    return {"raw_articles": articles, "since_date": since_date}


def _node_gate_and_dedupe(
    state: ScanState,
    db: IntelDatabase,
    llm: LLMClient,
) -> dict[str, Any]:
    db.update_run_stage(state["run_id"], "Checking relevance and duplicates")
    raw_articles = state.get("raw_articles", [])
    if not raw_articles:
        logger.info("[Scan #%d | Gate & Dedupe] No raw articles to screen.", state["run_id"])
        return {"gated_articles": [], "duplicates_skipped": 0}

    fresh_candidates: list[RawArticle] = []
    dupes_skipped = 0

    for art in raw_articles:
        canon_url = canonicalize_url(art.source_url)
        if not canon_url or db.is_url_seen(canon_url):
            dupes_skipped += 1
            continue
        fresh_candidates.append(art)

    if not fresh_candidates:
        logger.info(
            "[Scan #%d | Gate & Dedupe] Skipped all %d fetched articles (already seen by URL).",
            state["run_id"],
            len(raw_articles),
        )
        return {"gated_articles": [], "duplicates_skipped": dupes_skipped}

    logger.info(
        "[Scan #%d | Gate & Dedupe] Screening %d fresh articles (skipped %d already-seen URLs).",
        state["run_id"],
        len(fresh_candidates),
        dupes_skipped,
    )

    relevant_scored: list[tuple[RawArticle, int, bool]] = []
    batch_size = 12

    for start in range(0, len(fresh_candidates), batch_size):
        chunk = fresh_candidates[start : start + batch_size]
        lines = []
        for idx, item in enumerate(chunk):
            safe_title = wrap_untrusted_text(item.title, max_chars=250)
            safe_snip = wrap_untrusted_text(item.snippet, max_chars=500)
            lines.append(
                f"[{idx}] Company={item.company} | Region={item.region} | Date={item.published_date}\n"
                f"Title: {safe_title}\nSnippet: {safe_snip}"
            )

        gate_prompt = build_batch_gate_prompt(lines)
        gate_res = llm.generate_structured(
            prompt=gate_prompt,
            response_schema=BatchGateOutput,
            use_fast_model=True,
            system_instruction=GATE_SYSTEM_INSTRUCTION,
            temperature=0.0,
        )

        if not gate_res:
            for item in chunk:
                relevant_scored.append((item, 3, False))
            continue

        decision_map = {d.index: d for d in gate_res.decisions}
        for idx, item in enumerate(chunk):
            dec = decision_map.get(idx)
            if dec and dec.is_relevant and dec.materiality_score >= 2:
                relevant_scored.append((item, dec.materiality_score, True))
            elif dec:
                db.mark_url_seen(canonicalize_url(item.source_url))
                logger.debug(
                    "[Scan #%d | Gate] Filtered out company=%s title=%r reason=%s",
                    state["run_id"],
                    item.company,
                    item.title[:80],
                    dec.reason,
                )
            else:
                logger.warning(
                    "[Scan #%d | Gate] Missing decision for company=%s title=%r; routing to review.",
                    state["run_id"],
                    item.company,
                    item.title[:80],
                )
                relevant_scored.append((item, 3, False))

    existing_candidates = db.get_recent_candidate_embeddings(days_back=settings.baseline_lookback_days)
    deduped_items: list[tuple[RawArticle, int, bool]] = []
    semantic_dupes = 0

    if relevant_scored:
        candidate_texts = [
            f"{art.company}: {art.title} - {art.snippet[:300]}"
            for art, _, _ in relevant_scored
        ]
        candidate_vecs = embed_texts(candidate_texts)

        for (art, score, gate_succeeded), vec in zip(relevant_scored, candidate_vecs):
            same_company_pool = [
                (eid, emb)
                for eid, comp, _, emb in existing_candidates
                if comp.lower() == art.company.lower()
            ]
            if gate_succeeded and same_company_pool and vec:
                sims = cosine_similarities(vec, [emb for _, emb in same_company_pool])
                best_idx = int(max(range(len(sims)), key=lambda i: sims[i]))
                best_sim = sims[best_idx]
                best_eid = same_company_pool[best_idx][0]

                if best_sim >= settings.dedupe_similarity_threshold:
                    dupes_skipped += 1
                    semantic_dupes += 1
                    logger.info(
                        "[Scan #%d | Dedupe] Matched duplicate for %s to event_id=%d (similarity=%.3f).",
                        state["run_id"],
                        art.company,
                        best_eid,
                        best_sim,
                    )
                    deduped_items.append(
                        (
                            art.model_copy(update={"matched_event_id": best_eid}),
                            score,
                            gate_succeeded,
                        )
                    )
                    continue

            deduped_items.append((art, score, gate_succeeded))

    logger.info(
        "[Scan #%d | Gate & Dedupe] Complete: fresh=%d, candidates_for_extraction=%d, semantic_dupes=%d, ready_for_extraction=%d.",
        state["run_id"],
        len(fresh_candidates),
        len(relevant_scored),
        semantic_dupes,
        len(deduped_items),
    )
    return {"gated_articles": deduped_items, "duplicates_skipped": dupes_skipped}


def _node_enrich_articles(state: ScanState, db: IntelDatabase) -> dict[str, Any]:
    db.update_run_stage(state["run_id"], "Fetching article text")
    gated = state.get("gated_articles", [])
    if not gated:
        return {"gated_articles": [], "fetch_stats": {"fetch_attempted": 0, "fetch_succeeded": 0, "cap_fallback": 0}}
    enriched, fetch_stats = enrich_relevant_articles(gated)
    return {"gated_articles": enriched, "fetch_stats": fetch_stats}


def _chunk_article_for_scan(text: str, run_id: int) -> list[str]:
    try:
        return chunk_article_text(text)
    except Exception:
        logger.exception(
            "[Scan #%d | Chunking] Article chunking failed; retaining article text and continuing without chunks.",
            run_id,
        )
        return []


def _node_extract_and_store(
    state: ScanState,
    db: IntelDatabase,
    llm: LLMClient,
) -> dict[str, Any]:
    db.update_run_stage(state["run_id"], "Extracting and saving signals")
    gated = state.get("gated_articles", [])
    if not gated:
        logger.info("[Scan #%d | Extract & Store] No gated articles to extract.", state["run_id"])
        return {"inserted_count": 0}

    logger.info(
        "[Scan #%d | Extract & Store] Extracting structured insights & Aranca ideation for %d articles.",
        state["run_id"],
        len(gated),
    )

    aranca_ctx = db.get_aranca_context_summary(max_chars=2500)
    inserted = 0
    approved_cnt = 0
    pending_cnt = 0
    article_save_jobs: list[dict[str, Any]] = []
    known_contents = db.get_recent_article_contents(limit=1000)
    content_by_hash = {row["content_hash"]: row["normalized_text"] for row in known_contents}
    content_event_by_hash = {
        row["content_hash"]: int(row["event_id"])
        for row in known_contents
        if row.get("event_id") is not None
    }
    existing_hashes = set(content_by_hash)
    chunk_texts_by_hash: dict[str, list[str]] = {}
    duplicate_content_merges = 0
    duplicate_events_in_run = 0
    event_id_by_content_hash: dict[str, int] = {}
    pending_content_hashes: set[str] = set()
    analysis_tasks: list[dict[str, Any]] = []
    deferred_duplicate_jobs: list[dict[str, Any]] = []

    for art, gate_score, gate_succeeded in gated:
        publisher_url = art.publisher_url or art.source_url
        canon_url = canonicalize_url(publisher_url)
        if not canon_url:
            logger.warning(
                "[Scan #%d | Source] Invalid canonical publisher URL; source will not be persisted title=%r",
                state["run_id"],
                art.title[:80],
            )
            continue

        full_text = normalize_article_text(art.full_text or "")
        content_hash: Optional[str] = None
        stored_text: Optional[str] = None
        duplicate_match: Optional[dict[str, Any]] = None
        if full_text:
            candidate_hash = article_content_hash(full_text)
            content_hash = candidate_hash
            stored_text = full_text
            if candidate_hash in content_by_hash:
                duplicate_content_merges += 1
                stored_text = content_by_hash[candidate_hash]
                matching_event_id = content_event_by_hash.get(candidate_hash)
                if matching_event_id is not None:
                    art = art.model_copy(update={"matched_event_id": matching_event_id})
            elif len(full_text) >= 1200:
                best_similarity = 0.0
                best_match: Optional[tuple[str, str, Optional[int]]] = None
                for existing_hash, existing_text in content_by_hash.items():
                    if len(existing_text) < 1200:
                        continue
                    similarity = article_text_similarity(full_text, existing_text)
                    if similarity > best_similarity:
                        best_similarity = similarity
                        best_match = (
                            existing_hash,
                            existing_text,
                            content_event_by_hash.get(existing_hash),
                        )
                if best_match and best_similarity >= settings.article_duplicate_auto_merge_threshold:
                    content_hash, stored_text, matching_event_id = best_match
                    duplicate_content_merges += 1
                    if matching_event_id is not None:
                        art = art.model_copy(update={"matched_event_id": matching_event_id})
                    logger.info(
                        "[Scan #%d | Article dedupe] Auto-merged high-confidence copy similarity=%.3f title=%r",
                        state["run_id"],
                        best_similarity,
                        art.title[:80],
                    )
                elif best_match and best_similarity >= settings.article_duplicate_review_threshold:
                    existing_hash, _, existing_event_id = best_match
                    duplicate_match = {
                        "existing_content_hash": existing_hash,
                        "existing_event_id": existing_event_id or art.matched_event_id,
                        "similarity": best_similarity,
                    }
                    if duplicate_match["existing_event_id"] is not None:
                        art = art.model_copy(update={"matched_event_id": None})
                    logger.info(
                        "[Scan #%d | Article dedupe] Borderline copy queued for human review similarity=%.3f title=%r",
                        state["run_id"],
                        best_similarity,
                        art.title[:80],
                    )
            if content_hash not in content_by_hash:
                content_by_hash[content_hash] = full_text
                chunk_texts_by_hash[content_hash] = _chunk_article_for_scan(
                    full_text,
                    state["run_id"],
                )
            elif content_hash not in existing_hashes and content_hash not in chunk_texts_by_hash:
                chunk_texts_by_hash[content_hash] = _chunk_article_for_scan(
                    content_by_hash[content_hash],
                    state["run_id"],
                )

        article_job = {
            "event_id": art.matched_event_id,
            "canonical_url": canon_url,
            "original_url": art.original_url or art.source_url,
            "publisher_url": publisher_url,
            "title": art.title,
            "published_date": art.published_date,
            "source_type": art.source_type,
            "extraction_status": art.extraction_status,
            "extraction_error": art.extraction_error,
            "content_hash": content_hash,
            "normalized_text": stored_text,
            "duplicate_match": duplicate_match,
        }

        if art.matched_event_id is not None:
            article_save_jobs.append(article_job)
            db.append_additional_source(art.matched_event_id, canon_url)
            db.mark_url_seen(canonicalize_url(art.source_url))
            db.mark_url_seen(canon_url)
            continue
        if content_hash and content_hash in pending_content_hashes:
            deferred_duplicate_jobs.append(article_job)
            duplicate_events_in_run += 1
            continue
        if content_hash and content_hash in event_id_by_content_hash:
            event_id = event_id_by_content_hash[content_hash]
            db.append_additional_source(event_id, canon_url)
            article_job["event_id"] = event_id
            article_save_jobs.append(article_job)
            duplicate_events_in_run += 1
            db.mark_url_seen(canonicalize_url(art.source_url))
            db.mark_url_seen(canon_url)
            continue

        if content_hash:
            pending_content_hashes.add(content_hash)
        analysis_tasks.append({
            "article": art,
            "gate_score": gate_score,
            "gate_succeeded": gate_succeeded,
            "full_text": full_text,
            "article_job": article_job,
        })

    batch_size = max(1, settings.article_analysis_batch_size)
    batch_count = (len(analysis_tasks) + batch_size - 1) // batch_size
    for batch_number, batch_start in enumerate(range(0, len(analysis_tasks), batch_size), start=1):
        batch = analysis_tasks[batch_start : batch_start + batch_size]
        logger.info(
            "[Scan #%d | Batch analysis] Starting batch=%d/%d articles=%d titles=%s",
            state["run_id"],
            batch_number,
            batch_count,
            len(batch),
            [task["article"].title[:80] for task in batch],
        )
        batch_items = [
            {
                "company": task["article"].company,
                "region": task["article"].region,
                "title": task["article"].title,
                "published_date": task["article"].published_date,
                "text": task["full_text"] or task["article"].snippet,
            }
            for task in batch
        ]
        result = llm.generate_structured(
            prompt=build_batch_extraction_prompt(batch_items, aranca_context=aranca_ctx),
            response_schema=BatchAnalysisOutput,
            use_fast_model=False,
            system_instruction=EXTRACTION_SYSTEM_INSTRUCTION,
            temperature=0.1,
        )
        analyses_by_index: dict[int, Any] = {}
        if result:
            for analysis in result.analyses:
                if 0 <= analysis.index < len(batch) and analysis.index not in analyses_by_index:
                    analyses_by_index[analysis.index] = analysis
                else:
                    logger.warning(
                        "[Scan #%d | Extract] Ignoring duplicate or out-of-range batch analysis index=%s",
                        state["run_id"],
                        analysis.index,
                    )
        missing_indices = sorted(set(range(len(batch))) - set(analyses_by_index))
        logger.info(
            "[Scan #%d | Batch analysis] Completed batch=%d/%d returned=%d missing_indices=%s",
            state["run_id"],
            batch_number,
            batch_count,
            len(analyses_by_index),
            missing_indices,
        )

        for index, task in enumerate(batch):
            art = task["article"]
            article_job = task["article_job"]
            analysis = analyses_by_index.get(index)
            if not analysis and result:
                logger.warning(
                    "[Scan #%d | Extract] Missing batch result for company=%s title=%r; retrying individually.",
                    state["run_id"],
                    art.company,
                    art.title[:80],
                )
                logger.info(
                    "[Scan #%d | Batch analysis] Individual retry index=%d batch=%d/%d",
                    state["run_id"],
                    index,
                    batch_number,
                    batch_count,
                )
                analysis = llm.generate_structured(
                    prompt=build_extraction_prompt(
                        company=art.company,
                        region=art.region,
                        title=art.title,
                        published_date=art.published_date,
                        snippet=task["full_text"] or art.snippet,
                        aranca_context=aranca_ctx,
                    ),
                    response_schema=LLMAnalysisOutput,
                    use_fast_model=False,
                    system_instruction=EXTRACTION_SYSTEM_INSTRUCTION,
                    temperature=0.1,
                )
            if not analysis:
                logger.warning(
                    "[Scan #%d | Extract] No valid analysis for company=%s title=%r; leaving eligible for retry.",
                    state["run_id"],
                    art.company,
                    art.title[:80],
                )
                article_save_jobs.append(article_job)
                continue

            segment = _normalize_segment(analysis.aranca_segment)
            source_blob = f"{art.title} {task['full_text'] or art.snippet}"
            combined_insight = f"{analysis.executive_summary} {analysis.strategic_implication}"
            ungrounded_num = _has_ungrounded_numbers(combined_insight, source_blob)
            if ungrounded_num:
                logger.info(
                    "[Scan #%d | Grounding] Unverified numeric claim detected for %s (%r); routing to PENDING_REVIEW.",
                    state["run_id"],
                    art.company,
                    art.title[:70],
                )

            review_status = (
                "APPROVED"
                if task["gate_succeeded"] and analysis.confidence >= 0.65
                and task["gate_score"] >= 3 and not ungrounded_num
                else "PENDING_REVIEW"
            )
            proposed_review_status = review_status
            duplicate_match = article_job["duplicate_match"]
            if duplicate_match and duplicate_match.get("existing_event_id") is not None:
                review_status = "PENDING_REVIEW"

            event = IntelEvent(
                company=art.company,
                region=art.region,
                title=art.title.strip(),
                tracking_pillar=analysis.tracking_pillar,
                aranca_segment=segment,
                published_date=art.published_date,
                source_url=article_job["publisher_url"],
                additional_sources=[],
                executive_summary=analysis.executive_summary.strip(),
                strategic_implication=analysis.strategic_implication.strip(),
                materiality_score=task["gate_score"],
                review_status=review_status,  # type: ignore[arg-type]
            )

            emb = embed_single(_build_event_embedding_text(event))
            event_id = db.insert_event(
                event=event,
                canonical_url=article_job["canonical_url"],
                embedding=emb,
            )
            is_new_event = event_id is not None
            if event_id is None:
                event_id = db.get_event_id_by_canonical_url(article_job["canonical_url"])
            if event_id is not None:
                if article_job["content_hash"]:
                    event_id_by_content_hash[article_job["content_hash"]] = event_id
                    content_event_by_hash[article_job["content_hash"]] = event_id
                if is_new_event:
                    inserted += 1
                    if review_status == "APPROVED":
                        approved_cnt += 1
                    else:
                        pending_cnt += 1
                else:
                    db.append_additional_source(event_id, article_job["canonical_url"])
                    duplicate_events_in_run += 1
                article_job["event_id"] = event_id
                article_job["proposed_review_status"] = proposed_review_status
                article_save_jobs.append(article_job)
                db.mark_url_seen(canonicalize_url(art.source_url))
                db.mark_url_seen(article_job["canonical_url"])

    for article_job in deferred_duplicate_jobs:
        event_id = event_id_by_content_hash.get(article_job["content_hash"])
        if event_id is not None:
            db.append_additional_source(event_id, article_job["canonical_url"])
            article_job["event_id"] = event_id
            db.mark_url_seen(article_job["original_url"])
            db.mark_url_seen(article_job["canonical_url"])
        article_save_jobs.append(article_job)

    pending_chunks: list[tuple[str, int, str]] = []
    for content_hash, chunks in chunk_texts_by_hash.items():
        if content_hash in existing_hashes:
            continue
        pending_chunks.extend((content_hash, idx, chunk) for idx, chunk in enumerate(chunks))
    embedding_started = time.perf_counter()
    try:
        embeddings = embed_texts([chunk for _, _, chunk in pending_chunks])
    except Exception:
        logger.exception(
            "[Scan #%d | Embedding] Article chunk embedding failed; storing text for lexical retrieval.",
            state["run_id"],
        )
        embeddings = [[] for _ in pending_chunks]
    logger.info(
        "[Scan #%d | Timing] stage=chunk_embedding elapsed_seconds=%.3f chunks=%d",
        state["run_id"],
        time.perf_counter() - embedding_started,
        len(pending_chunks),
    )
    chunks_by_hash: dict[str, list[tuple[str, list[float]]]] = {}
    for (content_hash, _, chunk), embedding in zip(pending_chunks, embeddings):
        chunks_by_hash.setdefault(content_hash, []).append((chunk, embedding))

    article_sources_saved = 0
    for job in article_save_jobs:
        event_id = job["event_id"]
        try:
            db.save_article_source(
                event_id=event_id,
                canonical_url=job["canonical_url"],
                original_url=job["original_url"],
                publisher_url=job["publisher_url"],
                title=job["title"],
                published_date=job["published_date"],
                source_type=job["source_type"],
                extraction_status=job["extraction_status"],
                extraction_error=job["extraction_error"],
                content_hash=job["content_hash"],
                normalized_text=job["normalized_text"],
                chunks=chunks_by_hash.get(job["content_hash"], []),
            )
            article_sources_saved += 1
            duplicate_match = job.get("duplicate_match")
            if (
                duplicate_match
                and event_id is not None
                and duplicate_match.get("existing_event_id") is not None
                and int(duplicate_match["existing_event_id"]) != int(event_id)
            ):
                db.create_article_duplicate_review(
                    candidate_event_id=int(event_id),
                    existing_event_id=int(duplicate_match["existing_event_id"]),
                    candidate_content_hash=job["content_hash"],
                    existing_content_hash=duplicate_match["existing_content_hash"],
                    similarity=float(duplicate_match["similarity"]),
                    proposed_review_status=job["proposed_review_status"],
                )
        except Exception:
            logger.exception(
                "[Scan #%d | Source] Article source persistence failed; continuing scan title=%r",
                state["run_id"],
                job["title"][:80],
            )

    logger.info(
        "[Scan #%d | Extract & Store] Complete: stored=%d new signals (APPROVED=%d, PENDING_REVIEW=%d), article_sources=%d, duplicate_contents=%d, new_chunks=%d.",
        state["run_id"],
        inserted,
        approved_cnt,
        pending_cnt,
        article_sources_saved,
        duplicate_content_merges,
        len(pending_chunks),
    )
    return {
        "inserted_count": inserted,
        "duplicates_skipped": int(state.get("duplicates_skipped", 0)) + duplicate_events_in_run,
        "article_sources_saved": article_sources_saved,
        "article_chunks_embedded": len(pending_chunks),
        "article_content_duplicates": duplicate_content_merges,
    }


def _timed_scan_node(name: str, node: Any):
    def wrapped(state: ScanState) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            return node(state)
        finally:
            logger.info(
                "[Scan #%d | Timing] stage=%s elapsed_seconds=%.3f",
                state["run_id"],
                name,
                time.perf_counter() - started,
            )

    return wrapped


def build_scan_graph(db: IntelDatabase, llm: LLMClient):
    graph = StateGraph(ScanState)
    graph.add_node("collect", _timed_scan_node("collect_feeds", lambda s: _node_collect(s, db)))
    graph.add_node(
        "gate_and_dedupe",
        _timed_scan_node("relevance_and_event_dedupe", lambda s: _node_gate_and_dedupe(s, db, llm)),
    )
    graph.add_node(
        "enrich_articles",
        _timed_scan_node("fetch_and_extract_pages", lambda s: _node_enrich_articles(s, db)),
    )
    graph.add_node(
        "extract_and_store",
        _timed_scan_node("llm_analysis_and_persistence", lambda s: _node_extract_and_store(s, db, llm)),
    )

    graph.set_entry_point("collect")
    graph.add_edge("collect", "gate_and_dedupe")
    graph.add_edge("gate_and_dedupe", "enrich_articles")
    graph.add_edge("enrich_articles", "extract_and_store")
    graph.add_edge("extract_and_store", END)
    return graph.compile()


def run_competitor_scan(
    db: IntelDatabase,
    llm: Optional[LLMClient] = None,
    run_type: str = "INCREMENTAL_SCAN",
    lookback_days: int = settings.baseline_lookback_days,
    force_baseline: bool = False,
    run_id: Optional[int] = None,
) -> dict[str, Any]:
    scan_started = time.perf_counter()
    client = llm or LLMClient()
    client.reset_call_counter()
    run_id = run_id if run_id is not None else db.start_run_log(run_type=run_type)
    logger.info(
        "[Scan #%d | Start] run_type=%s force_baseline=%s lookback_days=%d",
        run_id,
        run_type,
        force_baseline,
        lookback_days,
    )
    app = build_scan_graph(db=db, llm=client)

    initial_state: ScanState = {
        "run_type": run_type,
        "lookback_days": lookback_days,
        "force_baseline": force_baseline,
        "run_id": run_id,
        "since_date": None,
        "raw_articles": [],
        "gated_articles": [],
        "fetch_stats": {},
        "inserted_count": 0,
        "article_sources_saved": 0,
        "article_chunks_embedded": 0,
        "article_content_duplicates": 0,
        "duplicates_skipped": 0,
        "errors": [],
    }

    try:
        final_state = app.invoke(initial_state)
        articles_fetched = len(final_state.get("raw_articles", []))
        events_inserted = int(final_state.get("inserted_count", 0))
        dupes_skipped = int(final_state.get("duplicates_skipped", 0))
        llm_calls = client.calls_made
        elapsed = time.perf_counter() - scan_started
        fetch_stats = final_state.get("fetch_stats", {})

        db.finish_run_log(
            run_id=run_id,
            articles_fetched=articles_fetched,
            events_inserted=events_inserted,
            duplicates_skipped=dupes_skipped,
            llm_calls_used=llm_calls,
            status="COMPLETED",
            notes=f"since_date={final_state.get('since_date')}",
        )
        logger.info(
            "[Scan #%d | Completed] elapsed_seconds=%.3f fetched=%d inserted=%d duplicates_skipped=%d "
            "pages_attempted=%d pages_succeeded=%d article_sources=%d chunks_embedded=%d "
            "content_duplicates=%d llm_calls=%d.",
            run_id,
            elapsed,
            articles_fetched,
            events_inserted,
            dupes_skipped,
            fetch_stats.get("fetch_attempted", 0),
            fetch_stats.get("fetch_succeeded", 0),
            final_state.get("article_sources_saved", 0),
            final_state.get("article_chunks_embedded", 0),
            final_state.get("article_content_duplicates", 0),
            llm_calls,
        )
        return {
            "run_id": run_id,
            "status": "COMPLETED",
            "articles_fetched": articles_fetched,
            "events_inserted": events_inserted,
            "duplicates_skipped": dupes_skipped,
            "llm_calls_used": llm_calls,
            "duration_seconds": round(elapsed, 3),
        }
    except Exception as exc:
        elapsed = time.perf_counter() - scan_started
        logger.exception(
            "[Scan #%d | Failed] elapsed_seconds=%.3f Unexpected error during competitor scan: %s",
            run_id,
            elapsed,
            exc,
        )
        db.finish_run_log(
            run_id=run_id,
            articles_fetched=0,
            events_inserted=0,
            duplicates_skipped=0,
            llm_calls_used=client.calls_made,
            status="FAILED",
            notes=str(exc)[:300],
        )
        return {
            "run_id": run_id,
            "status": "FAILED",
            "error": str(exc),
            "llm_calls_used": client.calls_made,
            "duration_seconds": round(elapsed, 3),
        }


def run_hybrid_qa(
    question: str,
    db: IntelDatabase,
    llm: Optional[LLMClient] = None,
    days_back: int = 90,
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    logger.info("[Hybrid Q&A | Start] question=%r default_days_back=%d", question[:120], days_back)
    client = llm or LLMClient()
    parsed_filter = client.generate_structured(
        prompt=build_self_query_prompt(question=question, default_days_back=days_back),
        response_schema=SelfQueryFilter,
        use_fast_model=True,
        system_instruction=GATE_SYSTEM_INSTRUCTION,
        temperature=0.0,
    )

    eff_regions = parsed_filter.regions if (parsed_filter and parsed_filter.regions) else None
    eff_company = parsed_filter.company if (parsed_filter and parsed_filter.company) else None
    eff_pillar = parsed_filter.pillar if (parsed_filter and parsed_filter.pillar) else None
    eff_days = parsed_filter.days_back if parsed_filter else days_back
    sem_query = parsed_filter.semantic_query if (parsed_filter and parsed_filter.semantic_query) else question

    candidate_rows = db.query_events(
        regions=eff_regions,
        company=eff_company,
        pillar=eff_pillar,
        days_back=eff_days,
        include_pending=False,
        limit=200,
    )
    if len(candidate_rows) < 5:
        broad_rows = db.query_events(
            days_back=3650,
            include_pending=False,
            limit=300,
        )
        seen_ids = {int(r["event_id"]) for r in candidate_rows}
        for r in broad_rows:
            if int(r["event_id"]) not in seen_ids:
                candidate_rows.append(r)
                seen_ids.add(int(r["event_id"]))

    if not candidate_rows:
        candidate_rows = db.query_events(days_back=3650, include_pending=True, limit=300)

    pending_duplicate_event_ids = db.get_pending_duplicate_event_ids()
    candidate_rows = [
        row for row in candidate_rows
        if int(row["event_id"]) not in pending_duplicate_event_ids
    ]

    if not candidate_rows:
        logger.info("[Hybrid Q&A | Done] No eligible competitive intelligence events available in database.")
        return "No approved competitive intelligence events are available yet. Review pending signals and possible duplicates first.", [], []

    active_comps = db.get_active_competitors()
    if active_comps:
        active_names = {c["name"].strip().lower() for c in active_comps if c.get("name")}
        watchlist_matched = [
            r for r in candidate_rows if (r.get("company") or "").strip().lower() in active_names
        ]
        if watchlist_matched:
            candidate_rows = watchlist_matched

    by_id = {int(r["event_id"]): r for r in candidate_rows}
    fts_ids = [eid for eid in db.fts_search_ids(sem_query, limit=25) if eid in by_id]

    q_vec = embed_single(sem_query)
    candidate_ids = [int(r["event_id"]) for r in candidate_rows]
    stored_embeddings = db.get_embeddings_by_ids(candidate_ids)
    vector_candidates = [
        event_id
        for event_id in candidate_ids
        if event_id in stored_embeddings
    ]
    cand_vecs = [stored_embeddings[event_id] for event_id in vector_candidates]
    vec_ids_scored = sorted(
        zip(vector_candidates, cosine_similarities(q_vec, cand_vecs)),
        key=lambda pair: pair[1],
        reverse=True,
    )
    vec_ids = [eid for eid, _ in vec_ids_scored[:25]]

    fused_ids = reciprocal_rank_fusion(fts_ranked_ids=fts_ids, vector_ranked_ids=vec_ids, top_n=8)
    top_events = [by_id[eid] for eid in fused_ids if eid in by_id] or candidate_rows[:6]

    chunk_rows = db.get_article_chunk_candidates(candidate_ids, limit=2000)
    chunks_by_id: dict[int, dict[str, Any]] = {}
    for row in chunk_rows:
        chunk_id = int(row["chunk_id"])
        chunk = chunks_by_id.get(chunk_id)
        if chunk is None:
            chunk = dict(row)
            chunk["aliases"] = []
            chunk["event_ids"] = set()
            chunks_by_id[chunk_id] = chunk
        chunk["event_ids"].add(int(row["event_id"]))
        source_url = row.get("publisher_url") or row.get("canonical_url") or row.get("original_url")
        if source_url and source_url not in chunk["aliases"]:
            chunk["aliases"].append(source_url)

    chunk_ids = list(chunks_by_id)
    article_fts_ids = db.article_chunk_fts_search_ids(sem_query, candidate_ids, limit=50)
    chunk_embeddings: list[np.ndarray] = []
    valid_chunk_ids: list[int] = []
    for chunk_id in chunk_ids:
        try:
            vector = json.loads(chunks_by_id[chunk_id].get("embedding_json") or "[]")
        except (TypeError, json.JSONDecodeError):
            logger.warning("Skipping malformed chunk embedding chunk_id=%d", chunk_id)
            continue
        if vector:
            valid_chunk_ids.append(chunk_id)
            chunk_embeddings.append(np.asarray(vector, dtype=np.float32))
    chunk_vector_ids = [
        chunk_id
        for chunk_id, _ in sorted(
            zip(valid_chunk_ids, cosine_similarities(q_vec, chunk_embeddings)),
            key=lambda pair: pair[1],
            reverse=True,
        )[:50]
    ]
    fused_chunk_ids = reciprocal_rank_fusion(
        fts_ranked_ids=article_fts_ids,
        vector_ranked_ids=chunk_vector_ids,
        top_n=6,
    )
    evidence: list[dict[str, Any]] = []
    evidence_context_blocks: list[str] = []
    next_source_index = 1
    for chunk_id in fused_chunk_ids:
        chunk = chunks_by_id.get(chunk_id)
        if not chunk:
            continue
        source_url = (chunk["aliases"] or [chunk.get("publisher_url") or ""])[0]
        source_index = next_source_index
        next_source_index += 1
        item = {
            "source_index": source_index,
            "title": chunk.get("source_title") or chunk.get("title") or "Article source",
            "published_date": chunk.get("published_date") or "",
            "company": chunk.get("company") or "",
            "region": chunk.get("region") or "",
            "excerpt": chunk.get("chunk_text") or "",
            "source_url": source_url,
            "source_urls": chunk["aliases"],
            "extraction_status": chunk.get("extraction_status") or "FULL_TEXT",
            "event_id": min(chunk["event_ids"]) if chunk["event_ids"] else None,
            "event_ids": sorted(chunk["event_ids"]),
        }
        evidence.append(item)
        aliases_text = ", ".join(chunk["aliases"][:5])
        evidence_context_blocks.append(
            f"[Source {source_index}] Article evidence | Company: {item['company']} | Region: {item['region']} | "
            f"Date: {item['published_date']}\nTitle: {item['title']}\n"
            f"Passage: {item['excerpt'][:1200]}\nPublisher URLs: {aliases_text}"
        )

    cited_events: list[dict[str, Any]] = []
    event_context_blocks: list[str] = []
    events_with_article_evidence = {
        event_id
        for item in evidence
        for event_id in item["event_ids"]
    }
    for ev in top_events[:6]:
        source_index = next_source_index
        next_source_index += 1
        event = dict(ev)
        event["source_index"] = source_index
        event["evidence_status"] = (
            "ARTICLE_AND_SUMMARY"
            if int(ev["event_id"]) in events_with_article_evidence
            else "EVENT_SUMMARY_FALLBACK"
        )
        cited_events.append(event)
        event_context_blocks.append(
            f"[Source {source_index}] Event summary | Date: {ev['published_date']} | Company: {ev['company']} | "
            f"Region: {ev['region']} | Pillar: {ev['tracking_pillar']} | Segment: {ev['aranca_segment']}\n"
            f"Title: {ev['title']}\nSummary: {ev['executive_summary']}\n"
            f"Strategic Implication: {ev['strategic_implication']}\nURL: {ev['source_url']}"
        )

    logger.info(
        "[Hybrid Q&A | Retrieval] candidates=%d, fts_hits=%d, fused_events=%d, article_chunks=%d, selected_evidence=%d, active_watchlist_count=%d, regions=%s, company=%s.",
        len(candidate_rows),
        len(fts_ids),
        len(top_events),
        len(chunk_rows),
        len(evidence),
        len(active_comps),
        eff_regions,
        eff_company,
    )

    context_blocks = evidence_context_blocks + event_context_blocks
    answer_prompt = build_qa_prompt(
        question=question,
        context_blocks=context_blocks,
        has_article_evidence=bool(evidence),
    )

    answer_text = client.generate_text(
        prompt=answer_prompt,
        use_fast_model=False,
        system_instruction=QA_SYSTEM_INSTRUCTION,
        temperature=0.1,
    )
    if answer_text:
        logger.info(
            "[Hybrid Q&A | Completed] Generated response (%d chars) across %d article passages and %d event summaries.",
            len(answer_text),
            len(evidence),
            len(top_events),
        )
        return answer_text, cited_events, evidence

    logger.warning("[Hybrid Q&A | Fallback] LLM synthesis unavailable; returning structured source summary.")
    fallback_lines = [
        f"[Source {ev['source_index']}] {ev['company']} ({ev['region']}, {ev['published_date']}) — "
        f"{ev['executive_summary']} | Strategic Implication: {ev['strategic_implication']}"
        for ev in cited_events[:5]
    ]
    return "\n".join(fallback_lines), cited_events, evidence


def generate_daily_brief(
    events: list[dict[str, Any]],
    llm: Optional[LLMClient] = None,
) -> Optional[DailyBriefOutput]:
    if not events:
        logger.info("[Daily Brief | Skipped] No events provided for briefing.")
        return None
    logger.info("[Daily Brief | Start] Synthesizing executive brief from %d approved signals.", min(len(events), 25))
    client = llm or LLMClient()
    event_lines = [
        f"- [{ev['published_date']}] {ev['company']} ({ev['region']}, {ev['tracking_pillar']}): "
        f"{ev['executive_summary']} | Implication: {ev['strategic_implication']}"
        for ev in events[:25]
    ]
    brief = client.generate_structured(
        prompt=build_daily_brief_prompt(event_lines=event_lines),
        response_schema=DailyBriefOutput,
        use_fast_model=False,
        system_instruction=EXTRACTION_SYSTEM_INSTRUCTION,
        temperature=0.2,
    )
    if brief:
        logger.info(
            "[Daily Brief | Completed] Generated brief with %d regional highlights and %d practice actions.",
            len(brief.regional_highlights),
            len(brief.recommended_pl_actions),
        )
    else:
        logger.warning("[Daily Brief | Failed] Could not generate structured DailyBriefOutput.")
    return brief