"""Lexical FTS5 retrieval, pre-retrieval pinpointing, and multi-signal re-ranking."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from src.config import MAX_CHUNKS_PER_LOCATION, TOP_K_RETRIEVAL
from src.metadata import (
    FiscalPeriod,
    extract_fiscal_start_years,
    infer_reporting_year_from_filename,
)
from src.routing import get_doc_scope_key
from src.storage import PermanentStore, SessionStore, StoredChunk, StoredDocument

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "can",
    "company",
    "companies",
    "compare",
    "comparison",
    "could",
    "did",
    "do",
    "does",
    "explain",
    "for",
    "from",
    "give",
    "had",
    "has",
    "have",
    "how",
    "in",
    "is",
    "it",
    "its",
    "me",
    "much",
    "of",
    "on",
    "or",
    "please",
    "report",
    "reports",
    "annual",
    "show",
    "tell",
    "than",
    "that",
    "the",
    "their",
    "there",
    "these",
    "they",
    "this",
    "to",
    "versus",
    "vs",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
    "would",
    "year",
    "years",
    "fy",
}

FINANCIAL_SYNONYMS = {
    "revenues": "revenue",
    "sales": "revenue",
    "turnover": "revenue",
    "profits": "profit",
    "earnings": "profit",
    "expenses": "expense",
    "costs": "expense",
}

FINANCIAL_QUERY_CUES = {
    "revenue",
    "profit",
    "expense",
    "income",
    "crore",
    "crores",
    "margin",
    "ebitda",
    "ebit",
    "dividend",
    "cash",
    "assets",
    "liabilities",
}


@dataclass(frozen=True)
class RankedHit:
    """Retrieved chunk paired with composite re-ranking score."""

    chunk: StoredChunk
    score: float


def normalize_query_tokens(question: str) -> list[str]:
    """Extract alphanumeric tokens, strip stopwords, and normalize financial synonyms."""
    raw_tokens = re.findall(r"[a-z0-9]+", (question or "").lower())
    normalized: list[str] = []
    seen: set[str] = set()
    for tok in raw_tokens:
        if tok in STOPWORDS or len(tok) <= 1:
            continue
        mapped = FINANCIAL_SYNONYMS.get(tok, tok)
        if mapped not in seen:
            seen.add(mapped)
            normalized.append(mapped)
    return normalized


def _singular_plural_variants(token: str) -> list[str]:
    """Generate simple singular/plural variants for non-stemming FTS5 unicode61."""
    variants = [token]
    if token.isdigit():
        return variants
    if token.endswith("ies") and len(token) > 4:
        variants.append(token[:-3] + "y")
    elif token.endswith("s") and len(token) > 3:
        variants.append(token[:-1])
    else:
        variants.append(token + "s")
    if token == "revenue":
        variants.extend(["revenues", "sales", "turnover"])
    elif token == "profit":
        variants.extend(["profits", "earnings"])
    elif token == "expense":
        variants.extend(["expenses"])
    # Deduplicate preserving order
    out: list[str] = []
    for v in variants:
        if v not in out:
            out.append(v)
    return out


def build_fts5_queries(tokens: Sequence[str]) -> tuple[str, str]:
    """Build (stage1_AND_query, stage2_OR_query) over descriptive non-numeric terms."""
    descriptive = [t for t in tokens if not t.isdigit()]
    if not descriptive:
        descriptive = list(tokens)
    if not descriptive:
        return "", ""

    groups: list[str] = []
    for tok in descriptive[:5]:
        vars_list = _singular_plural_variants(tok)
        if len(vars_list) == 1:
            groups.append(f'"{vars_list[0]}"')
        else:
            joined = " OR ".join(f'"{v}"' for v in vars_list)
            groups.append(f"({joined})")

    and_query = " AND ".join(groups)

    all_groups: list[str] = []
    for tok in descriptive[:8]:
        vars_list = _singular_plural_variants(tok)
        if len(vars_list) == 1:
            all_groups.append(f'"{vars_list[0]}"')
        else:
            all_groups.append("(" + " OR ".join(f'"{v}"' for v in vars_list) + ")")
    or_query = " OR ".join(all_groups)
    return and_query, or_query


def _doc_start_year(doc: StoredDocument | StoredChunk) -> int | None:
    fy_str = doc.fiscal_year or infer_reporting_year_from_filename(doc.filename)
    yrs = extract_fiscal_start_years(fy_str)
    return yrs[0] if yrs else None


def _chunk_matches_year(chunk: StoredChunk, start_year: int) -> bool:
    doc_yr = _doc_start_year(chunk)
    if doc_yr == start_year:
        return True
    text_yrs = extract_fiscal_start_years(chunk.text)
    if start_year in text_yrs:
        return True
    end_str = str(start_year + 1)
    if re.search(rf"\bmarch\s+31[,\s]+{end_str}\b", chunk.text, re.I):
        return True
    return False


def _pre_retrieval_pinpoint(
    question: str,
    tokens: Sequence[str],
    req_years: Sequence[int],
    authorized_docs: Sequence[StoredDocument],
    permanent_store: PermanentStore | None,
    session_store: SessionStore | None,
) -> list[StoredChunk]:
    """Proactively surface consolidated P&L, client-priority, and CSV summary chunks."""
    pinpointed: list[StoredChunk] = []
    lowered = question.lower()
    is_financial = any(t in FINANCIAL_QUERY_CUES for t in tokens)
    is_client_priority = "client" in lowered and any(
        w in lowered for w in ("priorit", "focus", "spending", "agenda")
    )

    perm_ids = [d.doc_id for d in authorized_docs if d.tier == "permanent"]
    sess_ids = [d.doc_id for d in authorized_docs if d.tier == "session"]

    def _run_fts(fts_q: str, limit: int = 12) -> list[StoredChunk]:
        out: list[StoredChunk] = []
        if permanent_store and perm_ids:
            out.extend(permanent_store.search_fts(fts_q, doc_ids=perm_ids, limit=limit))
        if session_store and sess_ids:
            out.extend(session_store.search_fts(fts_q, doc_ids=sess_ids, limit=limit))
        return out

    if is_financial:
        # Target consolidated P&L chunks across requested years (+1 comparative report)
        target_years = set(req_years) | {y + 1 for y in req_years}
        pnl_hits = _run_fts('"revenue from operations" AND "profit"', limit=24)
        for ch in pnl_hits:
            if "consolidated" in ch.text.lower() or "statement of profit" in ch.text.lower():
                doc_yr = _doc_start_year(ch)
                if not target_years or doc_yr is None or doc_yr in target_years:
                    pinpointed.append(ch)

    if is_client_priority:
        client_hits = _run_fts(
            '("client" OR "clients") AND ("priorit" OR "priorities" OR "focus" OR "focusing")',
            limit=12,
        )
        pinpointed.extend(client_hits)

    # Always surface CSV summary chunks when CSV documents are authorized
    csv_sess_ids = [
        d.doc_id for d in authorized_docs if d.tier == "session" and d.source_type == "csv"
    ]
    if session_store and csv_sess_ids:
        pinpointed.extend(
            session_store.get_chunks_for_documents(
                doc_ids=csv_sess_ids, chunk_kinds=("csv_summary",), limit=12
            )
        )

    return pinpointed


def _score_chunk(
    chunk: StoredChunk,
    tokens: Sequence[str],
    req_years: Sequence[int],
    is_numeric_query: bool,
    is_pinpointed: bool,
) -> float:
    """Compute composite relevance score combining density, year, P&L boost, and bounded BM25."""
    lowered = chunk.text.lower()
    if tokens:
        matched = sum(1 for t in tokens if re.search(rf"\b{re.escape(t)}s?\b", lowered))
        density = matched / len(tokens)
    else:
        density = 0.0

    year_bonus = 0.0
    if req_years:
        doc_yr = _doc_start_year(chunk)
        if any(_chunk_matches_year(chunk, y) for y in req_years):
            year_bonus += 0.45
        elif doc_yr is not None and doc_yr not in req_years and (doc_yr - 1) not in req_years:
            year_bonus -= 0.25

    pnl_boost = 0.0
    if is_numeric_query:
        if "consolidated" in lowered and (
            "revenue from operations" in lowered or "statement of profit" in lowered
        ):
            pnl_boost += 0.35
        if chunk.chunk_kind == "csv_summary":
            pnl_boost += 0.40

    pinpoint_boost = 0.20 if is_pinpointed else 0.0
    # Bounded BM25 tie-breaker (SQLite FTS5 bm25 is negative; smaller = better match)
    bm25_tie = 0.05 / (1.0 + abs(chunk.bm25_score))

    return density + year_bonus + pnl_boost + pinpoint_boost + bm25_tie


def retrieve_relevant_chunks(
    question: str,
    *,
    authorized_docs: Sequence[StoredDocument],
    permanent_store: PermanentStore | None = None,
    session_store: SessionStore | None = None,
    top_k: int = TOP_K_RETRIEVAL,
) -> list[RankedHit]:
    """Run two-stage FTS5 retrieval, re-ranking, and company/year diversity selection."""
    if not authorized_docs:
        return []

    tokens = normalize_query_tokens(question)
    req_years = extract_fiscal_start_years(question)
    is_numeric = any(t in FINANCIAL_QUERY_CUES for t in tokens) or bool(req_years)

    perm_ids = [d.doc_id for d in authorized_docs if d.tier == "permanent"]
    sess_ids = [d.doc_id for d in authorized_docs if d.tier == "session"]
    doc_by_global = {d.global_id: d for d in authorized_docs}

    and_q, or_q = build_fts5_queries(tokens)
    candidates: list[StoredChunk] = []

    def _gather(fts_q: str, limit: int = 40) -> list[StoredChunk]:
        found: list[StoredChunk] = []
        if permanent_store and perm_ids and fts_q:
            found.extend(permanent_store.search_fts(fts_q, doc_ids=perm_ids, limit=limit))
        if session_store and sess_ids and fts_q:
            found.extend(session_store.search_fts(fts_q, doc_ids=sess_ids, limit=limit))
        return found

    if and_q:
        candidates.extend(_gather(and_q, limit=40))
    if len(candidates) < top_k * 2 and or_q and or_q != and_q:
        candidates.extend(_gather(or_q, limit=45))

    pinpointed = _pre_retrieval_pinpoint(
        question, tokens, req_years, authorized_docs, permanent_store, session_store
    )
    pinpoint_keys = {(c.tier, c.chunk_id) for c in pinpointed}
    candidates.extend(pinpointed)

    # Deduplicate by (tier, chunk_id) and normalized excerpt prefix
    seen_ids: set[tuple[str, int]] = set()
    seen_snippets: set[str] = set()
    scored: list[RankedHit] = []

    for ch in candidates:
        uid = (ch.tier, ch.chunk_id)
        if uid in seen_ids:
            continue
        seen_ids.add(uid)
        snippet_sig = re.sub(r"\s+", " ", ch.text[:160].lower()).strip()
        if snippet_sig in seen_snippets:
            continue
        seen_snippets.add(snippet_sig)

        score = _score_chunk(
            ch,
            tokens,
            req_years,
            is_numeric_query=is_numeric,
            is_pinpointed=(uid in pinpoint_keys),
        )
        scored.append(RankedHit(chunk=ch, score=score))

    scored.sort(key=lambda h: h.score, reverse=True)

    # Select with location cap (max 2 chunks per doc location) + company & year diversity
    selected: list[RankedHit] = []
    selected_ids: set[tuple[str, int]] = set()
    loc_counts: dict[tuple[str, int], int] = {}

    def _can_add(hit: RankedHit) -> bool:
        cid = (hit.chunk.tier, hit.chunk.chunk_id)
        if cid in selected_ids:
            return False
        loc_key = (hit.chunk.global_doc_id, hit.chunk.page_or_row)
        return loc_counts.get(loc_key, 0) < MAX_CHUNKS_PER_LOCATION

    def _add(hit: RankedHit) -> None:
        cid = (hit.chunk.tier, hit.chunk.chunk_id)
        loc_key = (hit.chunk.global_doc_id, hit.chunk.page_or_row)
        selected.append(hit)
        selected_ids.add(cid)
        loc_counts[loc_key] = loc_counts.get(loc_key, 0) + 1

    # Cross-company representation guarantee
    scopes_present = []
    for d in authorized_docs:
        sk = get_doc_scope_key(d)
        if sk not in scopes_present:
            scopes_present.append(sk)

    if len(scopes_present) > 1:
        for sk in scopes_present:
            if len(selected) >= top_k:
                break
            for hit in scored:
                doc = doc_by_global.get(hit.chunk.global_doc_id)
                hit_sk = get_doc_scope_key(doc) if doc else (
                    f"company:{hit.chunk.company}" if hit.chunk.company else f"file:{hit.chunk.filename}"
                )
                if hit_sk == sk and _can_add(hit):
                    _add(hit)
                    break

    # Multi-year representation guarantee when 2+ fiscal years are requested
    if len(req_years) >= 2:
        for yr in req_years:
            if len(selected) >= top_k:
                break
            for hit in scored:
                if _chunk_matches_year(hit.chunk, yr) and _can_add(hit):
                    _add(hit)
                    break

    # Fill remaining slots by score
    for hit in scored:
        if len(selected) >= top_k:
            break
        if _can_add(hit):
            _add(hit)

    return selected
