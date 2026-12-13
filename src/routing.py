"""Company routing, strict source isolation, clarification, and intent-only memory."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Sequence

from src.metadata import (
    detect_companies_in_text,
    extract_fiscal_start_years,
    FiscalPeriod,
    normalize_company_name,
)
from src.storage import StoredDocument

COMPARISON_KEYWORDS = (
    "compare",
    "comparison",
    "versus",
    "vs",
    "vs.",
    "difference",
    "higher",
    "lower",
    "both",
    "between",
)

REFERENTIAL_PATTERNS = (
    r"\b(?:it|its|they|their|them|that|those|this)\b",
    r"\bwhat\s+about\b",
    r"\bhow\s+about\b",
    r"\bhow\s+much\s+did\b",
    r"\band\s+for\b",
    r"\bsame\s+for\b",
    r"\bcompared\s+to\b",
    r"\bthat\s+year\b",
    r"\bthat\s+company\b",
)

YOY_CHANGE_PATTERNS = (
    r"\bincrease\b",
    r"\bdecreased?\b",
    r"\bdecrease\b",
    r"\bincreased\b",
    r"\bchange\b",
    r"\bgrowth\b",
    r"\bgrew\b",
    r"\bhigher\b",
    r"\blower\b",
    r"\bmore\b",
    r"\bless\b",
    r"\byoy\b",
    r"\byear[- ]over[- ]year\b",
)

METRIC_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("revenue", ("revenue", "revenues", "sales", "turnover")),
    ("profit", ("profit", "profits", "net profit", "pat", "earnings")),
    ("expenses", ("expense", "expenses", "cost", "costs")),
)

CLARIFICATION_FILLER = {
    "please",
    "pls",
    "report",
    "reports",
    "annual",
    "only",
    "just",
    "the",
    "for",
    "analyze",
    "analyse",
    "file",
    "document",
    "company",
    "check",
    "use",
    "select",
}


@dataclass(frozen=True)
class RoutingDecision:
    """Result of company isolation, clarification, and memory rewrite."""

    resolved_query: str
    authorized_docs: list[StoredDocument]
    authorized_scopes: list[str]
    needs_clarification: bool = False
    clarification_prompt: str = ""
    save_pending_question: str | None = None
    clear_pending: bool = False
    is_compare_mode: bool = False
    is_referential_followup: bool = False
    sidebar_mismatch: bool = False


def get_doc_scope_key(doc: StoredDocument) -> str:
    """Return canonical isolation scope key for a document."""
    if doc.scope_key:
        return doc.scope_key
    if doc.company:
        return f"company:{doc.company}"
    return f"file:{doc.filename}"


def get_scope_label(scope_key: str, docs: Sequence[StoredDocument]) -> str:
    """Human-readable label for a scope_key."""
    if scope_key.startswith("company:"):
        return scope_key.split(":", 1)[1]
    for doc in docs:
        if get_doc_scope_key(doc) == scope_key:
            return doc.filename
    return scope_key.split(":", 1)[-1]


def build_scope_groups(
    docs: Sequence[StoredDocument],
) -> dict[str, list[StoredDocument]]:
    """Group documents strictly by company or isolated per-file scope."""
    groups: dict[str, list[StoredDocument]] = {}
    for doc in docs:
        key = get_doc_scope_key(doc)
        groups.setdefault(key, []).append(doc)
    return groups


def _detect_metric(text: str) -> str | None:
    lowered = text.lower()
    for metric, aliases in METRIC_KEYWORDS:
        for alias in aliases:
            if re.search(rf"\b{re.escape(alias)}\b", lowered):
                return metric
    return None


def _has_comparison_intent(text: str) -> bool:
    lowered = text.lower()
    return any(re.search(rf"\b{re.escape(kw.rstrip('.'))}\b", lowered) for kw in COMPARISON_KEYWORDS)


def _is_referential_followup(text: str) -> bool:
    lowered = text.lower().strip()
    if any(re.search(pat, lowered) for pat in REFERENTIAL_PATTERNS):
        return True
    # Short follow-ups like "What about 2024-25?" or "And expenses?"
    words = re.findall(r"[a-z0-9]+", lowered)
    if len(words) <= 6 and not detect_companies_in_text(text):
        if lowered.startswith(("and ", "what of ", "how about ", "in fy", "for fy")):
            return True
    return False


def _match_clarification_reply(
    reply: str,
    groups: dict[str, list[StoredDocument]],
) -> str | None:
    """Return matched scope_key if reply is a short clarification selecting one company/file."""
    stripped = reply.strip()
    if not stripped:
        return None
    # Substantive multi-clause questions should discard pending clarification
    if "?" in stripped and len(stripped.split()) > 5:
        return None

    # Direct filename / scope label match
    lowered = stripped.lower()
    for scope_key, docs in groups.items():
        label = get_scope_label(scope_key, docs).lower()
        if lowered == label or lowered == scope_key.lower():
            return scope_key

    # Company match with optional filler words only
    tokens = re.findall(r"[a-z0-9_.-]+", lowered)
    if not tokens or len(tokens) > 6:
        return None

    matched_companies = detect_companies_in_text(stripped)
    if len(matched_companies) == 1:
        target_company = matched_companies[0]
        target_scope = f"company:{target_company}"
        if target_scope in groups:
            # Ensure remaining non-company tokens are mostly filler
            company_words = set(target_company.lower().split()) | {"tata", "consultancy", "services", "hcl", "tech", "technologies", "industries", "infy", "ril"}
            leftover = [
                t for t in tokens if t not in CLARIFICATION_FILLER and t not in company_words
            ]
            if len(leftover) <= 1:
                return target_scope

    # Partial filename token match when user replies with file stem
    non_filler = [t for t in tokens if t not in CLARIFICATION_FILLER]
    if non_filler:
        candidate_matches: list[str] = []
        phrase = " ".join(non_filler)
        for scope_key, docs in groups.items():
            label_lower = get_scope_label(scope_key, docs).lower()
            stem = label_lower.rsplit(".", 1)[0]
            if phrase == stem or (len(phrase) >= 4 and phrase in label_lower):
                candidate_matches.append(scope_key)
        if len(candidate_matches) == 1:
            return candidate_matches[0]

    return None


def _rewrite_referential_query(
    question: str,
    user_history: Sequence[str],
    groups: dict[str, list[StoredDocument]],
) -> tuple[str, str | None, bool]:
    """Use intent-only prior user turns to resolve pronouns and YoY follow-ups.

    Returns (rewritten_question, inherited_scope_key, is_referential).
    Never inspects assistant answers.
    """
    is_ref = _is_referential_followup(question)
    if not is_ref or not user_history:
        return question, None, False

    # Scan backward through prior user turns for an unambiguous single-company turn
    prior_company_scope: str | None = None
    prior_company_label: str | None = None
    prior_metric: str | None = None
    prior_years: list[int] = []

    for prev in reversed(user_history):
        prev_companies = detect_companies_in_text(prev)
        if len(prev_companies) > 1 or _has_comparison_intent(prev):
            # Stop immediately if a multi-company comparison is encountered
            break
        if len(prev_companies) == 1:
            candidate_scope = f"company:{prev_companies[0]}"
            if candidate_scope in groups:
                prior_company_scope = candidate_scope
                prior_company_label = prev_companies[0]
                prior_metric = _detect_metric(prev)
                prior_years = extract_fiscal_start_years(prev)
                break
        # Keep scanning only across short follow-ups; stop on standalone unrelated topics
        if not _is_referential_followup(prev) and len(prev.split()) > 6:
            # Single-group standalone turn can still carry metric/year
            if len(groups) == 1:
                only_scope = next(iter(groups))
                prior_company_scope = only_scope
                prior_company_label = get_scope_label(only_scope, groups[only_scope])
                prior_metric = _detect_metric(prev)
                prior_years = extract_fiscal_start_years(prev)
            break

    if prior_company_scope is None:
        return question, None, True

    current_years = extract_fiscal_start_years(question)
    current_metric = _detect_metric(question) or prior_metric
    asks_yoy = any(re.search(pat, question.lower()) for pat in YOY_CHANGE_PATTERNS)

    # YoY Comparison Expansion when follow-up asks about change in a single different FY
    if (
        asks_yoy
        and current_metric
        and len(current_years) == 1
        and prior_years
        and current_years[0] != prior_years[0]
    ):
        fy_curr = FiscalPeriod(current_years[0]).range_label
        fy_prev = FiscalPeriod(prior_years[0]).range_label
        rewritten = (
            f"Compare {prior_company_label} {current_metric} in {fy_curr} vs {fy_prev}, "
            f"including currency difference and percentage change."
        )
        return rewritten, prior_company_scope, True

    # Simple Pronoun Expansion: append missing company / metric / single-year context
    additions: list[str] = []
    if not detect_companies_in_text(question) and prior_company_label:
        additions.append(f"for {prior_company_label}")
    if not _detect_metric(question) and prior_metric:
        additions.append(f"regarding {prior_metric}")
    if not current_years and len(prior_years) == 1:
        additions.append(f"in {FiscalPeriod(prior_years[0]).range_label}")

    if additions:
        rewritten = f"{question.rstrip('? ').strip()} ({' '.join(additions)})"
        if question.strip().endswith("?"):
            rewritten += "?"
        return rewritten, prior_company_scope, True

    return question, prior_company_scope, True


def route_query(
    question: str,
    *,
    docs_in_scope: Sequence[StoredDocument],
    sidebar_selection: str = "auto",
    user_history: Sequence[str] = (),
    pending_question: str | None = None,
    is_inventory_query: bool = False,
) -> RoutingDecision:
    """Route a user question with strict company & source isolation."""
    groups = build_scope_groups(docs_in_scope)
    if not docs_in_scope:
        return RoutingDecision(
            resolved_query=question,
            authorized_docs=[],
            authorized_scopes=[],
            clear_pending=bool(pending_question),
        )

    working_query = question.strip()
    cleared_pending = False

    # 1. Clarification completion check
    if pending_question:
        matched_scope = _match_clarification_reply(working_query, groups)
        if matched_scope:
            label = get_scope_label(matched_scope, groups[matched_scope])
            merged = f"{pending_question.rstrip('?. ').strip()} for {label}"
            if pending_question.strip().endswith("?"):
                merged += "?"
            return RoutingDecision(
                resolved_query=merged,
                authorized_docs=list(groups[matched_scope]),
                authorized_scopes=[matched_scope],
                clear_pending=True,
            )
        # Substantive new question discards pending clarification
        cleared_pending = True

    # 2. Document-listing bypass: route across all groups in scope
    if is_inventory_query:
        return RoutingDecision(
            resolved_query=working_query,
            authorized_docs=list(docs_in_scope),
            authorized_scopes=list(groups.keys()),
            clear_pending=cleared_pending,
        )

    named_companies = detect_companies_in_text(working_query)

    # 3. Explicit sidebar lock (single specific company or file)
    if sidebar_selection not in ("auto", "compare"):
        locked_docs = groups.get(sidebar_selection, [])
        locked_label = get_scope_label(sidebar_selection, docs_in_scope)
        locked_company = normalize_company_name(locked_label)
        if named_companies:
            other_companies = [c for c in named_companies if c != locked_company]
            if other_companies:
                other_str = ", ".join(other_companies)
                return RoutingDecision(
                    resolved_query=working_query,
                    authorized_docs=[],
                    authorized_scopes=[],
                    needs_clarification=True,
                    sidebar_mismatch=True,
                    clear_pending=cleared_pending,
                    clarification_prompt=(
                        f"Your sidebar filter is currently locked to **{locked_label}**, "
                        f"but your question asks about **{other_str}**. "
                        f"Please switch the sidebar filter to **Auto** or **{other_str}** "
                        "to keep company data strictly isolated."
                    ),
                )
        return RoutingDecision(
            resolved_query=working_query,
            authorized_docs=list(locked_docs),
            authorized_scopes=[sidebar_selection] if locked_docs else [],
            clear_pending=cleared_pending,
        )

    # 4. Compare mode (explicit sidebar Compare OR multi-company + comparison phrasing)
    has_compare_intent = _has_comparison_intent(working_query)
    if sidebar_selection == "compare" or (len(named_companies) >= 2 and has_compare_intent):
        if named_companies:
            auth_scopes = [
                f"company:{c}" for c in named_companies if f"company:{c}" in groups
            ]
            auth_docs = [d for s in auth_scopes for d in groups[s]]
            if not auth_docs and sidebar_selection == "compare":
                # Named companies not available
                return RoutingDecision(
                    resolved_query=working_query,
                    authorized_docs=[],
                    authorized_scopes=[],
                    is_compare_mode=True,
                    clear_pending=cleared_pending,
                )
            return RoutingDecision(
                resolved_query=working_query,
                authorized_docs=auth_docs,
                authorized_scopes=auth_scopes,
                is_compare_mode=True,
                clear_pending=cleared_pending,
            )
        return RoutingDecision(
            resolved_query=working_query,
            authorized_docs=list(docs_in_scope),
            authorized_scopes=list(groups.keys()),
            is_compare_mode=True,
            clear_pending=cleared_pending,
        )

    # 5. Auto mode
    if len(named_companies) == 1:
        target_scope = f"company:{named_companies[0]}"
        auth_docs = groups.get(target_scope, [])
        return RoutingDecision(
            resolved_query=working_query,
            authorized_docs=list(auth_docs),
            authorized_scopes=[target_scope] if auth_docs else [],
            clear_pending=cleared_pending,
        )

    if len(named_companies) >= 2 and not has_compare_intent:
        options = ", ".join(f"**{c}**" for c in named_companies)
        return RoutingDecision(
            resolved_query=working_query,
            authorized_docs=[],
            authorized_scopes=[],
            needs_clarification=True,
            save_pending_question=working_query,
            clarification_prompt=(
                f"Your question mentions multiple companies ({options}) without a comparison request. "
                "Please specify which single company you want to analyze, or ask to compare them."
            ),
        )

    # Check if question directly names an uploaded filename / stem
    lowered_q = working_query.lower()
    matched_file_scopes: list[str] = []
    for scope_key, docs in groups.items():
        if scope_key.startswith("file:"):
            fname = get_scope_label(scope_key, docs).lower()
            stem = fname.rsplit(".", 1)[0]
            if fname in lowered_q or (len(stem) >= 4 and stem in lowered_q):
                matched_file_scopes.append(scope_key)
    if len(matched_file_scopes) == 1:
        s_key = matched_file_scopes[0]
        return RoutingDecision(
            resolved_query=working_query,
            authorized_docs=list(groups[s_key]),
            authorized_scopes=[s_key],
            clear_pending=cleared_pending,
        )

    # Only one group exists in active scope -> select automatically
    if len(groups) == 1:
        only_scope = next(iter(groups))
        rewritten, _, is_ref = _rewrite_referential_query(
            working_query, user_history, groups
        )
        return RoutingDecision(
            resolved_query=rewritten,
            authorized_docs=list(groups[only_scope]),
            authorized_scopes=[only_scope],
            is_referential_followup=is_ref,
            clear_pending=cleared_pending,
        )

    # Multiple groups exist and no company named -> check referential follow-up memory
    rewritten, inherited_scope, is_ref = _rewrite_referential_query(
        working_query, user_history, groups
    )
    if inherited_scope and inherited_scope in groups:
        return RoutingDecision(
            resolved_query=rewritten,
            authorized_docs=list(groups[inherited_scope]),
            authorized_scopes=[inherited_scope],
            is_referential_followup=is_ref,
            clear_pending=cleared_pending,
        )

    # Otherwise pause and ask the user which company or file to analyze
    labels = [get_scope_label(sk, docs) for sk, docs in groups.items()]
    options_text = ", ".join(f"**{lbl}**" for lbl in labels)
    return RoutingDecision(
        resolved_query=working_query,
        authorized_docs=[],
        authorized_scopes=[],
        needs_clarification=True,
        save_pending_question=working_query,
        clarification_prompt=(
            f"Which company or file do you want to analyze? Available in scope: {options_text}."
        ),
    )
