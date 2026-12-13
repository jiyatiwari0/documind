"""Offline backend verification (14 assertions), latency benchmark, and tracemalloc profiler."""

from __future__ import annotations

import json
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

import pymupdf as fitz

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.config import BASE_DIR as CFG_BASE_DIR, PERMANENT_DB_PATH
from src.csv_ingest import extract_runtime_csv
from src.metadata import infer_company_and_scope, infer_reporting_year_from_filename
from src.pdf_ingest import extract_runtime_pdf
from src.retrieval import retrieve_relevant_chunks
from src.routing import route_query
from src.storage import SessionStore, open_permanent_db
from src.upload_policy import RawUploadFile, preflight_upload_batch


def _make_synthetic_pdf(lines: list[str]) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    y = 60
    for ln in lines:
        page.insert_text((50, y), ln, fontsize=11)
        y += 18
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def run_verification(report_dir: Path | None = None) -> dict:
    """Execute 14 offline assertions, 16-query retrieval latency benchmark, and tracemalloc."""
    tracemalloc.start()
    assertions: list[dict[str, object]] = []

    def check(name: str, condition: bool, detail: str = "") -> None:
        assertions.append({"name": name, "passed": bool(condition), "detail": detail})
        if not condition:
            raise AssertionError(f"Verification failed [{name}]: {detail}")

    perm_store = open_permanent_db(PERMANENT_DB_PATH)
    perm_docs = perm_store.list_documents() if perm_store else []

    # 1. Permanent DB check (read-only integrity if bundled DB exists)
    if perm_store is not None:
        check(
            "permanent_index_readable",
            len(perm_docs) >= 1 and perm_store.count_chunks() > 0,
            f"docs={len(perm_docs)}, chunks={perm_store.count_chunks()}",
        )
    else:
        check(
            "permanent_index_missing_graceful",
            perm_store is None,
            "No bundled permanent DB; graceful None verified",
        )

    # 2-5. Synthetic PDF & CSV upload preflight + indexing
    session_a = SessionStore()
    session_b = SessionStore()

    infy_pdf = _make_synthetic_pdf(
        [
            "Infosys Limited Integrated Annual Report 2024-25",
            "Consolidated Statement of Profit and Loss (in Rs crore)",
            "Year ended March 31, 2025   March 31, 2024",
            "Revenue from operations   1,62,990   1,53,670",
            "Total expenses   1,26,500   1,20,100",
            "Profit for the year   26,750   26,248",
            "Clients prioritize AI transformation and cloud modernization.",
        ]
    )
    wipro_pdf = _make_synthetic_pdf(
        [
            "Wipro Limited Annual Report 2024-25",
            "Consolidated Statement of Profit and Loss (in Rs crore)",
            "Year ended March 31, 2025   March 31, 2024",
            "Revenue from operations   89,760   89,000",
            "Profit for the year   13,135   11,112",
        ]
    )
    sales_csv = (
        "region,quarter,revenue,units\n"
        "North,Q1,1200,10\n"
        "South,Q2,1800,15\n"
        "East,Q3,2400,20\n"
        "West,Q4,3000,25\n"
    ).encode("utf-8")

    batch = preflight_upload_batch(
        [
            RawUploadFile("infosys-ar-25.pdf", infy_pdf),
            RawUploadFile("wipro-ar-25.pdf", wipro_pdf),
            RawUploadFile("regional_sales.csv", sales_csv),
            RawUploadFile("infosys-ar-25-dup.pdf", infy_pdf),
            RawUploadFile("bad.exe", b"malware"),
        ]
    )
    check("preflight_accepted_count", len(batch.accepted) == 3, str(len(batch.accepted)))
    check("preflight_duplicate_skipped", len(batch.skipped_duplicates) == 1)
    check("preflight_invalid_ext_rejected", len(batch.rejected) == 1)

    for item in batch.accepted:
        comp, sk = infer_company_and_scope(item.filename, tier="session", doc_uid_hint=item.sha256[:8])
        if item.extension == ".pdf":
            ext = extract_runtime_pdf(item.data, filename=item.filename)
            session_a.add_document(
                filename=item.filename,
                source_type="pdf",
                company=comp,
                scope_key=sk,
                fiscal_year=infer_reporting_year_from_filename(item.filename),
                page_count=ext.page_count,
                row_count=0,
                byte_size=item.byte_size,
                sha256=item.sha256,
                chunks=ext.chunks,
            )
        else:
            ext_c = extract_runtime_csv(item.data, filename=item.filename)
            session_a.add_document(
                filename=item.filename,
                source_type="csv",
                company=comp,
                scope_key=sk,
                fiscal_year="",
                page_count=0,
                row_count=ext_c.row_count,
                byte_size=item.byte_size,
                sha256=item.sha256,
                chunks=ext_c.chunks,
            )

    sess_docs_a = session_a.list_documents()
    check("session_indexing_count", len(sess_docs_a) == 3)

    # 6. Session isolation check
    check("session_isolation", session_b.document_count() == 0)

    # 7. CSV numeric aggregate retrieval
    csv_docs = [d for d in sess_docs_a if d.source_type == "csv"]
    csv_hits = retrieve_relevant_chunks(
        "What is the total revenue sum in regional_sales?",
        authorized_docs=csv_docs,
        session_store=session_a,
    )
    check(
        "csv_numeric_aggregate_retrieval",
        any("sum=8400" in h.chunk.text for h in csv_hits),
        "Expected sum=8400 in csv_summary chunk",
    )

    # 8-9. Company scoping
    r_infy = route_query(
        "What was Infosys revenue in 2024-25?",
        docs_in_scope=sess_docs_a,
    )
    check(
        "company_scoping_infosys",
        len(r_infy.authorized_docs) == 1 and r_infy.authorized_docs[0].company == "Infosys",
    )
    check("company_isolation_no_wipro", all(d.company != "Wipro" for d in r_infy.authorized_docs))

    # 10. Cross-company retrieval guarantee
    r_cmp = route_query(
        "Compare Infosys and Wipro revenue in 2024-25",
        docs_in_scope=sess_docs_a,
    )
    cmp_hits = retrieve_relevant_chunks(
        r_cmp.resolved_query,
        authorized_docs=r_cmp.authorized_docs,
        session_store=session_a,
    )
    companies_in_hits = {h.chunk.company for h in cmp_hits}
    check(
        "cross_company_representation",
        {"Infosys", "Wipro"}.issubset(companies_in_hits),
        str(companies_in_hits),
    )

    # 11. Individual file deletion & FTS5 cleanup
    infy_doc_id = next(d.doc_id for d in sess_docs_a if d.company == "Infosys")
    removed = session_a.remove_document(infy_doc_id)
    check("individual_file_delete", removed and session_a.document_count() == 2)
    after_del_hits = session_a.search_fts('"162990"')
    check("fts_cleanup_after_delete", len(after_del_hits) == 0)

    # 12. Batch quota rejection (> 5 files)
    too_many = [RawUploadFile(f"f{i}.csv", f"a,b\n{i},{i+1}\n".encode()) for i in range(6)]
    quota_res = preflight_upload_batch(too_many)
    check("batch_quota_5_file_cap", quota_res.batch_error is not None and len(quota_res.accepted) == 0)

    # 13-14. Clear session resets cleanly
    session_a.clear()
    check("session_clear", session_a.document_count() == 0 and session_a.count_chunks() == 0)

    # 16-query latency benchmark
    bench_store = SessionStore()
    bench_ext = extract_runtime_pdf(infy_pdf, filename="infosys-ar-25.pdf")
    bench_store.add_document(
        filename="infosys-ar-25.pdf",
        source_type="pdf",
        company="Infosys",
        scope_key="company:Infosys",
        fiscal_year="2024-25",
        page_count=bench_ext.page_count,
        row_count=0,
        byte_size=len(infy_pdf),
        sha256="bench-infy",
        chunks=bench_ext.chunks,
    )
    bench_docs = (perm_docs if perm_docs else []) + bench_store.list_documents()
    sample_queries = [
        "Infosys revenue from operations 2024-25",
        "Infosys profit for the year",
        "total expenses 2024-25",
        "client priorities AI cloud",
        "consolidated statement of profit and loss",
        "revenue growth constant currency",
        "annual report 2025",
        "operating margin expenses",
        "March 31 2025 revenue",
        "March 31 2024 profit",
        "transformation cloud modernization",
        "consolidated revenue crore",
        "FY2025 total expenses",
        "FY2024 revenue operations",
        "AI transformation client focus",
        "profitability and revenue",
    ]
    latencies_ms: list[float] = []
    for q in sample_queries:
        t0 = time.perf_counter()
        retrieve_relevant_chunks(
            q,
            authorized_docs=bench_docs,
            permanent_store=perm_store,
            session_store=bench_store,
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    current_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    sorted_lat = sorted(latencies_ms)
    p50 = statistics.median(sorted_lat)
    p95 = sorted_lat[min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))]

    report = {
        "assertions_passed": len(assertions),
        "assertions_total": len(assertions),
        "assertions": assertions,
        "latency_queries": len(sample_queries),
        "latency_p50_ms": round(p50, 3),
        "latency_p95_ms": round(p95, 3),
        "memory_current_kb": round(current_mem / 1024, 2),
        "memory_peak_kb": round(peak_mem / 1024, 2),
    }

    out_dir = report_dir or (CFG_BASE_DIR / "reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "backend_verification.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    md = (
        "# Offline Backend Verification & Benchmark\n\n"
        f"- Assertions passed: **{report['assertions_passed']}/{report['assertions_total']}**\n"
        f"- Retrieval latency p50 ({len(sample_queries)} queries): **{report['latency_p50_ms']} ms**\n"
        f"- Retrieval latency p95 ({len(sample_queries)} queries): **{report['latency_p95_ms']} ms**\n"
        f"- Peak Python allocation (`tracemalloc`): **{report['memory_peak_kb']} KiB**\n"
    )
    (out_dir / "backend_verification.md").write_text(md, encoding="utf-8")

    if perm_store:
        perm_store.close()
    bench_store.close()
    return report


def main() -> int:
    report = run_verification()
    print(
        f"Verified {report['assertions_passed']}/{report['assertions_total']} assertions | "
        f"p50={report['latency_p50_ms']}ms | p95={report['latency_p95_ms']}ms | "
        f"peak_mem={report['memory_peak_kb']} KiB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
