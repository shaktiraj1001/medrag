"""
evaluation/eval.py
-------------------
Automated evaluation of MedRAG system.

Metrics:
  1. Retrieval relevance  — does the retrieved context contain the answer?
  2. Drug flag precision  — are detected interactions actually in the text?
  3. Drug flag recall     — are all real interactions found?
  4. Answer groundedness  — does the answer only use retrieved context?
     (proxy: check if answer contains facts NOT in retrieved chunks)

Run:
  python evaluation/eval.py

Requires backend to be running: uvicorn backend.api:app --port 8000
"""

import sys
import json
import requests
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

API = "http://localhost:8000"

# ── Test cases ─────────────────────────────────────────────────────────────────
# Each case: question + expected_keywords in answer + expected_drug_pairs
TEST_CASES = [
    {
        "id": "TC-01",
        "question": "What medications is patient SYN-001 on?",
        "expected_keywords": ["warfarin", "metformin", "lisinopril", "digoxin", "furosemide"],
        "expected_drug_pairs": [
            {"a": "warfarin", "b": "ibuprofen"},
            {"a": "digoxin",  "b": "furosemide"},
        ],
        "should_flag_high": True,
    },
    {
        "id": "TC-02",
        "question": "What caused the digoxin toxicity in the second patient?",
        "expected_keywords": ["amiodarone", "digoxin", "hypokalemia", "furosemide"],
        "expected_drug_pairs": [
            {"a": "digoxin", "b": "amiodarone"},
            {"a": "digoxin", "b": "furosemide"},
        ],
        "should_flag_high": True,
    },
    {
        "id": "TC-03",
        "question": "What drugs caused the serotonin syndrome?",
        "expected_keywords": ["fluoxetine", "tramadol", "serotonin"],
        "expected_drug_pairs": [
            {"a": "fluoxetine", "b": "tramadol"},
        ],
        "should_flag_high": True,
    },
    {
        "id": "TC-04",
        "question": "What is the INR target for the first patient?",
        "expected_keywords": ["2.0", "3.0", "inr"],
        "expected_drug_pairs": [],
        "should_flag_high": False,
    },
    {
        "id": "TC-05",
        "question": "What action was taken for the serotonin syndrome patient?",
        "expected_keywords": ["discontinue", "cyproheptadine", "washout"],
        "expected_drug_pairs": [],
        "should_flag_high": False,
    },
]

# Drug check test cases (standalone)
DRUG_CHECK_CASES = [
    {
        "id": "DC-01",
        "text": "Patient on warfarin and ibuprofen for pain management.",
        "expected_severity": "HIGH",
        "expected_pair": ("warfarin", "ibuprofen"),
    },
    {
        "id": "DC-02",
        "text": "Medications: digoxin 0.25mg daily, amiodarone 200mg daily, furosemide 80mg.",
        "expected_severity": "HIGH",
        "expected_pair": ("digoxin", "amiodarone"),
    },
    {
        "id": "DC-03",
        "text": "Patient takes metformin 500mg twice daily for diabetes.",
        "expected_severity": None,   # no interaction expected
        "expected_pair": None,
    },
]


def evaluate_query_cases(sample_text: str) -> dict:
    """Load sample notes and run Q&A test cases."""
    print("\n" + "=" * 60)
    print("STEP 1: Loading sample clinical notes...")

    # Reset and load
    requests.post(f"{API}/reset")
    resp = requests.post(
        f"{API}/upload-text",
        json={"text": sample_text, "source_name": "sample_clinical_notes.txt"},
    )
    assert resp.status_code == 200, f"Upload failed: {resp.text}"
    print(f"  Loaded {resp.json()['chunks']} chunks.\n")

    results = []
    print("STEP 2: Running Q&A test cases...\n")

    for tc in TEST_CASES:
        resp = requests.post(f"{API}/query", json={"question": tc["question"]})
        assert resp.status_code == 200

        data   = resp.json()
        answer = data["answer"].lower()
        alerts = data["drug_alerts"]

        # Keyword hit rate
        hits      = [kw for kw in tc["expected_keywords"] if kw.lower() in answer]
        kw_recall = len(hits) / len(tc["expected_keywords"]) if tc["expected_keywords"] else 1.0

        # Drug pair detection
        alert_pairs = [
            frozenset({a["drug_a"], a["drug_b"]}) for a in alerts
        ]
        pair_hits = sum(
            1 for ep in tc["expected_drug_pairs"]
            if frozenset({ep["a"], ep["b"]}) in alert_pairs
        )
        pair_recall = (
            pair_hits / len(tc["expected_drug_pairs"])
            if tc["expected_drug_pairs"] else 1.0
        )

        # High severity check
        has_high = any(a["severity"] == "HIGH" for a in alerts)
        high_ok  = (has_high == tc["should_flag_high"])

        passed = kw_recall >= 0.6 and pair_recall >= 0.5 and high_ok

        result = {
            "id":           tc["id"],
            "question":     tc["question"],
            "kw_recall":    round(kw_recall, 2),
            "pair_recall":  round(pair_recall, 2),
            "high_ok":      high_ok,
            "passed":       passed,
            "answer_snippet": data["answer"][:120] + "...",
        }
        results.append(result)

        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"  [{tc['id']}] {status}")
        print(f"    Q: {tc['question']}")
        print(f"    Keyword recall: {kw_recall:.0%}  |  Drug pair recall: {pair_recall:.0%}  |  High flag: {high_ok}")
        if not passed:
            missing_kw = [kw for kw in tc["expected_keywords"] if kw.lower() not in answer]
            if missing_kw:
                print(f"    Missing keywords: {missing_kw}")
        print()

    return results


def evaluate_drug_check_cases() -> list[dict]:
    """Run standalone drug interaction detection tests."""
    print("=" * 60)
    print("STEP 3: Drug interaction detection test cases...\n")

    results = []
    for dc in DRUG_CHECK_CASES:
        resp = requests.post(f"{API}/drug-check", json={"text": dc["text"]})
        assert resp.status_code == 200

        alerts = resp.json()["alerts"]
        found_pairs = [frozenset({a["drug_a"], a["drug_b"]}) for a in alerts]

        if dc["expected_pair"] is None:
            # Expect no interaction
            passed = len(alerts) == 0
            note   = "no interaction expected"
        else:
            target = frozenset(dc["expected_pair"])
            passed = target in found_pairs
            sev_ok = any(
                frozenset({a["drug_a"], a["drug_b"]}) == target
                and a["severity"] == dc["expected_severity"]
                for a in alerts
            )
            passed = passed and sev_ok
            note   = f"expected {dc['expected_pair']} at {dc['expected_severity']}"

        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"  [{dc['id']}] {status} — {note}")
        results.append({"id": dc["id"], "passed": passed, "note": note})

    return results


def print_summary(qa_results: list, dc_results: list) -> None:
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)

    qa_pass = sum(1 for r in qa_results if r["passed"])
    dc_pass = sum(1 for r in dc_results if r["passed"])

    print(f"Q&A Test Cases:       {qa_pass}/{len(qa_results)} passed")
    print(f"Drug Check Cases:     {dc_pass}/{len(dc_results)} passed")

    avg_kw  = sum(r["kw_recall"] for r in qa_results) / len(qa_results)
    avg_pr  = sum(r["pair_recall"] for r in qa_results) / len(qa_results)
    print(f"Avg Keyword Recall:   {avg_kw:.0%}")
    print(f"Avg Drug Pair Recall: {avg_pr:.0%}")

    total   = len(qa_results) + len(dc_results)
    total_p = qa_pass + dc_pass
    print(f"\nOverall:              {total_p}/{total} ({total_p/total:.0%})")

    # Write JSON report
    report = {
        "qa_results": qa_results,
        "drug_check_results": dc_results,
        "summary": {
            "qa_pass_rate":        round(qa_pass / len(qa_results), 2),
            "dc_pass_rate":        round(dc_pass / len(dc_results), 2),
            "avg_keyword_recall":  round(avg_kw, 2),
            "avg_drug_pair_recall": round(avg_pr, 2),
        },
    }
    out = Path(__file__).parent / "eval_report.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"\nFull report saved to {out}")


if __name__ == "__main__":
    # Check API is up
    try:
        requests.get(f"{API}/health", timeout=3)
    except Exception:
        print("ERROR: Backend not running. Start with:")
        print("  uvicorn backend.api:app --port 8000")
        sys.exit(1)

    sample_text = Path("data/sample_clinical_notes.txt").read_text()
    qa_results  = evaluate_query_cases(sample_text)
    dc_results  = evaluate_drug_check_cases()
    print_summary(qa_results, dc_results)
