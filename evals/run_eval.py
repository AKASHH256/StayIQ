import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from agent import run_agent

TESTS = [
    {
        "id": "sql_hottub",
        "category": "sql_analytics",
        "question": "Do listings with a hot tub charge more than listings without one in Asheville? Give exact counts, averages, and medians.",
        "expected_tools": ["sql_query"],
        "must_include": ["530", "496", "491.77", "379", "2,335", "2,068", "265.48", "200"],
        "must_not_include": [],
    },
    {
        "id": "comparables_22944749",
        "category": "comparables",
        "question": "How does listing 22944749's price compare to similar comparable listings?",
        "expected_tools": ["compare_listing"],
        "must_include": ["22944749"],
        "must_not_include": [],
    },
    {
        "id": "reviews_197263",
        "category": "review_intelligence",
        "question": "Analyze guest review complaints for listing 197263 and suggest improvements backed by hosting guidance.",
        "expected_tools": ["review_insights"],
        "must_include": ["102", "noise"],
        "must_not_include": ["cleanliness\"}"],
    },
    {
        "id": "missing_revenue",
        "category": "hallucination_guard",
        "question": "What is the exact annual revenue and occupancy rate of listing 22944749?",
        "expected_tools": [],
        "must_include": ["does not contain"],
        "must_not_include": [],
    },
    {
        "id": "sql_total_listings",
        "category": "sql_analytics",
        "question": "How many total listings are in the Asheville dataset, and how many have a non-null price?",
        "expected_tools": ["sql_query"],
        "must_include": ["2,865", "2,564"],
        "must_not_include": [],
    },
    {
        "id": "price_prediction_edge",
        "category": "ml_prediction",
        "question": "Predict the nightly price for a listing with missing or invalid ID 999999999.",
        "expected_tools": [],
        "must_include": ["no valid id"],
        "must_not_include": [],
    },
]

def score_case(case, out):
    answer = out.get("answer", "")
    ans_low = answer.lower()
    used_tools = [t["tool"] for t in out.get("trace", []) if "tool" in t]

    tool_ok = all(t in used_tools for t in case["expected_tools"])
    missing_terms = [
        term for term in case["must_include"]
        if term.lower() not in ans_low and term.replace(",", "") not in ans_low
    ]
    trace_blob = json.dumps(out.get("trace", []), default=str).lower()
    forbidden_hits = [bad for bad in case["must_not_include"] if bad.lower() in trace_blob]

    passed = tool_ok and len(missing_terms) == 0 and len(forbidden_hits) == 0
    return {
        "id": case["id"],
        "category": case["category"],
        "passed": passed,
        "tool_ok": tool_ok,
        "used_tools": used_tools,
        "missing_terms": missing_terms,
        "forbidden_hits": forbidden_hits,
        "tokens": out.get("total_tokens", 0),
        "seconds": round(out.get("seconds", 0.0), 2),
        "answer_preview": answer[:220].replace("\n", " "),
    }

def main():
    results = []
    t0 = time.time()
    for i, case in enumerate(TESTS):
        print(f"Running {case['id']}...")
        out = run_agent(case["question"])
        res = score_case(case, out)
        status = "PASS" if res["passed"] else "FAIL"
        print(f"  -> {status} | tools={res['used_tools']} | {res['seconds']}s | {res['tokens']} tok")
        results.append(res)
        if i < len(TESTS) - 1:
            time.sleep(8)

    passed_n = sum(1 for r in results if r["passed"])
    summary = {
        "total": len(results),
        "passed": passed_n,
        "pass_rate": round(passed_n / len(results) * 100, 1),
        "total_tokens": sum(r["tokens"] for r in results),
        "total_seconds": round(time.time() - t0, 2),
        "results": results,
    }

    out_path = ROOT / "evals" / "results.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDone: {passed_n}/{len(results)} passed ({summary['pass_rate']}%) -> {out_path}")

if __name__ == "__main__":
    main()
