import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
EVAL_RESULTS = ROOT / "evals" / "results.json"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agent import run_agent  # noqa: E402

st.set_page_config(
    page_title="StayIQ — Rental Market Intelligence",
    page_icon="🏡",
    layout="wide",
)

PRESET_QUESTIONS = [
    (
        "Hot tub price impact",
        "Do listings with a hot tub charge more than listings without one in Asheville? Give exact counts, averages, and medians.",
    ),
    (
        "Compare listing 22944749",
        "How does listing 22944749's price compare to similar comparable listings?",
    ),
    (
        "Reviews for listing 197263",
        "Analyze guest review complaints for listing 197263 and suggest improvements backed by hosting guidance.",
    ),
    (
        "Missing revenue guard",
        "What is the exact annual revenue and occupancy rate of listing 22944749?",
    ),
    (
        "Dataset totals",
        "How many total listings are in the Asheville dataset, and how many have a non-null price?",
    ),
]

# Sidebar: Data limitations & model artifacts
with st.sidebar:
    st.title("StayIQ")
    st.caption("Asheville, NC — Inside Airbnb Intelligence Agent")
    st.divider()
    st.subheader("Data Limitations")
    st.warning(
        "- **No revenue or occupancy data** in the dataset; missing figures are disclosed rather than estimated.\n"
        "- **Snapshot scope**: Asheville listings only; NULL prices are excluded from averages/medians.\n"
        "- **Uncontrolled comparisons**: raw amenity splits do not isolate causal effects."
    )
    st.divider()
    metrics_path = ROOT / "models" / "price_model_metrics.json"
    if metrics_path.exists():
        st.subheader("Price Model Metrics")
        st.json(json.loads(metrics_path.read_text(encoding="utf-8")))

st.title("StayIQ — AI-Powered Rental Market & Listing Intelligence")
st.write(
    "Ask evidence-backed questions about Asheville short-term rentals using SQL analytics, "
    "comparable listings, ML price estimation, guest review complaints, and hosting RAG."
)

tab_agent, tab_evals = st.tabs(["Agent Workspace", "Eval Results"])

with tab_agent:
    st.markdown("**Quick prompts**")
    cols = st.columns(2)
    for idx, (label, q) in enumerate(PRESET_QUESTIONS):
        with cols[idx % 2]:
            if st.button(label, key=f"preset_{idx}", width="stretch"):
                st.session_state["query_input"] = q

    query = st.text_area(
        "Question",
        key="query_input",
        height=90,
        placeholder="e.g., Compare listing 22944749 against similar listings...",
    )

    run_clicked = st.button("Run Agent", type="primary")

    if run_clicked and query.strip():
        with st.spinner("Running tools and synthesizing grounded answer..."):
            out = run_agent(query.strip())

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Model", out.get("model", "n/a"))
        m2.metric(
            "Tool Calls",
            out.get(
                "tool_calls",
                len([t for t in out.get("trace", []) if "tool" in t]),
            ),
        )
        m3.metric("Tokens", out.get("total_tokens", 0))
        m4.metric("Latency (s)", round(float(out.get("seconds", 0.0)), 2))

        st.subheader("Answer")
        st.markdown(out.get("answer", ""))

        with st.expander("Execution Trace & Tool Arguments", expanded=False):
            trace = out.get("trace", [])
            if trace:
                st.json(trace)
            else:
                st.info("No tool trace recorded for this run.")
    elif run_clicked:
        st.error("Please enter a question first.")

with tab_evals:
    if EVAL_RESULTS.exists():
        data = json.loads(EVAL_RESULTS.read_text(encoding="utf-8"))
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Pass Rate", f"{data.get('pass_rate', 0)}%")
        c2.metric("Passed", f"{data.get('passed', 0)}/{data.get('total', 0)}")
        c3.metric("Total Tokens", data.get("total_tokens", 0))
        c4.metric("Total Time (s)", data.get("total_seconds", 0))

        rows = data.get("results", [])
        if rows:
            st.dataframe(
                [
                    {
                        "id": r.get("id"),
                        "category": r.get("category"),
                        "passed": r.get("passed"),
                        "tools": ", ".join(r.get("used_tools", [])),
                        "seconds": r.get("seconds"),
                        "tokens": r.get("tokens"),
                        "missing_terms": ", ".join(r.get("missing_terms", [])),
                    }
                    for r in rows
                ],
                width="stretch",
            )
    else:
        st.info("No `evals/results.json` found yet. Run `python evals/run_eval.py` first.")