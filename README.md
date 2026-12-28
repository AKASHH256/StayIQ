# StayIQ — Rental Market Intelligence Agent

AI-powered rental market and listing intelligence agent built on the Inside Airbnb (Asheville, NC) snapshot. Combines a tool-calling agent loop, SQLite analytics, ML price benchmarking, review intelligence, ChromaDB RAG, an automated eval harness, and a Streamlit UI with execution traces.

## Demo & Evals

### Agent Workspace
![StayIQ Agent Workspace](assets/stayiq-workspace.png)

### Grounded Market Answer & Evidence
![StayIQ Grounded Answer](assets/stayiq-answer.png)

### Evaluation Suite (5/6 — 83.3% Baseline)
![StayIQ Evaluation Results](assets/stayiq-evals.png)

## Architecture

* **Agent & Tools (`src/agent.py`, `src/agent_tools.py`):** Tool-calling loop, evidence grounding, confidence notes, and execution traces
* **SQL Analytics (`src/sql_tool.py`):** Listing counts, price averages/medians, and amenity splits from SQLite
* **Price Model (`src/price_model.py`, `src/comparables.py`, `models/`):** Regression benchmark (`price_model.joblib`, `price_model_metrics.json`) and comparable listings
* **Review Intelligence (`src/review_tool.py`):** Guest sentiment and recurring listing complaints
* **RAG (`src/rag_ingest.py`, `src/rag_tool.py`, `docs/rag_sources.json`):** ChromaDB retrieval for hosting guidance and methodology
* **UI (`app.py`):** Streamlit workspace with sidebar limitations, model metrics, and eval tab
* **Evals (`evals/run_eval.py`, `evals/results.json`):** Pass rate, tool traces, latency, tokens, and failure diagnostics (83.3% / 5/6)

## Quickstart

```powershell
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
# Add GROQ_API_KEY=... to .env
python evals/run_eval.py
streamlit run app.py
