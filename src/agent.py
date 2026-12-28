"""StayIQ agent (LangGraph version) - robust message handling.

Run:  python src\agent.py "your question"
"""
import json
import operator
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Annotated, TypedDict, Any

from dotenv import load_dotenv
from groq import Groq
from langgraph.graph import END, StateGraph

from agent_tools import TOOL_FUNCTIONS, TOOL_SCHEMAS
from sql_tool import get_schema

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env", override=True)

MODEL = os.environ.get("AGENT_MODEL", "openai/gpt-oss-20b")
TRACE_DIR = ROOT / "data" / "traces"
MAX_TOOL_CHARS = 8000
MAX_STEPS = 6

PROMPT_HEAD = """You are StayIQ, an evidence-based analyst for short-term rental listings in
Asheville, NC (Inside Airbnb snapshot scraped 2026-09-19).

Rules:
1. Get facts from tools. Never invent numbers, listing ids or quotes. Copy listing ids from tool results.
2. Use only the tools the question needs. Stop calling tools once you have enough evidence.
3. If a tool returns ok=false, read the error. Fix a bad SQL query once; otherwise say the evidence is unavailable.
4. The data has NO bookings, revenue or occupancy. Price is a quoted asking price for one short stay, not a yearly rate. Never claim a listing earns or loses money, and never claim an action will cause better results.
5. Keep three kinds of statements apart: (a) dataset findings (name the tool), (b) Airbnb hosting guidance (give the page title and URL; it is Airbnb's advice, not proof of results), (c) your own inference (label it as inference).
6. Mention Airbnb guidance ONLY if you called search_guidance in this conversation. Never cite guidance from memory. If search_guidance returns relevant=false, or passages that do not answer the question, say that the 8 Airbnb pages in the knowledge base do not cover it. Never claim that Airbnb itself has no guidance on a topic.
7. Compute percentages and differences only from numbers in tool results, and state the denominator. If unsure, run another SQL query to compute them. Every average must come with the number of rows it covers (COUNT over the same filtered rows), and say whether a number covers all listings or only listings that have a price.
8. Comparisons between groups (for example listings with and without an amenity) and comparisons with comparable listings are not fully controlled for size, location or quality. Say so, and do not recommend actions as if the difference were caused by the amenity. Averages are pulled up by a few very expensive listings: say so.
9. For text search in SQL use instr(lower(column), 'text') > 0, because LIKE is not available. If the user gives no listing id, find it with SQL first.
10. SQLite has no median function. Median of price: SELECT price FROM listings WHERE price IS NOT NULL ORDER BY price LIMIT 1 OFFSET (SELECT COUNT(*) FROM listings WHERE price IS NOT NULL) / 2. Use a median next to the average when prices are compared.
11. If a tool result has a notes field, pass its limitations on in your answer. Review theme counts come from a keyword + VADER + LLM pipeline checked on only 49 hand-labelled sentences, and complaints phrased neutrally can be missed, so use at most medium confidence for them.

Answer format (keep it short):
Summary: 1-2 sentences.
Findings: bullet points with the numbers.
Evidence: which tool gave each finding; guidance titles with URLs.
Recommendations: only if the question asks for advice or actions; otherwise skip this section. Each action must be tied to a finding.
Limitations and confidence: high, medium or low, and why. For comparisons between groups use at most medium confidence and say they are not controlled for size, location or quality.

Database schema:
"""


def system_prompt() -> str:
    return PROMPT_HEAD + get_schema()


def _short(obj, n=300):
    s = json.dumps(obj, default=str)
    return s if len(s) <= n else s[:n] + "..."


def call_tool(name: str, args: dict) -> dict:
    fn = TOOL_FUNCTIONS.get(name)
    if fn is None:
        return {"ok": False, "error": f"Unknown tool '{name}'."}
    try:
        return fn(**args)
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


def to_dict_messages(messages: list) -> list[dict]:
    """Force every message into a plain OpenAI-style dict."""
    out = []
    for m in messages:
        if isinstance(m, dict):
            role = m.get("role") or m.get("type")
            content = m.get("content", "") or ""
            entry = {"role": role, "content": content}
            if m.get("tool_calls"):
                entry["tool_calls"] = m["tool_calls"]
            if m.get("tool_call_id"):
                entry["tool_call_id"] = m["tool_call_id"]
            out.append(entry)
            continue

        # LangChain-style object
        role = getattr(m, "type", None) or getattr(m, "role", None)
        if role == "human":
            role = "user"
        elif role == "ai":
            role = "assistant"
        content = getattr(m, "content", "") or ""
        entry = {"role": role, "content": content}

        raw_tcs = getattr(m, "tool_calls", None)
        if raw_tcs:
            tcs = []
            for tc in raw_tcs:
                if isinstance(tc, dict):
                    tcs.append(tc)
                else:
                    # try common attributes
                    tc_id = getattr(tc, "id", "")
                    name = getattr(tc, "name", None)
                    args = getattr(tc, "args", None)
                    if name is None and hasattr(tc, "function"):
                        name = tc.function.name
                        args = tc.function.arguments
                    if isinstance(args, dict):
                        args = json.dumps(args)
                    tcs.append({
                        "id": tc_id,
                        "type": "function",
                        "function": {
                            "name": name or "",
                            "arguments": args or "{}",
                        }
                    })
            entry["tool_calls"] = tcs

        tc_id = getattr(m, "tool_call_id", None)
        if tc_id:
            entry["tool_call_id"] = tc_id

        out.append(entry)
    return out


def extract_tool_calls(msg) -> list[dict]:
    """Return a list of {id, name, arguments} from any message shape."""
    if isinstance(msg, dict):
        raw = msg.get("tool_calls") or []
    else:
        raw = getattr(msg, "tool_calls", None) or []

    result = []
    for tc in raw:
        if isinstance(tc, dict):
            # OpenAI style
            if "function" in tc:
                result.append({
                    "id": tc.get("id", ""),
                    "name": tc["function"].get("name", ""),
                    "arguments": tc["function"].get("arguments", "{}"),
                })
            else:
                # already flat
                result.append({
                    "id": tc.get("id", ""),
                    "name": tc.get("name", ""),
                    "arguments": tc.get("arguments", "{}"),
                })
        else:
            # object
            tc_id = getattr(tc, "id", "")
            name = getattr(tc, "name", None)
            args = getattr(tc, "args", None)
            if name is None and hasattr(tc, "function"):
                name = getattr(tc.function, "name", "")
                args = getattr(tc.function, "arguments", "{}")
            if isinstance(args, dict):
                args = json.dumps(args)
            result.append({
                "id": tc_id,
                "name": name or "",
                "arguments": args or "{}",
            })
    return result


# ---------- State ----------

class AgentState(TypedDict):
    messages: Annotated[list, operator.add]   # plain OpenAI-style dicts, appended as-is
    question: str
    step: int
    trace: list
    tokens: int
    final: str | None


# ---------- Nodes ----------

def llm_node(state: AgentState) -> dict:
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    messages = to_dict_messages(state["messages"])

    if state["step"] >= MAX_STEPS:
        messages = messages + [{
            "role": "user",
            "content": (
                "Step limit reached. Write the final answer now using only the "
                "evidence above, and say what is missing."
            )
        }]
        tool_choice = "none"
    else:
        tool_choice = "auto"

    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOL_SCHEMAS,
            tool_choice=tool_choice,
            temperature=0,
            max_completion_tokens=3000,
        )
    except Exception as e:
        return {
            "trace": state["trace"] + [{
                "step": state["step"] + 1,
                "event": "llm_error",
                "error": f"{type(e).__name__}: {str(e)[:200]}"
            }],
            "final": f"The language model call failed ({type(e).__name__}), so there is no answer.",
            "step": state["step"] + 1,
        }

    tokens = state["tokens"] + (resp.usage.total_tokens if resp.usage else 0)
    msg = resp.choices[0].message

    if not msg.tool_calls:
        return {
            "messages": [{"role": "assistant", "content": msg.content or ""}],
            "final": msg.content or "",
            "tokens": tokens,
            "step": state["step"] + 1,
        }

    assistant_msg = {
        "role": "assistant",
        "content": msg.content or "",
        "tool_calls": [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                },
            }
            for tc in msg.tool_calls
        ],
    }
    return {
        "messages": [assistant_msg],
        "tokens": tokens,
        "step": state["step"] + 1,
        "final": None,
    }


def tool_node(state: AgentState) -> dict:
    last = state["messages"][-1]
    tool_calls = extract_tool_calls(last)

    new_messages = []
    new_trace = list(state["trace"])

    for tc in tool_calls:
        name = tc["name"]
        raw_args = tc["arguments"]
        tc_id = tc["id"]

        try:
            args = json.loads(raw_args or "{}")
        except json.JSONDecodeError:
            args = None

        t0 = time.time()
        if args is None:
            result = {"ok": False, "error": "Tool arguments were not valid JSON."}
        else:
            result = call_tool(name, args)

        new_trace.append({
            "step": state["step"],
            "tool": name,
            "args": args,
            "ok": result.get("ok") if isinstance(result, dict) else None,
            "error": result.get("error") if isinstance(result, dict) else None,
            "seconds": round(time.time() - t0, 2),
            "result_preview": _short(result),
        })

        content = json.dumps(result, default=str)
        if len(content) > MAX_TOOL_CHARS:
            content = content[:MAX_TOOL_CHARS] + " ...[truncated]"

        new_messages.append({
            "role": "tool",
            "tool_call_id": tc_id,
            "content": content,
        })

    return {
        "messages": new_messages,
        "trace": new_trace,
    }


def should_continue(state: AgentState) -> str:
    if state.get("final") is not None:
        return "end"
    last = state["messages"][-1]
    tool_calls = extract_tool_calls(last)
    if tool_calls:
        return "tools"
    return "end"


def build_graph():
    g = StateGraph(AgentState)
    g.add_node("llm", llm_node)
    g.add_node("tools", tool_node)
    g.set_entry_point("llm")
    g.add_conditional_edges("llm", should_continue, {
        "tools": "tools",
        "end": END,
    })
    g.add_edge("tools", "llm")
    return g.compile()


graph = build_graph()


def run_agent(question: str) -> dict:
    started = time.time()
    initial = {
        "messages": [
            {"role": "system", "content": system_prompt()},
            {"role": "user", "content": question},
        ],
        "question": question,
        "step": 0,
        "trace": [],
        "tokens": 0,
        "final": None,
    }
    try:
        result = graph.invoke(initial, config={"recursion_limit": 25})
    except Exception as e:  # never crash the app because the graph failed
        result = {"messages": [], "tokens": 0,
                  "final": f"The agent stopped because of an error ({type(e).__name__}).",
                  "trace": [{"event": "graph_error",
                             "error": f"{type(e).__name__}: {str(e)[:200]}"}]}

    final = result.get("final") or ""
    if not final:
        for m in reversed(result["messages"]):
            if isinstance(m, dict) and m.get("role") == "assistant" and m.get("content"):
                final = m["content"]
                break
            content = getattr(m, "content", None)
            if content:
                final = content
                break

    run = {
        "question": question,
        "answer": final,
        "model": MODEL,
        "trace": result["trace"],
        "tool_calls": sum(1 for t in result["trace"] if "tool" in t),
        "total_tokens": result["tokens"],
        "seconds": round(time.time() - started, 1),
    }

    TRACE_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    (TRACE_DIR / f"{stamp}.json").write_text(
        json.dumps(run, indent=2, default=str), encoding="utf-8"
    )
    return run


def _safe(text: str) -> str:
    for bad, good in ("\u2248", "~"), ("\u202f", " "), ("\u2009", " "), ("\u2192", "->"), \
            ("\u2265", ">="), ("\u2264", "<="), ("\u2011", "-"), ("\u2010", "-"), ("\u2260", "!="):
        text = text.replace(bad, good)
    return text.encode("cp1252", "replace").decode("cp1252")


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]).strip()
    if not q:
        sys.exit('Usage: python src\\agent.py "your question"')
    out = run_agent(q)
    print("\nTOOL TRACE")
    for t in out["trace"]:
        if "tool" in t:
            args_str = _safe(json.dumps(t["args"], default=str)[:150])
            err = f" | {t['error']}" if t.get("error") else ""
            print(f"  step {t['step']}: {t['tool']}({args_str}) -> ok={t['ok']} in {t['seconds']}s{err}")
        else:
            print("  event:", _safe(json.dumps(t, default=str)))
    print(f"\nmodel={out['model']} | tool calls={out['tool_calls']} | "
          f"tokens={out['total_tokens']} | {out['seconds']}s\n")
    print(_safe(out["answer"]))