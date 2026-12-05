import re
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from backend.app.agents.calculator import format_budget, optical_budget
from backend.app.agents.tools import get_document_page, search_documents
from backend.app.retrieval import rag

NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}
COUNT = r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten)"
DECIMAL = r"(\d+(?:\.\d+)?)"

# Words a user may use for a document -> text matched against stored titles.
DOC_ALIASES = {
    "telecom_manual": "telecom_manual",
    "g.984.1": "telecom_manual",
    "gpon manual": "telecom_manual",
    "g.9807.1": "G.9807.1",
    "xgs-pon standard": "G.9807.1",
}


class AgentState(TypedDict, total=False):
    question: str
    route: str
    chunks: list[dict]
    evidence_ok: bool
    answer: str
    sources: list[dict]
    steps: list[str]


# ---------- Routing and extraction (deterministic, no LLM) ----------

def classify(question: str) -> str:
    """Return 'page', 'budget' or 'docs'."""
    q = question.lower()
    has_page = re.search(r"\bpage\s+\d+\b", q)
    if has_page and (re.search(r"\b(show|display|open|read|get|give|print)\b", q) or " of " in q):
        return "page"
    if re.search(r"\d\s*(km|kilomet)", q) and re.search(r"budget|calculate|compute|estimate", q):
        return "budget"
    return "docs"


def _to_number(token: str) -> float:
    return float(NUMBER_WORDS.get(token, token))


def _loss_after(text: str, end: int) -> float | None:
    """Find 'X dB' right after a component, stopping at the next comma / 'and' / full stop."""
    tail = re.split(r",|;|\band\b|\.\s", text[end:end + 60])[0]
    match = re.search(DECIMAL + r"\s*db", tail)
    return float(match.group(1)) if match else None


def extract_budget_params(question: str) -> tuple[dict, list[str], list[str]]:
    """Return (parameters, missing required values, assumptions made)."""
    q = question.lower()
    missing, assumptions = [], []
    params = {
        "fibre_km": None, "attenuation_db_per_km": None,
        "connectors": 0, "connector_loss_db": 0.5,
        "splices": 0, "splice_loss_db": 0.1,
        "splitter_loss_db": 0.0, "margin_db": 0.0,
    }

    m = re.search(DECIMAL + r"\s*(?:km|kilomet\w*)", q)
    if m:
        params["fibre_km"] = float(m.group(1))
    m = re.search(DECIMAL + r"\s*db\s*(?:/|per)\s*km", q)
    if m:
        params["attenuation_db_per_km"] = float(m.group(1))

    for word, count_key, loss_key, default in (
        ("connectors?", "connectors", "connector_loss_db", 0.5),
        ("splices?", "splices", "splice_loss_db", 0.1),
    ):
        m = re.search(r"\b" + COUNT + r"\s+" + word + r"\b", q)
        if m:
            params[count_key] = int(_to_number(m.group(1)))
            loss = _loss_after(q, m.end())
            if loss is None:
                assumptions.append(f"{loss_key.split('_')[0]} loss not given: assumed {default} dB each")
            else:
                params[loss_key] = loss

    m = re.search(r"splitter[^0-9]{0,25}" + DECIMAL + r"\s*db", q) or re.search(DECIMAL + r"\s*db\s*splitter", q)
    if m:
        params["splitter_loss_db"] = float(m.group(1))
    m = re.search(r"margin[^0-9]{0,25}" + DECIMAL + r"\s*db", q) or re.search(DECIMAL + r"\s*db\s*margin", q)
    if m:
        params["margin_db"] = float(m.group(1))

    if params["fibre_km"] is None:
        missing.append("fibre length in km (for example '10 km')")
    if params["attenuation_db_per_km"] is None:
        missing.append("fibre attenuation in dB/km (for example '0.35 dB/km')")
    return params, missing, assumptions


def resolve_document(question: str) -> str | None:
    q = question.lower()
    for alias, target in DOC_ALIASES.items():
        if alias in q:
            return target
    return None


def sources_from(answer: str, chunks: list[dict]) -> list[dict]:
    """Sources come from the metadata of the passages supplied, never from the model's text."""
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer) if 1 <= int(n) <= len(chunks)})
    sources, seen = [], set()
    for n in cited:
        chunk = chunks[n - 1]
        key = (chunk["document"], chunk["page"])
        if key not in seen:
            seen.add(key)
            sources.append({"document": chunk["document"], "page": chunk["page"], "chunk_index": chunk["chunk_index"]})
    return sources


# ---------- Graph nodes ----------

def _steps(state: AgentState, message: str) -> list[str]:
    return state.get("steps", []) + [message]


def classify_node(state: AgentState) -> dict:
    route = classify(state["question"])
    return {"route": route, "steps": _steps(state, f"classify -> {route}")}


def budget_node(state: AgentState) -> dict:
    params, missing, assumptions = extract_budget_params(state["question"])
    if missing:
        answer = "To calculate the optical budget I still need: " + "; ".join(missing) + "."
        return {"answer": answer, "sources": [], "steps": _steps(state, "budget -> missing values")}

    result = optical_budget(**params)
    lines = [
        format_budget(result),
        "",
        "Formula: total = fibre_km x dB/km + connectors x connector loss "
        "+ splices x splice loss + splitter loss + margin.",
    ]
    if assumptions:
        lines += ["", "Assumptions: " + "; ".join(assumptions) + "."]
    return {
        "answer": "\n".join(lines),
        "sources": [],
        "steps": _steps(state, f"budget -> calculator ({result['total_loss_db']} dB)"),
    }


def page_node(state: AgentState) -> dict:
    question = state["question"]
    page = int(re.search(r"\bpage\s+(\d+)\b", question.lower()).group(1))
    document = resolve_document(question)
    if document is None:
        return {
            "answer": "Which document? For example: 'show page 13 of telecom_manual' or 'page 51 of G.9807.1'.",
            "sources": [],
            "steps": _steps(state, "page -> document not recognised"),
        }
    result = get_document_page(document, page)
    if not result["found"]:
        return {
            "answer": f"I found no stored text for page {page} of '{document}'.",
            "sources": [],
            "steps": _steps(state, "page -> not found"),
        }
    return {
        "answer": f"{result['document']}, PDF page {page}:\n\n{result['text']}",
        "sources": [{"document": result["document"], "page": page, "chunk_index": None}],
        "steps": _steps(state, f"page -> lookup ({document}, p{page})"),
    }


def retrieve_node(state: AgentState) -> dict:
    chunks = search_documents(state["question"], top_k=rag.TOP_K)
    return {"chunks": chunks, "steps": _steps(state, f"retrieve -> {len(chunks)} passages")}


def evidence_node(state: AgentState) -> dict:
    chunks = state.get("chunks", [])
    ok = bool(chunks) and max(c["score"] for c in chunks) >= rag.MIN_SCORE
    return {"evidence_ok": ok, "steps": _steps(state, f"check_evidence -> {'sufficient' if ok else 'insufficient'}")}


def route_after_evidence(state: AgentState) -> str:
    return "generate" if state.get("evidence_ok") else "refuse"


def generate_node(state: AgentState) -> dict:
    chunks = state["chunks"]
    user_prompt = f"Context:\n\n{rag.build_context(chunks)}\n\nQuestion: {state['question']}"
    answer = rag.call_llm(rag.SYSTEM_PROMPT, user_prompt)
    return {"answer": answer, "sources": sources_from(answer, chunks), "steps": _steps(state, "generate -> answer")}


def refuse_node(state: AgentState) -> dict:
    return {"answer": rag.NOT_FOUND, "sources": [], "steps": _steps(state, "refuse -> not enough evidence")}


# ---------- Graph ----------

def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("classify", classify_node)
    graph.add_node("budget", budget_node)
    graph.add_node("page", page_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("check_evidence", evidence_node)
    graph.add_node("generate", generate_node)
    graph.add_node("refuse", refuse_node)

    graph.add_edge(START, "classify")
    graph.add_conditional_edges(
        "classify",
        lambda state: state["route"],
        {"budget": "budget", "page": "page", "docs": "retrieve"},
    )
    graph.add_edge("budget", END)
    graph.add_edge("page", END)
    graph.add_edge("retrieve", "check_evidence")
    graph.add_conditional_edges("check_evidence", route_after_evidence, {"generate": "generate", "refuse": "refuse"})
    graph.add_edge("generate", END)
    graph.add_edge("refuse", END)
    return graph.compile()


_graph = None


def run_agent(question: str) -> dict:
    """Run the workflow and return answer, sources, route and the list of steps taken."""
    global _graph
    if _graph is None:
        _graph = build_graph()
    state = _graph.invoke({"question": question})
    return {
        "answer": state["answer"],
        "sources": state.get("sources", []),
        "route": state["route"],
        "steps": state["steps"],
        "retrieved": state.get("chunks", []),
    }


if __name__ == "__main__":
    import sys

    question = sys.argv[1] if len(sys.argv) > 1 else "What is the role of an OLT?"
    result = run_agent(question)
    print(f"\nQuestion: {question}")
    print("Steps: " + " | ".join(result["steps"]))
    print(f"\n{result['answer']}\n")
    if result["sources"]:
        print("Sources:")
        for s in result["sources"]:
            print(f"  - {s['document']}, page {s['page']}")