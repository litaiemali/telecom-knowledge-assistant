from backend.app.agents.workflow import (
    classify,
    evidence_node,
    extract_budget_params,
    resolve_document,
    route_after_evidence,
    run_agent,
)

GUIDE_QUESTION = (
    "Calculate the optical link budget for a 10 km fibre link with 0.35 dB/km attenuation, "
    "four connectors at 0.5 dB each, and two splices at 0.1 dB each."
)


def test_routing():
    assert classify(GUIDE_QUESTION) == "budget"
    assert classify("What is the role of an OLT?") == "docs"
    assert classify("Show me page 13 of telecom_manual") == "page"
    assert classify("What attenuation does GPON allow per km?") == "docs"


def test_extraction_of_the_guide_example():
    params, missing, assumptions = extract_budget_params(GUIDE_QUESTION)
    assert missing == [] and assumptions == []
    assert params["fibre_km"] == 10
    assert params["attenuation_db_per_km"] == 0.35
    assert (params["connectors"], params["connector_loss_db"]) == (4, 0.5)
    assert (params["splices"], params["splice_loss_db"]) == (2, 0.1)


def test_missing_attenuation_is_reported():
    _, missing, _ = extract_budget_params("Calculate the link budget for a 10 km fibre with 2 connectors at 0.5 dB")
    assert len(missing) == 1 and "dB/km" in missing[0]


def test_unspecified_connector_loss_is_an_explicit_assumption():
    params, missing, assumptions = extract_budget_params(
        "Calculate the budget for a 5 km link at 0.35 dB/km with 2 connectors"
    )
    assert missing == []
    assert params["connector_loss_db"] == 0.5
    assert any("assumed" in a for a in assumptions)


def test_budget_route_end_to_end_gives_5_7_db_without_llm_or_database():
    result = run_agent(GUIDE_QUESTION)
    assert result["route"] == "budget"
    assert "5.7 dB" in result["answer"]
    assert "not a link acceptance test" in result["answer"]
    assert result["sources"] == []


def test_missing_values_are_asked_for_instead_of_guessed():
    result = run_agent("Calculate the link budget for a 10 km link with 2 connectors at 0.5 dB")
    assert "I still need" in result["answer"]
    assert "total loss" not in result["answer"].lower()


def test_evidence_check():
    weak = evidence_node({"chunks": [{"score": 0.05}]})
    strong = evidence_node({"chunks": [{"score": 0.6}]})
    assert weak["evidence_ok"] is False and strong["evidence_ok"] is True
    assert route_after_evidence(weak) == "refuse"
    assert route_after_evidence(strong) == "generate"
    assert evidence_node({"chunks": []})["evidence_ok"] is False


def test_document_aliases():
    assert resolve_document("show page 13 of G.984.1") == "telecom_manual"
    assert resolve_document("page 51 of g.9807.1") == "G.9807.1"
    assert resolve_document("show page 3") is None