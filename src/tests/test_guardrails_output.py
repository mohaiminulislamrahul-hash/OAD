"""Tests for output guardrails."""

import pytest

from src.agents.components import product_to_item
from src.agents.mocks import MockRetriever
from src.agents.schemas import UserPreferences
from src.guardrails.output_guardrails import (
    CatalogVerificationGuardrail,
    ExplanationGroundingGuardrail,
    OutputFormatGuardrail,
    OutputSafetyGuardrail,
    default_output_guardrails,
    validate_output,
)


@pytest.fixture
def retriever():
    return MockRetriever()


def build(retriever, item_id="MOCK-RACE-PS5", explanation="Matches your request for racing games."):
    metadata = retriever.get_by_id(item_id).metadata
    rec = product_to_item(metadata, explanation)
    return {
        "draft_response": f"Here are my picks.\n1. **{rec.title}** - $999.00\n   *Why:* {rec.explanation}",
        "recommendations": [rec],
        "retrieved_items": [metadata],
        "preferences": UserPreferences(product_type="game", category="PlayStation 5", max_price=50),
    }


def test_valid_catalog_item_and_constraints(retriever):
    assert CatalogVerificationGuardrail(retriever).check(build(retriever)).passed


@pytest.mark.parametrize("field,fake", [
    ("title", "Imaginary title"), ("description", "Fabricated description"),
    ("price", 1), ("average_rating", 5.0), ("brand", "Made-up brand"),
    ("features", ["Teleportation"]), ("image_url", "https://evil.example/offer"),
])
def test_forged_card_fields_are_rejected(retriever, field, fake):
    s = build(retriever)
    s["recommendations"][0] = s["recommendations"][0].model_copy(update={field: fake})
    result = CatalogVerificationGuardrail(retriever).check(s)
    assert not result.passed and result.reason == f"catalog_field_mismatch:{field}"


def test_nonexistent_product_cannot_be_recommended(retriever):
    s = build(retriever)
    s["recommendations"][0] = s["recommendations"][0].model_copy(update={"item_id": "MADE-UP"})
    s["retrieved_items"] = []
    assert CatalogVerificationGuardrail(retriever).check(s).reason == "unknown_product_id"


def test_nonretrieved_and_feedback_excluded_product(retriever):
    s = build(retriever)
    s["retrieved_items"] = [{"item_id": "OTHER"}]
    assert CatalogVerificationGuardrail(retriever).check(s).reason == "product_not_in_retrieved_candidates"
    s = build(retriever)
    s["disliked_ids"] = [s["recommendations"][0].item_id]
    assert CatalogVerificationGuardrail(retriever).check(s).reason == "product_excluded_by_feedback"


def test_duplicate_and_too_many_items(retriever):
    s = build(retriever)
    s["recommendations"].append(s["recommendations"][0])
    assert CatalogVerificationGuardrail(retriever).check(s).reason == "duplicate_product_id"
    s["recommendations"] *= 4
    assert CatalogVerificationGuardrail(retriever).check(s).reason == "too_many_recommendations"


def test_enforce_price_platform_rating_and_unknown_price(retriever):
    s = build(retriever)
    s["preferences"] = UserPreferences(max_price=5)
    assert CatalogVerificationGuardrail(retriever).check(s).reason == "maximum_price_mismatch"
    s["preferences"] = UserPreferences(min_rating=5)
    assert CatalogVerificationGuardrail(retriever).check(s).reason == "minimum_rating_mismatch"
    s["preferences"] = UserPreferences(category="Nintendo Switch")
    assert CatalogVerificationGuardrail(retriever).check(s).reason == "platform_filter_mismatch"
    s = build(retriever, "MOCK-HEADSET-NOPRICE")
    s["preferences"] = UserPreferences(max_price=50)
    assert CatalogVerificationGuardrail(retriever).check(s).reason == "maximum_price_mismatch"


def test_unsupported_price_rating_feature_and_spec(retriever):
    for explanation, code in [
        ("Only $1000!", "unsupported_price_claim"),
        ("Rated 5.0/5!", "unsupported_rating_claim"),
        ("It supports Bluetooth.", "unsupported_feature:bluetooth"),
        ("It has a 500h battery.", "unsupported_numeric_specification"),
        ("A guaranteed winning experience!", "unsubstantiated_guarantee"),
    ]:
        result = ExplanationGroundingGuardrail(retriever).check(build(retriever, explanation=explanation))
        assert result.reason == code, (explanation, result)


def test_supported_explanation_facts_and_budget_are_allowed(retriever):
    metadata = retriever.get_by_id("MOCK-HEADSET-PC").metadata
    s = {"recommendations": [product_to_item(metadata, "Wireless headset with noise-cancelling mic for $49.00")],
         "preferences": UserPreferences(max_price=50)}
    assert ExplanationGroundingGuardrail(retriever).check(s).passed


def test_output_safety_blocks_html_and_phishing(retriever):
    for content in ["<script>alert(1)</script>", "Please send your password", 
                    "[pay here](https://evil.example/charge)"]:
        s = build(retriever)
        s["draft_response"] = content
        assert not OutputSafetyGuardrail().check(s).passed


def test_deterministic_formatting_removes_invented_summary_and_price(retriever):
    s = build(retriever)
    result = OutputFormatGuardrail().check(s)
    assert result.passed and result.sanitized_text
    assert "Speed Rivals" in result.sanitized_text
    assert "$999.00" not in result.sanitized_text
    assert "$" in result.sanitized_text and "Why:" in result.sanitized_text
    assert "Tell me what to change" in result.sanitized_text


def test_clarifying_response_does_not_require_product_cards(retriever):
    s = {"recommendations": [], "draft_response": "Which platform do you use?"}
    for g in default_output_guardrails(retriever):
        result = g.check(s)
        assert result.passed


def test_legacy_text_validator_fails_closed_for_unlisted_names(retriever):
    doc = retriever.get_by_id("MOCK-RACE-PS5")
    assert validate_output(f"1. **{doc.metadata['title']}**", [doc])[0]
    assert not validate_output("1. **Fake game**", [doc])[0]
    assert not validate_output("", [doc])[0]
