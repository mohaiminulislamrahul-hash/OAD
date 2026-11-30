"""Input and output guardrail classes."""

from src.guardrails.base import Guardrail, GuardrailResult, PassThroughGuardrail
from src.guardrails.input_guardrails import (
    EmptyInputGuardrail,
    InappropriateLanguageGuardrail,
    OffTopicGuardrail,
    PromptInjectionGuardrail,
    default_input_guardrails,
    validate_input,
)

__all__ = [
    "Guardrail", "GuardrailResult", "PassThroughGuardrail",
    "EmptyInputGuardrail", "InappropriateLanguageGuardrail",
    "OffTopicGuardrail", "PromptInjectionGuardrail", "default_input_guardrails",
    "validate_input", "validate_output", "default_output_guardrails",
    "CatalogVerificationGuardrail", "ExplanationGroundingGuardrail",
    "OutputSafetyGuardrail", "OutputFormatGuardrail",
]


def __getattr__(name: str):
    if name in {"validate_output", "default_output_guardrails",
                "CatalogVerificationGuardrail", "ExplanationGroundingGuardrail",
                "OutputSafetyGuardrail", "OutputFormatGuardrail"}:
        from importlib import import_module
        return getattr(import_module("src.guardrails.output_guardrails"), name)
    raise AttributeError(name)
