"""
NeuroAid — Clinical Explanations

Generates human-readable clinical summaries from model outputs.
Combines concept bottleneck scores, risk predictions, uncertainty,
and OOD status into a structured explanation.

Output format designed for clinician consumption — not raw numbers.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ClinicalExplanation:
    """Structured clinical explanation for a screening result."""
    # Overall risk summary
    risk_summary: str
    # Per-disorder explanations
    disorder_explanations: dict[str, str]
    # Key contributing factors
    key_factors: list[str]
    # Confidence assessment
    confidence_statement: str
    # Recommended clinical actions
    recommendations: list[str]
    # Caveats and limitations
    caveats: list[str]


def generate_explanation(
    risk_scores: dict[str, float],
    concept_scores: Optional[dict[str, float]] = None,
    uncertainty: Optional[dict[str, float]] = None,
    ood_level: str = "in_distribution",
    conformal_sets: Optional[dict[str, set]] = None,
    modality_weights: Optional[dict[str, float]] = None,
) -> ClinicalExplanation:
    """
    Generate a clinical explanation from model outputs.

    Args:
        risk_scores: {"parkinsons": 0.78, "depression": 0.23, "cognitive": 0.45}
        concept_scores: Optional concept bottleneck activations.
        uncertainty: Optional per-disorder uncertainty values.
        ood_level: "in_distribution", "ood_warning", or "ood_critical".
        conformal_sets: Optional conformal prediction sets.
        modality_weights: Optional modality contribution weights.

    Returns:
        ClinicalExplanation with structured text.
    """
    pd_risk = risk_scores.get("parkinsons", 0)
    dep_risk = risk_scores.get("depression", 0)
    mci_risk = risk_scores.get("cognitive", 0)

    # ---- Risk Summary ----
    high_risks = []
    if pd_risk >= 0.5:
        high_risks.append(f"Parkinson's Disease ({pd_risk:.0%})")
    if dep_risk >= 0.5:
        high_risks.append(f"Depression ({dep_risk:.0%})")
    if mci_risk >= 0.5:
        high_risks.append(f"Cognitive Decline ({mci_risk:.0%})")

    if not high_risks:
        risk_summary = "All screened disorders are below the clinical threshold. No immediate concerns identified."
    elif len(high_risks) == 1:
        risk_summary = f"Elevated risk detected for {high_risks[0]}. Further clinical evaluation recommended."
    else:
        risk_summary = f"Elevated risk detected for: {', '.join(high_risks)}. Comprehensive clinical evaluation recommended."

    # ---- Per-Disorder Explanations ----
    disorder_explanations = {
        "parkinsons": _explain_pd(pd_risk, concept_scores),
        "depression": _explain_depression(dep_risk, concept_scores),
        "cognitive": _explain_cognitive(mci_risk, concept_scores),
    }

    # ---- Key Factors ----
    key_factors = _extract_key_factors(concept_scores)

    # ---- Confidence Statement ----
    confidence_statement = _build_confidence(uncertainty, ood_level, conformal_sets)

    # ---- Recommendations ----
    recommendations = _build_recommendations(pd_risk, dep_risk, mci_risk, ood_level)

    # ---- Caveats ----
    caveats = [
        "This is an AI screening tool and does NOT constitute a clinical diagnosis.",
        "All results should be interpreted by a qualified healthcare professional.",
        "Model performance may vary across demographics not represented in training data.",
    ]
    if ood_level != "in_distribution":
        caveats.insert(0,
            "WARNING: This sample may be outside the model's training distribution. "
            "Results should be interpreted with additional caution."
        )

    return ClinicalExplanation(
        risk_summary=risk_summary,
        disorder_explanations=disorder_explanations,
        key_factors=key_factors,
        confidence_statement=confidence_statement,
        recommendations=recommendations,
        caveats=caveats,
    )


def _explain_pd(risk: float, concepts: Optional[dict] = None) -> str:
    """Generate PD-specific explanation."""
    if risk < 0.3:
        base = "Parkinson's Disease risk is LOW."
    elif risk < 0.7:
        base = "Parkinson's Disease risk is MODERATE."
    else:
        base = "Parkinson's Disease risk is HIGH."

    if concepts:
        factors = []
        if concepts.get("masked_facies", 0) > 0.5:
            factors.append("reduced facial expressiveness (masked facies)")
        if concepts.get("prosody_flatness", 0) > 0.5:
            factors.append("monotone speech pattern")
        if concepts.get("speech_rate", 0) > 0.5:
            factors.append("reduced speech rate")
        if concepts.get("reaction_slowness", 0) > 0.5:
            factors.append("psychomotor slowing")
        if concepts.get("blink_rate", 0) > 0.5:
            factors.append("reduced blink rate")

        if factors:
            base += f" Contributing factors: {', '.join(factors)}."

    return base


def _explain_depression(risk: float, concepts: Optional[dict] = None) -> str:
    """Generate depression-specific explanation."""
    if risk < 0.3:
        base = "Depression risk is LOW."
    elif risk < 0.7:
        base = "Depression risk is MODERATE."
    else:
        base = "Depression risk is HIGH."

    if concepts:
        factors = []
        if concepts.get("voice_quality", 0) > 0.5:
            factors.append("voice quality changes")
        if concepts.get("facial_asymmetry", 0) > 0.5:
            factors.append("facial expression changes")
        if concepts.get("fatigue_indicator", 0) > 0.5:
            factors.append("behavioral fatigue patterns")
        if concepts.get("attention_lapses", 0) > 0.5:
            factors.append("attention difficulties")

        if factors:
            base += f" Contributing factors: {', '.join(factors)}."

    return base


def _explain_cognitive(risk: float, concepts: Optional[dict] = None) -> str:
    """Generate MCI-specific explanation."""
    if risk < 0.3:
        base = "Cognitive decline risk is LOW."
    elif risk < 0.7:
        base = "Cognitive decline risk is MODERATE."
    else:
        base = "Cognitive decline risk is HIGH."

    if concepts:
        factors = []
        if concepts.get("memory_span", 0) > 0.5:
            factors.append("reduced working memory capacity")
        if concepts.get("typing_irregularity", 0) > 0.5:
            factors.append("motor planning difficulties")
        if concepts.get("attention_lapses", 0) > 0.5:
            factors.append("sustained attention deficits")
        if concepts.get("reaction_slowness", 0) > 0.5:
            factors.append("slowed processing speed")

        if factors:
            base += f" Contributing factors: {', '.join(factors)}."

    return base


def _extract_key_factors(concepts: Optional[dict] = None) -> list[str]:
    """Extract top contributing factors from concept scores."""
    if not concepts:
        return ["Insufficient concept data for detailed factor analysis."]

    sorted_concepts = sorted(concepts.items(), key=lambda x: x[1], reverse=True)
    factors = []
    for name, score in sorted_concepts[:5]:
        if score > 0.3:
            level = "elevated" if score > 0.7 else "mildly elevated"
            readable = name.replace("_", " ").title()
            factors.append(f"{readable}: {level} ({score:.0%})")

    return factors if factors else ["All concept scores within normal range."]


def _build_confidence(
    uncertainty: Optional[dict] = None,
    ood_level: str = "in_distribution",
    conformal_sets: Optional[dict] = None,
) -> str:
    """Build confidence/reliability statement."""
    parts = []

    if ood_level == "in_distribution":
        parts.append("Sample is within the model's training distribution.")
    elif ood_level == "ood_warning":
        parts.append("CAUTION: Sample is at the edge of the training distribution.")
    else:
        parts.append("WARNING: Sample appears OUTSIDE the training distribution. Results may be unreliable.")

    if uncertainty:
        max_u = max(uncertainty.values())
        if max_u < 0.10:
            parts.append("Model confidence is HIGH.")
        elif max_u < 0.20:
            parts.append("Model confidence is MODERATE.")
        else:
            parts.append("Model confidence is LOW — consider deferring to clinical assessment.")

    if conformal_sets:
        n_ambiguous = sum(1 for s in conformal_sets.values() if len(s) > 1)
        if n_ambiguous > 0:
            parts.append(
                f"{n_ambiguous} disorder(s) have ambiguous conformal predictions — "
                "formal statistical guarantee suggests deferral to clinician."
            )

    return " ".join(parts)


def _build_recommendations(pd: float, dep: float, mci: float, ood: str) -> list[str]:
    """Build clinical action recommendations."""
    recs = []

    if ood == "ood_critical":
        recs.append("Disregard AI screening results and proceed with standard clinical assessment.")
        return recs

    if pd >= 0.5:
        recs.append("Referral to neurologist for motor and DaTscan evaluation.")
    if dep >= 0.5:
        recs.append("Administer PHQ-9 or Hamilton Depression Rating Scale.")
    if mci >= 0.5:
        recs.append("Administer MoCA and consider comprehensive neuropsychological testing.")

    if pd >= 0.7 and mci >= 0.5:
        recs.append("Consider PD-MCI overlap assessment (PD with cognitive impairment).")

    if not recs:
        recs.append("No immediate clinical action recommended based on screening results.")
        recs.append("Consider routine follow-up screening in 6-12 months.")

    return recs
