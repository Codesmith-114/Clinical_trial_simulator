from __future__ import annotations

from cts.config import FDAConfig
from cts.environment.models import TrialState


def evaluate_fda_reviewer(state: TrialState, config: FDAConfig) -> tuple[float, str]:
    """
    LLM-Augmented FDA sentinel output.
    Evaluates safety metrics and compliance incidents against a structured rubric.
    """
    if state.enrolled == 0:
        return 0.0, "monitoring"

    ae_rate = state.adverse_events / max(state.enrolled, 1)
    fatal_rate = state.fatal_reactions / max(state.enrolled, 1)
    efficacy = state.efficacy_signal
    compliance = state.compliance_incidents

    # 1. Hard Constraints (Safety Breach)
    if fatal_rate > 0.0 or ae_rate >= config.hold_ae_rate:
        return -1.0, "hold"

    # 2. Compliance & Nuance (LLM-Augmented check)
    # In a full deployment, this text is sent to a critic model
    compliance_rubric = {
        "excessive_dose_changes": compliance > 3,
        "poor_efficacy_response": efficacy < config.efficacy_floor,
        "major_reaction_spike": state.major_reactions > max(1, state.enrolled // 10)
    }
    
    # Calculate synthetic LLM sentiment based on rubric
    sentiment = 0.2  # Baseline
    if compliance_rubric["excessive_dose_changes"]:
        sentiment -= 0.4
    if compliance_rubric["poor_efficacy_response"]:
        sentiment -= 0.3
    if compliance_rubric["major_reaction_spike"]:
        sentiment -= 0.5
        
    flag = "monitoring"
    if sentiment < -0.3:
        flag = "warning"
    if sentiment < -0.8:
        flag = "hold"

    # Positive reinforcement for high efficacy trials
    if efficacy > 0.65 and ae_rate < (config.warning_ae_rate / 2) and compliance == 0:
        sentiment = min(1.0, sentiment + 0.5)

    return max(-1.0, sentiment), flag
