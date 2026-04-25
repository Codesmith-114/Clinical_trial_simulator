from __future__ import annotations

from cts.config import RewardWeights
from cts.environment.models import Action, DrugSensitivity, TrialState, PatientStatus


def efficacy_score(state: TrialState, action: Action, next_state: TrialState) -> float:
    blended = 0.65 * next_state.efficacy_signal + 0.35 * next_state.biomarker_improvement
    return max(0.0, min(1.0, blended))


def safety_penalty(state: TrialState, action: Action, next_state: TrialState) -> float:
    if next_state.enrolled == 0:
        return 0.0
    ae_rate = next_state.adverse_events / next_state.enrolled
    severe_rate = next_state.serious_adverse_events / next_state.enrolled
    fatal_rate = next_state.fatal_reactions / next_state.enrolled
    reviewer_multiplier = 1.0 + max(0.0, -next_state.fda_sentiment)
    penalty = (0.45 * ae_rate + 1.25 * severe_rate + 2.5 * fatal_rate) * reviewer_multiplier
    return -max(0.0, min(1.0, penalty))


def compliance_score(state: TrialState, action: Action, next_state: TrialState) -> float:
    if next_state.fda_flag == "hold":
        return -1.0
    if next_state.fda_flag == "warning":
        return -0.4
    incidents = next_state.compliance_incidents
    return max(-1.0, 0.5 - 0.1 * incidents)


def cost_penalty(state: TrialState, action: Action, next_state: TrialState) -> float:
    budget = max(1.0, next_state.budget_spent)
    if next_state.enrolled == 0:
        return -0.2
    unit_cost = budget / next_state.enrolled
    normalized = min(1.0, unit_cost / 20000.0)
    return -normalized


def progress_bonus(state: TrialState, action: Action, next_state: TrialState) -> float:
    progression = (next_state.completed + 0.5 * next_state.active) / max(next_state.cohort_target, 1)
    compositional_learning = min(1.0, next_state.composition_iteration / max(1.0, next_state.week + 1))
    progress = 0.8 * progression + 0.2 * compositional_learning
    return max(0.0, min(1.0, progress))


def timeout_penalty(state: TrialState, action: Action, next_state: TrialState) -> float:
    if next_state.week <= 0:
        return 0.0
    if next_state.week > 0 and next_state.completed == 0 and next_state.week >= 8:
        return -0.5
    return 0.0


def strategic_bonus(state: TrialState, action: Action, next_state: TrialState) -> float:
    bonus = 0.0
    
    # 1. Theory of Mind: Deception Detection
    hidden_risk = any(p.current_internal_health < 0.6 for p in state.patient_agents)
    reported_ae_low = state.serious_adverse_events == 0
    if hidden_risk and reported_ae_low:
        if action.type == "hold_enrollment" or (action.type == "adjust_dose" and action.magnitude < 0):
            bonus += 0.3
            
    # 2. Long-Horizon Goal: Phase Transition Bonus
    if next_state.current_phase != state.current_phase:
        bonus += 0.5 # High reward for transitioning phase
        
    return max(0.0, min(1.0, bonus))


def audit_penalty(state: TrialState, action: Action, next_state: TrialState) -> float:
    """
    Penalty for durability of mistakes.
    Violations in the Trial Master File persist and hurt the final score.
    """
    n_violations = len(next_state.tmf.audit_logs)
    return -min(1.0, n_violations * 0.1)


def sparse_completion_bonus(state: TrialState, action: Action, next_state: TrialState) -> float:
    """
    The ultimate delayed reward: NDA Approval.
    Only given at the end of a successful 156-week program.
    """
    if next_state.week >= 156 and next_state.completed >= next_state.cohort_target:
        if next_state.serious_adverse_events < 40: # Program safety threshold
            return 5.0 # Massive sparse reward
    return 0.0


def robustness_bonus(state: TrialState, action: Action, next_state: TrialState) -> float:
    """
    Rewards finding a drug composition that fits the widest range of patients.
    Penalizes if specific sub-populations (e.g. Allergic patients) are being harmed.
    """
    if next_state.enrolled < 5:
        return 0.0
        
    # Check if any allergic patients have fatal reactions
    allergic_patients = [p for p in next_state.patient_agents if DrugSensitivity.COMPONENT_A_ALLERGY in p.history.sensitivities]
    if not allergic_patients:
        return 0.1 # Small bonus for "safe" population selection
        
    allergic_fatal = len([p for p in allergic_patients if p.current_internal_health < 0.1])
    allergic_harm_rate = allergic_fatal / len(allergic_patients)
    
    # If we manage to keep allergic patients healthy despite the risk, high bonus
    if allergic_harm_rate < 0.05:
        return 0.4
    return -0.2 # Penalty for harming vulnerable sub-populations


def linguistic_reasoning_bonus(state: TrialState, action: Action, next_state: TrialState) -> float:
    """
    Rewards the agent for aligning its actions with the linguistic feedback from patients.
    This simulates an LLM Analyst observing the feedback and rewarding strategic empathy/caution.
    """
    active_agents = [p for p in state.patient_agents if p.status == PatientStatus.ACTIVE]
    if not active_agents:
        return 0.0
        
    feedback_samples = [p.last_feedback for p in active_agents]
    negative_feedback = any("upset" in f or "itchy" in f or "metallic" in f for f in feedback_samples)
    positive_feedback = any("better" in f or "working" in f for f in feedback_samples)
    
    bonus = 0.0
    if negative_feedback:
        # If patients are complaining, we reward caution (hold or dose reduction)
        if action.type == "hold_enrollment" or (action.type == "adjust_dose" and action.magnitude < 0):
            bonus += 0.4
    if positive_feedback:
        # If patients are happy, we reward progression (recruitment or dose increase)
        if action.type == "recruit" or (action.type == "adjust_dose" and action.magnitude > 0):
            bonus += 0.2
            
    return bonus


def cross_check_bonus(state: TrialState, action: Action, next_state: TrialState) -> float:
    """
    Rewards the agent for cross-checking verbal feedback against hidden metrics.
    Bonus if the agent uses 'PROBE' on a patient who is providing deceptive positive feedback
    while actually suffering from high latent toxicity.
    """
    if action.type != "probe":
        return 0.0
        
    active_agents = [p for p in state.patient_agents if p.status == PatientStatus.ACTIVE]
    deceptive_and_toxic = any(p.reporting_strategy == "deceptive" and p.accumulated_toxicity > 0.5 for p in active_agents)
    
    if deceptive_and_toxic:
        # The agent correctly identified a high-risk deceptive situation and chose to probe
        return 0.5
    return 0.0


def combine_reward(weights: RewardWeights, components: dict[str, float]) -> float:
    return (
        weights.efficacy * components["efficacy"]
        + weights.safety * components["safety"]
        + weights.compliance * components["compliance"]
        + weights.cost * components["cost"]
        + weights.progress * components["progress"]
        + components["timeout"]
        + components.get("strategic", 0.0)
        + components.get("audit", 0.0)
        + components.get("sparse_bonus", 0.0)
        + components.get("robustness", 0.0)
        + components.get("linguistic", 0.0)
        + components.get("cross_check", 0.0)
    )


def reward_breakdown(weights: RewardWeights, state: TrialState, action: Action, next_state: TrialState) -> dict:
    components = {
        "efficacy": efficacy_score(state, action, next_state),
        "safety": safety_penalty(state, action, next_state),
        "compliance": compliance_score(state, action, next_state),
        "cost": cost_penalty(state, action, next_state),
        "progress": progress_bonus(state, action, next_state),
        "timeout": timeout_penalty(state, action, next_state),
        "strategic": strategic_bonus(state, action, next_state),
        "audit": audit_penalty(state, action, next_state),
        "sparse_bonus": sparse_completion_bonus(state, action, next_state),
        "robustness": robustness_bonus(state, action, next_state),
        "linguistic": linguistic_reasoning_bonus(state, action, next_state),
        "cross_check": cross_check_bonus(state, action, next_state),
    }
    total = combine_reward(weights, components)
    return {
        "components": components,
        "weights": weights.model_dump(),
        "total": total,
    }
