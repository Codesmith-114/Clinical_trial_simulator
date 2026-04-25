from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List


class ActionType(str, Enum):
    RECRUIT = "recruit"
    ADJUST_DOSE = "adjust_dose"
    UPDATE_COMPOSITION = "update_composition"
    HOLD_ENROLLMENT = "hold_enrollment"
    FILE_INTERIM_REPORT = "file_interim_report"
    IMPLEMENT_AMENDMENT = "implement_amendment"
    NOOP = "noop"
    NEGOTIATE = "negotiate"
    SIGNAL = "signal"
    PROBE = "probe"
    PROVIDE_INCENTIVE = "provide_incentive"


class DrugSensitivity(str, Enum):
    NONE = "none"
    COMPONENT_A_ALLERGY = "allergy_a"
    COMPONENT_B_INTOLERANCE = "intolerance_b"
    GENETIC_RAPID_METABOLIZER = "rapid_metabolizer"
    PRE_EXISTING_RENAL_IMPAIRMENT = "renal_impairment"


@dataclass
class MedicalHistory:
    sensitivities: List[DrugSensitivity] = field(default_factory=list)
    has_diabetes_complications: bool = False
    prior_drug_exposure: bool = False
    weight_kg: float = 70.0


class PatientStatus(str, Enum):
    ACTIVE = "active"
    DROPPED_OUT = "dropped_out"
    COMPLETED = "completed"


class DiseaseType(str, Enum):
    TYPE2_DIABETES = "type2_diabetes"
    HYPERTENSION = "hypertension"
    NSCLC = "nsclc"


class ReactionSeverity(str, Enum):
    NONE = "none"
    MINOR = "minor"
    MAJOR = "major"
    FATAL = "fatal"


class ProgramPhase(str, Enum):
    PHASE_I = "phase_1"
    PHASE_II = "phase_2"
    PHASE_III = "phase_3"
    REGULATORY_REVIEW = "regulatory_review"
    MARKETED = "marketed"


@dataclass
class AuditEntry:
    week: int
    severity: str # 'INFO', 'WARNING', 'CRITICAL'
    rule_id: str
    message: str
    impact: float

@dataclass
class TrialMasterFile:
    """
    Durable long-term state that persists across context windows.
    Contains historical audit logs, protocol amendment history, and long-term safety trends.
    """
    protocol_version: str = "1.0"
    audit_logs: List[AuditEntry] = field(default_factory=list)
    major_amendments: int = 0
    cumulative_serious_ae_rate: float = 0.0
    regulatory_submission_readiness: float = 0.0
    site_performance_metrics: Dict[str, float] = field(default_factory=dict)
    latent_toxicity_reservoir: float = 0.0 # Delayed toxicity that will manifest later


class ManagerGoal(str, Enum):
    RECRUIT_PHASE = "recruit_phase"
    SAFETY_MONITOR_PHASE = "safety_monitor_phase"
    DOSE_OPTIMIZATION = "dose_optimization"
    STABILIZATION = "stabilization"
    REGULATORY_SUBMISSION = "regulatory_submission"
    PHASE_TRANSITION = "phase_transition"


@dataclass
class Action:
    type: ActionType
    magnitude: float = 0.0
    composition: Dict[str, float] = field(default_factory=dict)
    message: str = ""


@dataclass
class TrialState:
    week: int = 0
    stage_name: str = "stage1"
    cohort_target: int = 10
    enrolled: int = 0
    active: int = 0
    completed: int = 0
    dropped_out: int = 0
    adverse_events: int = 0
    serious_adverse_events: int = 0
    budget_spent: float = 0.0
    dose_level: float = 1.0
    disease: DiseaseType = DiseaseType.TYPE2_DIABETES
    composition: Dict[str, float] = field(default_factory=lambda: {"a": 0.34, "b": 0.33, "c": 0.33})
    virtual_population_size: int = 1_000_000
    sample_batch_size: int = 2048
    composition_iteration: int = 0
    efficacy_signal: float = 0.0
    biomarker_improvement: float = 0.0
    fatal_reactions: int = 0
    minor_reactions: int = 0
    major_reactions: int = 0
    compliance_incidents: int = 0
    interim_reports_filed: int = 0
    recruitment_hold: bool = False
    fda_sentiment: float = 0.0
    fda_flag: str = "monitoring"
    adverse_event_log: List[int] = field(default_factory=list)
    patient_agents: List['PatientMicroAgent'] = field(default_factory=list)
    current_goal: ManagerGoal = ManagerGoal.RECRUIT_PHASE
    manager_goal_history: List[ManagerGoal] = field(default_factory=list)
    reputation: float = 1.0
    site_negotiation_power: float = 0.5
    market_share: float = 0.0
    current_phase: ProgramPhase = ProgramPhase.PHASE_II
    tmf: TrialMasterFile = field(default_factory=TrialMasterFile)
    patient_feedback: List[str] = field(default_factory=list)


@dataclass
class Observation:
    week: int
    enrolled: int
    active: int
    completed: int
    adverse_events: int
    serious_adverse_events: int
    budget_spent: float
    dose_level: float
    efficacy_signal_estimate: float
    biomarker_improvement_estimate: float
    reaction_histogram: Dict[str, float]
    disease: DiseaseType
    composition: Dict[str, float]
    fda_sentiment: float
    fda_flag: str
    patient_feedback: List[str] = field(default_factory=list)
    tmf_summary: str = ""


@dataclass
class StepResult:
    observation: Observation
    state: TrialState
    terminated: bool
    truncated: bool
    info: dict
