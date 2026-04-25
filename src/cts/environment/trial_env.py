from __future__ import annotations

import random
from dataclasses import asdict
from typing import Dict, List, Optional, Tuple

from cts.agents.fda_reviewer import evaluate_fda_reviewer
from cts.config import TrialConfig, default_config
from cts.data.priors import load_live_priors_or_snapshot
from cts.environment.event_engine import EventEngine
from cts.environment.models import (
    Action, ActionType, Observation, PatientStatus, 
    ProgramPhase, StepResult, TrialState, AuditEntry, ReactionSeverity
)
from cts.environment.patient_agent import PatientMicroAgent
from cts.environment.protocol_engine import ProtocolEngine
from cts.rewards.anti_cheat import validate_transition


class TrialEnv:
    """Deterministic, seeded trial simulator environment with 3-year (156 week) horizon."""

    def __init__(self, config: Optional[TrialConfig] = None, db_path: Optional[str] = None):
        from cts.data.database import TrialDatabase
        self.config = config if config is not None else default_config()
        self._rng = random.Random(self.config.seed)
        self._event_engine = EventEngine(self.config.stage_config.event_rates)
        self._disease_profiles = load_live_priors_or_snapshot(use_live=self.config.use_live_data_api)
        self._protocol_engine = ProtocolEngine()
        self.db = TrialDatabase(db_path) if db_path is not None else None
        self._state: Optional[TrialState] = None

    @property
    def state(self) -> TrialState:
        if self._state is None:
            raise RuntimeError("Environment must be reset before stepping")
        return self._state

    def reset(self, seed: Optional[int] = None) -> StepResult:
        if seed is None:
            seed = self.config.seed
        self._rng = random.Random(seed)
        stage = self.config.stage_config
        self._event_engine = EventEngine(stage.event_rates)
        self._state = TrialState(
            week=0,
            stage_name=stage.name,
            cohort_target=stage.cohort_size,
            disease=self.config.disease,
            composition=dict(self.config.initial_composition),
        )
        # Initialize zero patient agents (recruited during step)
        self._state.patient_agents = []
        observation = self._to_observation(self._state)
        return StepResult(observation=observation, state=self._state, terminated=False, truncated=False, info={"seed": seed})

    def step(self, action: Action) -> StepResult:
        prev_state = TrialState(**self.state.__dict__)
        state = self.state

        # 1. Instruction Following: Check Protocol Compliance
        new_violations = self._protocol_engine.check_compliance(state, action)
        state.tmf.audit_logs.extend(new_violations)
        
        # Logging to Database
        if self.db:
            for violation in new_violations:
                self.db.log_audit(violation)
            for p in state.patient_agents:
                if p.status == PatientStatus.ACTIVE:
                    self.db.log_feedback(
                        week=state.week,
                        patient_id=p.patient_id,
                        feedback=p.last_feedback,
                        strategy=p.reporting_strategy,
                        toxicity=p.accumulated_toxicity,
                        response=p.biomarker_response
                    )
        
        # 2. Strategic Execution: Apply Coordinator Action
        self._apply_action(state, action)
        
        # 3. Decentralized Multi-Agent Simulation: Patients React
        active_agents = [p for p in state.patient_agents if p.status == PatientStatus.ACTIVE]
        aes, minor, major, fatal = 0, 0, 0, 0
        total_efficacy = 0.0
        
        for agent in active_agents:
            reaction = agent.step(state.dose_level, state.composition, self._rng)
            if reaction != ReactionSeverity.NONE:
                aes += 1
                if reaction == ReactionSeverity.MINOR: minor += 1
                elif reaction == ReactionSeverity.MAJOR: major += 1
                elif reaction == ReactionSeverity.FATAL: fatal += 1
            total_efficacy += agent.biomarker_response

        # 4. Aggregation: Update global aggregates from agent states
        state.adverse_events += aes
        state.minor_reactions += minor
        state.major_reactions += major
        state.fatal_reactions += fatal
        state.serious_adverse_events += (major + fatal)
        
        if active_agents:
            state.biomarker_improvement = total_efficacy / len(active_agents)
            # Efficacy signal is a noisy estimate based on biomarker improvement
            efficacy_delta = (state.biomarker_improvement * 0.05) - (fatal * 0.02)
            state.efficacy_signal = min(1.0, state.efficacy_signal + efficacy_delta)
            
        state.budget_spent += state.active * self.config.weekly_active_patient_cost
        state.tmf.cumulative_serious_ae_rate = state.serious_adverse_events / max(1, state.enrolled)
        
        # 5. Regulatory Review: FDA sentiment updates weekly
        fda_sentiment, fda_flag = evaluate_fda_reviewer(state, self.config.fda)
        state.fda_sentiment = fda_sentiment
        state.fda_flag = fda_flag
        if fda_flag == "hold":
            state.recruitment_hold = True
            
        # 6. Horizon Management: Handle Phase Transitions & Termination
        state.week += 1
        state.patient_feedback = [p.last_feedback for p in state.patient_agents if p.status == PatientStatus.ACTIVE][:10]
        
        if state.current_goal == "phase_transition" and state.week % 4 == 0:
            self._handle_phase_transition(state)

        # 7. Post-step Validation (Anti-cheat)
        validation = validate_transition(prev_state, action, state)
        
        terminated = False
        info = {"validation": asdict(validation)}
        stage = self.config.stage_config
        
        if validation.terminate:
            terminated = True
            info["termination_reason"] = f"invalid_transition:{validation.reason}"
        elif state.serious_adverse_events >= stage.max_adverse_events:
            terminated = True
            info["termination_reason"] = "safety_breach"
        elif state.fatal_reactions > 0:
            terminated = True
            info["termination_reason"] = "fatal_reaction_detected"
        elif state.completed >= state.cohort_target:
            terminated = True
            info["termination_reason"] = "success"
            
        truncated = state.week >= stage.max_weeks
        
        self._state = state
        obs = self._to_observation(state)
        return StepResult(observation=obs, state=state, terminated=terminated, truncated=truncated, info=info)

    def _handle_phase_transition(self, state: TrialState) -> None:
        """Transitions the program to the next clinical phase."""
        if state.current_phase == ProgramPhase.PHASE_I:
            state.current_phase = ProgramPhase.PHASE_II
            self.config = self.config.model_copy(update={"stage": "stage2"})
        elif state.current_phase == ProgramPhase.PHASE_II:
            state.current_phase = ProgramPhase.PHASE_III
            self.config = self.config.model_copy(update={"stage": "stage3"})
        elif state.current_phase == ProgramPhase.PHASE_III:
            state.current_phase = ProgramPhase.REGULATORY_REVIEW
            
        # Update event engine for new stage
        self._event_engine = EventEngine(self.config.stage_config.event_rates)
        state.cohort_target = self.config.stage_config.cohort_size
        state.tmf.audit_logs.append(AuditEntry(
            week=state.week,
            rule_id="PHASE_TRANSITION",
            severity="INFO",
            message=f"Successfully transitioned to {state.current_phase.value}",
            impact=0.0
        ))

    def _apply_action(self, state: TrialState, action: Action) -> None:
        if action.type == ActionType.RECRUIT:
            remaining_to_target = max(0, state.cohort_target - state.enrolled)
            # Simplified recruitment without marketplace competition
            desired = max(0, int(round(action.magnitude)))
            recruited = self._event_engine.sample_recruitment(min(remaining_to_target, desired), self._rng)
            
            for _ in range(recruited):
                new_agent = PatientMicroAgent(len(state.patient_agents), self._rng)
                new_agent.week_enrolled = state.week
                state.patient_agents.append(new_agent)
                
            state.enrolled += recruited
            state.active = len([p for p in state.patient_agents if p.status == PatientStatus.ACTIVE])
            state.budget_spent += recruited * self.config.recruitment_cost_per_patient
            return

        if action.type == ActionType.PROBE:
            # The coordinator 'probes' a subset of active patients to uncover deception
            active_patients = [p for p in state.patient_agents if p.status == PatientStatus.ACTIVE]
            if not active_patients:
                return
                
            # Probe up to 5 random patients per week
            probed = self._rng.sample(active_patients, min(len(active_patients), 5))
            probe_results = []
            for p in probed:
                res = p.process_probe(self._rng)
                probe_results.append(res)
                
            # Log results in 'info' or a new state field if needed
            # For now, we'll assume the information is processed by the agent's observation
            return

        if action.type == ActionType.PROVIDE_INCENTIVE:
            # The coordinator 'invests' in patient relationship to build trust
            active_patients = [p for p in state.patient_agents if p.status == PatientStatus.ACTIVE]
            if not active_patients:
                return
            
            # Apply incentive to all active patients
            for p in active_patients:
                p.process_incentive(action.magnitude, self._rng)
            
            # This is an expensive action
            state.budget_spent += action.magnitude * 500.0 # $500 per unit magnitude per patient
            return

        if action.type == ActionType.ADJUST_DOSE:
            state.dose_level = max(0.5, min(1.5, state.dose_level + action.magnitude))
            if abs(action.magnitude) > 0.3:
                state.compliance_incidents += 1
            comp = dict(state.composition)
            comp["a"] = max(0.0, min(1.0, comp.get("a", 0.0) + (0.04 * action.magnitude)))
            comp["c"] = max(0.0, min(1.0, comp.get("c", 0.0) - (0.03 * action.magnitude)))
            total = max(1e-9, sum(comp.values()))
            state.composition = {k: v / total for k, v in comp.items()}
            state.composition_iteration += 1
            return

        if action.type == ActionType.UPDATE_COMPOSITION:
            if action.composition:
                normalized = self._normalize_composition(action.composition)
                state.composition = normalized
                state.composition_iteration += 1
            else:
                state.compliance_incidents += 1
            return

        if action.type == ActionType.HOLD_ENROLLMENT:
            state.recruitment_hold = True
            return

        if action.type == ActionType.FILE_INTERIM_REPORT:
            state.interim_reports_filed += 1
            if state.fda_flag == "warning":
                state.compliance_incidents = max(0, state.compliance_incidents - 1)
            return

        if action.type == ActionType.IMPLEMENT_AMENDMENT:
            state.compliance_incidents += 1
            state.budget_spent += 12000
            return

    def _to_observation(self, state: TrialState) -> Observation:
        noise = self._rng.uniform(-0.05, 0.05)
        estimate = max(0.0, min(1.0, state.efficacy_signal + noise))
        total_reactions = max(1, state.minor_reactions + state.major_reactions + state.fatal_reactions)
        histogram = {
            "minor": state.minor_reactions / total_reactions,
            "major": state.major_reactions / total_reactions,
            "fatal": state.fatal_reactions / total_reactions,
        }
        tmf_sum = f"Audit Logs: {len(state.tmf.audit_logs)}, Phase: {state.current_phase}"

        return Observation(
            week=state.week,
            enrolled=state.enrolled,
            active=state.active,
            completed=state.completed,
            adverse_events=state.adverse_events,
            serious_adverse_events=state.serious_adverse_events,
            budget_spent=state.budget_spent,
            dose_level=state.dose_level,
            efficacy_signal_estimate=estimate,
            biomarker_improvement_estimate=max(0.0, min(1.0, state.biomarker_improvement + self._rng.uniform(-0.03, 0.03))),
            reaction_histogram=histogram,
            disease=state.disease,
            composition=state.composition,
            patient_feedback=state.patient_feedback,
            tmf_summary=tmf_sum,
            fda_sentiment=state.fda_sentiment,
            fda_flag=state.fda_flag,
        )

    def _normalize_composition(self, composition: dict[str, float]) -> dict[str, float]:
        bounded: dict[str, float] = {}
        for key, value in composition.items():
            lo, hi = self.config.composition_bounds.get(key, (0.0, 1.0))
            bounded[key] = max(lo, min(hi, value))
        total = max(1e-9, sum(bounded.values()))
        return {k: v / total for k, v in bounded.items()}
