from __future__ import annotations

import random
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional

from cts.environment.models import (
    Action,
    ActionType,
    DrugSensitivity,
    MedicalHistory,
    PatientStatus,
    ReactionSeverity,
    TrialState
)


@dataclass
class PatientLatentState:
    sensitivity_to_dose: float
    metabolism_speed: float
    immune_resilience: float
    latent_efficacy_potential: float
    comorbidity_burden: float
    age: int
    sex: str


@dataclass
class PatientUtility:
    perceived_benefit_weight: float
    fear_of_side_effects: float
    altruism: float


class PatientMicroAgent:
    """
    Decentralized Patient Agent with a Markov-based physiological state machine.
    Includes Theory-of-Mind logic: Patients may selectively report symptoms based on their own incentives.
    """

    def __init__(self, patient_id: int, rng: random.Random):
        self.patient_id = patient_id
        self.status = PatientStatus.ACTIVE
        self.week_enrolled = 0
        
        # Demographic Priors
        sex = "M" if rng.random() > 0.5 else "F"
        age = int(rng.gauss(55, 12))
        age = max(18, min(85, age))
        
        # Physiological profile influenced by demographics
        age_factor = (age - 18) / (85 - 18)
        met_mean = 0.6 - (0.2 * age_factor)
        comorb_mean = 0.2 + (0.4 * age_factor)
        
        self.latent = PatientLatentState(
            sensitivity_to_dose=max(0.1, min(1.0, rng.gauss(0.5, 0.15))),
            metabolism_speed=max(0.1, min(1.0, rng.gauss(met_mean, 0.1))),
            immune_resilience=max(0.1, min(1.0, rng.gauss(0.4, 0.2))),
            latent_efficacy_potential=max(0.1, min(1.0, rng.gauss(0.7, 0.12))),
            comorbidity_burden=max(0.0, min(1.0, rng.gauss(comorb_mean, 0.2))),
            age=age,
            sex=sex
        )

        # Medical History & Sensitivities
        sensitivities = []
        if rng.random() < 0.15: sensitivities.append(DrugSensitivity.COMPONENT_A_ALLERGY)
        if rng.random() < 0.10: sensitivities.append(DrugSensitivity.COMPONENT_B_INTOLERANCE)
        if rng.random() < 0.05: sensitivities.append(DrugSensitivity.PRE_EXISTING_RENAL_IMPAIRMENT)
        
        self.history = MedicalHistory(
            sensitivities=sensitivities,
            has_diabetes_complications=rng.random() < 0.2,
            weight_kg=rng.gauss(80, 15)
        )
        
        # Theory of Mind: Patient Utility & Reporting Strategy
        # Some patients are "Deceptive" (hide symptoms to stay in trial)
        # Some are "Hyper-Sensitizers" (report every tiny discomfort)
        self.utility = PatientUtility(
            perceived_benefit_weight=rng.uniform(0.3, 1.0),
            fear_of_side_effects=rng.uniform(0.1, 0.8),
            altruism=rng.uniform(0.0, 1.0)
        )
        
        # Strategy selection
        rand = rng.random()
        if rand < 0.2: self.reporting_strategy = "deceptive"
        elif rand < 0.4: self.reporting_strategy = "hyper_sensitive"
        else: self.reporting_strategy = "honest"
        
        # Hidden Markov-based state machine internals
        self.current_internal_health = 1.0
        self.accumulated_toxicity = 0.0
        self.biomarker_response = 0.0
        self.silent_progression = 0.0
        self.trust_index = 0.5
        self.last_feedback = "No feedback yet."

    def step(self, dose_level: float, composition: Dict[str, float], rng: random.Random) -> ReactionSeverity:
        """
        Processes a week of treatment.
        The agent 'reacts' to the dose, updating its hidden state and returning a reaction observation.
        """
        if self.status != PatientStatus.ACTIVE:
            return ReactionSeverity.NONE

        # Mechanism: Physiological reaction logic
        c_a = composition.get("a", 0.34)
        c_b = composition.get("b", 0.33)
        c_c = composition.get("c", 0.33)
        
        # Toxicity Logic: Component C increases toxicity, Component A slightly mitigates
        tox_pressure = (dose_level * 0.4) + (c_c * 0.5) - (c_a * 0.1)
        
        # Medical History Multipliers
        tox_multiplier = 1.0
        if DrugSensitivity.COMPONENT_A_ALLERGY in self.history.sensitivities:
            if c_a > 0.1:
                tox_multiplier *= 3.0 # Allergic reaction
        if DrugSensitivity.COMPONENT_B_INTOLERANCE in self.history.sensitivities:
            if c_b > 0.2:
                tox_multiplier *= 2.0 # Intolerance
        if self.history.has_diabetes_complications:
            tox_multiplier *= 1.2
            
        tox_delta = (tox_pressure * self.latent.sensitivity_to_dose * (1.5 - self.latent.immune_resilience)) * tox_multiplier
        
        # Metabolic clearance
        clearance = 0.15 * self.latent.metabolism_speed
        self.accumulated_toxicity = max(0.0, self.accumulated_toxicity + tox_delta - clearance + rng.gauss(0, 0.03))
        
        # Efficacy Logic: Biomarker improves based on dose and latent potential
        # Weight affects volume of distribution (simplified)
        weight_factor = 70.0 / self.history.weight_kg
        efficacy_delta = (dose_level * 0.1 * self.latent.latent_efficacy_potential * weight_factor) - (0.05 * self.latent.comorbidity_burden)
        self.biomarker_response = min(1.0, self.biomarker_response + max(0, efficacy_delta) + rng.gauss(0, 0.02))

        # Silent Progression: Pathological decay that happens if dose is too low or comorbidity is high
        # This represents the disease "winning" if treatment is insufficient.
        insufficient_dose = max(0, 0.5 - dose_level)
        progression_delta = (insufficient_dose * 0.05) + (0.02 * self.latent.comorbidity_burden)
        self.silent_progression += progression_delta
        
        # Update hidden health score
        health_decay = (0.12 * self.accumulated_toxicity) + (0.08 * self.silent_progression)
        self.current_internal_health = max(0.0, self.current_internal_health - health_decay + (0.02 * self.latent.immune_resilience))

        # Generate Linguistic Feedback for LLM Analysis
        self.last_feedback = self._generate_linguistic_feedback(rng)

        # Determine Reaction Severity
        reaction = self._classify_reaction(rng)
        
        # Dynamic Strategy Update: Patients change their lying behavior based on experience
        self._update_reporting_strategy(rng)
        
        return reaction

    def _update_reporting_strategy(self, rng: random.Random):
        """
        Dynamically shifts the reporting strategy based on patient experience.
        If the drug is highly effective (biomarker improvement), but toxic, 
        the patient may become 'deceptive' to avoid being kicked out of the trial.
        """
        if self.biomarker_response > 0.6 and self.accumulated_toxicity > 0.3:
            # Shift towards deception to preserve therapeutic benefit
            if rng.random() < 0.2:
                self.reporting_strategy = "deceptive"
        elif self.accumulated_toxicity > 0.7:
            # Shift towards hyper-sensitivity or honest due to fear
            if rng.random() < 0.3:
                self.reporting_strategy = "honest"

    def _generate_linguistic_feedback(self, rng: random.Random) -> str:
        """Generates natural language feedback based on reporting strategy and health."""
        if self.current_internal_health > 0.8:
            options = ["I feel much better today.", "The treatment seems to be working.", "No complaints so far."]
        elif self.accumulated_toxicity > 0.4:
            if self.reporting_strategy == "deceptive":
                options = ["Everything is fine.", "Just a little tired, nothing unusual.", "I want to continue the trial."]
            else:
                options = ["My stomach is quite upset.", "I've been feeling itchy lately.", "I have a strange metallic taste."]
        else:
            options = ["I'm not sure if I notice a difference.", "Routine week, feeling okay."]
            
        return rng.choice(options)
        # High toxicity OR high silent progression increases dropout risk
        dropout_prob = 0.02 + (0.1 * self.accumulated_toxicity) + (0.05 * self.silent_progression)
        if rng.random() < dropout_prob:
            self.status = PatientStatus.DROPPED_OUT
            
        if self.current_internal_health <= 0.0:
            self.status = PatientStatus.DROPPED_OUT
            return ReactionSeverity.FATAL
            
        return reaction

    def _classify_reaction(self, rng: random.Random) -> ReactionSeverity:
        # Threshold-based reaction classification
        actual_severity = ReactionSeverity.NONE
        if self.accumulated_toxicity > 0.85:
            actual_severity = ReactionSeverity.FATAL
        elif self.accumulated_toxicity > 0.65:
            actual_severity = ReactionSeverity.MAJOR
        elif self.accumulated_toxicity > 0.25:
            actual_severity = ReactionSeverity.MINOR
            
        if actual_severity == ReactionSeverity.NONE:
            return ReactionSeverity.NONE

        # Theory of Mind: Deceptive Reporting Logic
        if self.reporting_strategy == "deceptive":
            # Deceptive patients hide minor reactions and 50% of major reactions 
            # if they feel the drug is working (biomarker > 0.5)
            if self.biomarker_response > 0.5:
                if actual_severity == ReactionSeverity.MINOR:
                    return ReactionSeverity.NONE
                if actual_severity == ReactionSeverity.MAJOR and rng.random() < 0.5:
                    return ReactionSeverity.MINOR # Downgrade report
                    
        elif self.reporting_strategy == "hyper_sensitive":
            # Hyper-sensitive patients report Minor reactions even at low toxicity
            if actual_severity == ReactionSeverity.NONE and self.accumulated_toxicity > 0.1:
                return ReactionSeverity.MINOR
                
        # Fatal reactions cannot be hidden
        if actual_severity == ReactionSeverity.FATAL:
            return ReactionSeverity.FATAL
            
        # Default stochastic reporting for honest patients
        if actual_severity == ReactionSeverity.MINOR and rng.random() < 0.2:
            return ReactionSeverity.NONE # 20% miss rate for minor symptoms
            
        return actual_severity

    def process_probe(self, rng: random.Random) -> Dict[str, Any]:
        """
        Processes a 'probe' action from the coordinator.
        The patient may reveal their true latent health or side effects depending on trust.
        """
        # Trust is influenced by altruism, biomarker response, and dynamic trust_index
        total_trust = (self.utility.altruism * 0.3) + (self.biomarker_response * 0.3) + (self.trust_index * 0.4)
        
        revealed = {}
        if rng.random() < total_trust:
            # High trust reveals more true data
            revealed["true_health"] = self.current_internal_health
            revealed["latent_toxicity"] = self.accumulated_toxicity
            revealed["strategy"] = self.reporting_strategy
            revealed["history"] = self.history
        else:
            # Low trust gives vague or deceptive answers
            revealed["true_health"] = self.current_internal_health + rng.uniform(-0.1, 0.1)
            revealed["latent_toxicity"] = "uncertain"
            
        return revealed

    def process_incentive(self, magnitude: float, rng: random.Random):
        """
        Increases trust index based on the magnitude of the incentive provided.
        """
        # Diminishing returns on trust building
        boost = 0.1 * magnitude * (1.0 - self.trust_index)
        self.trust_index = min(1.0, self.trust_index + boost)
