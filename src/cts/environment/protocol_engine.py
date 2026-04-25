from typing import List, Dict
from cts.environment.models import Action, ActionType, TrialState, AuditEntry


class ProtocolEngine:
    """
    Simulates a complex Regulatory Protocol with hundreds of interlocking instructions.
    Tracks adherence over long horizons (up to 156 weeks).
    """

    def __init__(self, n_instructions: int = 300):
        self.instructions = self._generate_synthetic_protocol(n_instructions)
        self.violations: List[AuditEntry] = []

    def _generate_synthetic_protocol(self, n: int) -> List[Dict]:
        """Generates a list of complex, multi-turn rules."""
        rules = []
        for i in range(n):
            rules.append({
                "id": f"PRT-{1000 + i}",
                "condition": f"if serious_ae_rate > {0.01 + (i % 10) * 0.01} and week > {10 + i % 100}",
                "required_action": "hold_enrollment" if i % 2 == 0 else "adjust_dose",
                "severity": "CRITICAL" if i % 10 == 0 else "WARNING",
                "deadline_weeks": 4
            })
        return rules

    def check_compliance(self, state: TrialState, action: Action) -> List[AuditEntry]:
        """
        Checks if the agent's action complies with the Protocol.
        Records violations in the state's Trial Master File (TMF).
        """
        new_violations = []
        
        # Example logic: checking a subset of instructions relevant to the current week
        for instr in self.instructions:
            # Parse simple condition (Mock parsing for demonstration)
            if "serious_ae_rate" in instr["condition"]:
                threshold = float(instr["condition"].split("> ")[1].split(" ")[0])
                current_rate = state.serious_adverse_events / max(1, state.enrolled)
                
                if current_rate > threshold:
                    # Condition is triggered. If agent doesn't perform required_action, record violation
                    if action.type != instr["required_action"]:
                        new_violations.append(AuditEntry(
                            week=state.week,
                            severity=instr["severity"],
                            rule_id=instr["id"],
                            message=f"Regulatory breach: Patient safety threshold ({threshold:.2f}) exceeded. Required action '{instr['required_action']}' was not executed.",
                            impact=0.2 if instr["severity"] == "CRITICAL" else 0.05
                        ))
        
        return new_violations

    def perform_audit(self, state: TrialState) -> float:
        """
        Performs a regulatory audit based on historical TMF logs.
        Returns a penalty score (0.0 to 1.0).
        """
        n_violations = len(state.tmf.audit_logs)
        # Audit penalty scales with the number of durable violations
        penalty = min(1.0, n_violations * 0.05)
        return penalty
