from __future__ import annotations

import random
from typing import Dict, List

from cts.config import TrialConfig
from cts.environment.models import Action, ActionType, TrialState
from cts.policy import LinearPolicy, feature_vector


class RivalCoordinator:
    """
    A competing trial coordinator that optimizes its own recruitment and safety.
    Can be used to train Theory of Mind reasoning in the primary agent.
    """

    def __init__(self, trial_id: str, policy: LinearPolicy | None = None):
        self.trial_id = trial_id
        # If no policy provided, starts with random-ish but aggressive recruitment
        if policy is None:
            # Simple heuristic weights: bias towards recruitment and safety
            n_features = 11
            weights = [[0.1 for _ in range(n_features)] for _ in range(9)] # Assuming 9 actions
            self.policy = LinearPolicy(weights=weights)
        else:
            self.policy = policy

    def select_action(
        self, 
        state: TrialState, 
        config: TrialConfig, 
        rng: random.Random, 
        stochastic: bool = True
    ) -> Action:
        """Selects an action based on its own state and goals."""
        # Rival logic: Aggressively recruit if below target, otherwise optimize dose
        if state.enrolled < state.cohort_target:
            return Action(type=ActionType.RECRUIT, magnitude=rng.uniform(5, 15))
        
        # Fallback to policy-based selection for complex behaviors
        return self.policy.select_action(state, config, rng, stochastic=stochastic)

    def process_negotiation(self, incoming_message: str) -> str:
        """Basic negotiation logic for Theory of Mind interaction."""
        if "collude" in incoming_message:
            return "reject:competitive_interest"
        if "share_site" in incoming_message:
            return "accept:partial_capacity"
        return "noop"
