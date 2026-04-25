from __future__ import annotations

import random
from typing import Dict, List, Tuple

from cts.environment.models import Action, ActionType, TrialState


class SiteManager:
    """
    Manages shared clinical sites and patient recruitment marketplace.
    Handles competition and negotiation between multiple trial coordinators.
    """

    def __init__(self, initial_pool_size: int = 500):
        self.patient_pool_size = initial_pool_size
        self.site_capacity = 50 # Max patients per week across all trials
        self.market_price = 1000.0 # Base cost per patient recruited
        self.reputations: Dict[str, float] = {} # Trial reputation affects recruitment ease

    def process_market_step(
        self, 
        trials: Dict[str, Tuple[TrialState, Action]], 
        rng: random.Random
    ) -> Dict[str, int]:
        """
        Processes a week of the patient market.
        Returns a mapping of trial_id -> number of patients successfully recruited.
        """
        bids: List[Tuple[str, float]] = []
        for trial_id, (state, action) in trials.items():
            if action.type == ActionType.NEGOTIATE:
                # Negotiation increases site negotiation power for future steps
                state.site_negotiation_power = min(1.0, state.site_negotiation_power + 0.05 * action.magnitude)
                continue

            if action.type == ActionType.RECRUIT:
                # Bid value is influenced by action magnitude, reputation, and negotiation power
                rep = self.reputations.get(trial_id, 1.0)
                bid_value = action.magnitude * rep * (1.0 + state.site_negotiation_power)
                bids.append((trial_id, bid_value))

        # Sort by bid value (Competition)
        bids.sort(key=lambda x: x[1], reverse=True)

        recruited_counts: Dict[str, int] = {tid: 0 for tid in trials.keys()}
        remaining_capacity = self.site_capacity
        
        for trial_id, bid in bids:
            if remaining_capacity <= 0:
                break
            
            requested = int(trials[trial_id][1].magnitude)
            # Allocation influenced by competition and pool size
            allocation = min(requested, remaining_capacity, self.patient_pool_size)
            
            # Stochasticity: Recruitment isn't always perfect
            actual = int(rng.gauss(allocation, allocation * 0.1))
            actual = max(0, min(actual, allocation))
            
            recruited_counts[trial_id] = actual
            remaining_capacity -= actual
            self.patient_pool_size -= actual
            
        # Update pool with new arrivals (Natural growth)
        self.patient_pool_size += int(rng.gauss(20, 5))
        
        return recruited_counts

    def update_reputation(self, trial_id: str, delta: float):
        self.reputations[trial_id] = max(0.1, self.reputations.get(trial_id, 1.0) + delta)
