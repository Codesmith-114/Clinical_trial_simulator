from __future__ import annotations

import collections
from dataclasses import dataclass
from typing import Dict, List, Optional

from cts.environment.models import Action, ActionType, Observation


@dataclass
class CoordinatorMemory:
    """Buffer to store recent history for sequence-based decision making."""
    observations: List[Observation]
    actions: List[Action]
    max_size: int = 12

    def add(self, observation: Observation, action: Optional[Action] = None):
        self.observations.append(observation)
        if len(self.observations) > self.max_size:
            self.observations.pop(0)
        
        if action:
            self.actions.append(action)
            if len(self.actions) > self.max_size:
                self.actions.pop(0)


class CoordinatorAgent:
    """
    Transformer-based Coordinator Agent.
    Processes historical trial sequences to output high-level protocol adjustments.
    """

    def __init__(self, model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"):
        self.model_name = model_name
        self.memory = CoordinatorMemory(observations=[], actions=[])
        self._backend = None  # Loaded lazily if needed

    def select_action(self, observation: Observation) -> Action:
        """
        Main entry point for action selection.
        In a real deployment, this would invoke a Transformer model.
        For simulation/training, we integrate with TRL/GRPO.
        """
        self.memory.add(observation)
        
        # In this implementation, the actual inference is handled by the 
        # training loop (train_grpo.py) or the policy adapter.
        # This class serves as the interface and memory manager.
        
        # Placeholder for heuristic fallback if model is not loaded
        return Action(type=ActionType.NOOP)

    def get_context_prompt(self) -> str:
        """Generates a prompt containing the historical sequence for the Transformer."""
        history_str = ""
        for i, obs in enumerate(self.memory.observations):
            history_str += f"Week {obs.week}: Eff={obs.efficacy_signal_estimate:.2f}, AE={obs.adverse_events}\n"
            if i < len(self.memory.actions):
                act = self.memory.actions[i]
                history_str += f"Action: {act.type.value} ({act.magnitude})\n"
        
        return (
            "You are a Clinical Trial Coordinator. Based on the historical sequence below, "
            "determine the next optimal action to maximize efficacy and safety.\n"
            "### History:\n" + history_str +
            "\n### Task:\nReturn JSON with keys 'action_type' and 'magnitude'."
        )
