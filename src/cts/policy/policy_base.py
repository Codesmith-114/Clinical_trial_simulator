from __future__ import annotations
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Any

from cts.config import TrialConfig
from cts.environment.models import Action, ActionType, TrialState, ManagerGoal

@dataclass
class ActionTemplate:
    action_type: ActionType
    magnitude: float

ACTION_LIBRARY: list[ActionTemplate] = [
    ActionTemplate(ActionType.RECRUIT, 1.0),
    ActionTemplate(ActionType.RECRUIT, 2.0),
    ActionTemplate(ActionType.RECRUIT, 3.0),
    ActionTemplate(ActionType.ADJUST_DOSE, -0.1),
    ActionTemplate(ActionType.ADJUST_DOSE, 0.1),
    ActionTemplate(ActionType.HOLD_ENROLLMENT, 0.0),
    ActionTemplate(ActionType.FILE_INTERIM_REPORT, 0.0),
    ActionTemplate(ActionType.IMPLEMENT_AMENDMENT, 0.0),
    ActionTemplate(ActionType.NOOP, 0.0),
]

def feature_vector(state: TrialState, config: TrialConfig) -> list[float]:
    stage = config.stage_config
    return [
        1.0,
        min(1.0, state.week / max(stage.max_weeks, 1)),
        min(1.0, state.enrolled / max(state.cohort_target, 1)),
        min(1.0, state.active / max(state.cohort_target, 1)),
        min(1.0, state.completed / max(state.cohort_target, 1)),
        min(1.0, state.adverse_events / max(stage.max_adverse_events, 1)),
        min(1.0, state.serious_adverse_events / max(stage.max_adverse_events, 1)),
        min(1.0, state.budget_spent / max(stage.max_budget, 1.0)),
        min(1.0, max(0.0, state.efficacy_signal)),
        min(1.0, max(-1.0, state.fda_sentiment) + 1.0) / 2.0,
        1.0 if state.recruitment_hold else 0.0,
    ]

@dataclass
class LinearPolicy:
    weights: list[list[float]]

    @property
    def num_actions(self) -> int:
        return len(self.weights)

    @property
    def num_features(self) -> int:
        return len(self.weights[0]) if self.weights else 0

    def select_index(self, features: list[float], rng: random.Random, stochastic: bool = True) -> int:
        scores = [sum(f * w for f, w in zip(features, action_weights)) for action_weights in self.weights]
        if not scores: return 0
        
        if not stochastic:
            return max(range(len(scores)), key=lambda i: scores[i])
        
        # Softmax
        max_score = max(scores)
        exp_scores = [math.exp(s - max_score) for s in scores]
        total = sum(exp_scores)
        probs = [s / total for s in exp_scores]
        
        threshold = rng.random()
        cumulative = 0.0
        for i, p in enumerate(probs):
            cumulative += p
            if cumulative >= threshold:
                return i
        return len(probs) - 1

    def select_action(self, state: TrialState, config: TrialConfig, rng: random.Random, stochastic: bool = True) -> Action:
        features = feature_vector(state, config)
        index = self.select_index(features, rng, stochastic=stochastic)
        template = ACTION_LIBRARY[index]
        return Action(type=template.action_type, magnitude=template.magnitude)

    def probabilities(self, features: list[float]) -> list[float]:
        scores = [sum(f * w for f, w in zip(features, action_weights)) for action_weights in self.weights]
        if not scores: return []
        max_score = max(scores)
        exp_scores = [math.exp(s - max_score) for s in scores]
        total = sum(exp_scores)
        return [s / total for s in exp_scores]

def init_zero_policy() -> LinearPolicy:
    n_features = 11
    return LinearPolicy(weights=[[0.0 for _ in range(n_features)] for _ in ACTION_LIBRARY])

def checkpoint_exists(path: str) -> bool:
    return Path(path).exists()

def load_policy_checkpoint(path: str) -> Any:
    from cts.policy.hierarchical_policy import HierarchicalPolicy
    p = Path(path)
    payload = json.loads(p.read_text(encoding="utf-8"))
    ptype = payload.get("policy_type", "linear_softmax")

    if ptype == "linear_softmax":
        return LinearPolicy(weights=payload["weights"])
    elif ptype == "hierarchical_linear":
        manager = LinearPolicy(weights=payload["manager_weights"])
        workers = {ManagerGoal(g): LinearPolicy(weights=w) for g, w in payload["worker_weights"].items()}
        return HierarchicalPolicy(manager=manager, worker=workers)
    else:
        raise ValueError(f"Unsupported checkpoint policy type: {ptype}")


def save_policy_checkpoint(
    policy: Any,
    path: str,
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """Serialise a LinearPolicy or HierarchicalPolicy to a JSON checkpoint file."""
    from cts.policy.hierarchical_policy import HierarchicalPolicy
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(policy, HierarchicalPolicy):
        payload = {
            "format_version": 1,
            "policy_type": "hierarchical_linear",
            "manager_weights": policy.manager.weights,
            "worker_weights": {goal.value: worker.weights for goal, worker in policy.worker.items()},
            "action_library": [{"type": a.action_type.value, "magnitude": a.magnitude} for a in ACTION_LIBRARY],
            "metadata": metadata or {},
        }
    else:
        payload = {
            "format_version": 1,
            "policy_type": "linear_softmax",
            "weights": policy.weights,
            "action_library": [{"type": a.action_type.value, "magnitude": a.magnitude} for a in ACTION_LIBRARY],
            "metadata": metadata or {},
        }

    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
