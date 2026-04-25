# This file exists for backwards compatibility.
# The canonical implementation is in src/cts/policy/ (package).
# Python prefers the package directory over this file, so this module
# should never actually be loaded. It is kept here only so that tools
# and IDEs that do not honour the package-over-module precedence rule
# can still find the public symbols.
#
# DO NOT add logic here – edit policy/policy_base.py or
# policy/hierarchical_policy.py instead.

from cts.policy.policy_base import (  # noqa: F401
    ActionTemplate,
    ACTION_LIBRARY,
    feature_vector,
    LinearPolicy,
    init_zero_policy,
    checkpoint_exists,
    load_policy_checkpoint,
    save_policy_checkpoint,
)
from cts.policy.hierarchical_policy import (  # noqa: F401
    HierarchicalPolicy,
    init_hierarchical_policy,
)

__all__ = [
    "ActionTemplate",
    "ACTION_LIBRARY",
    "feature_vector",
    "LinearPolicy",
    "init_zero_policy",
    "checkpoint_exists",
    "load_policy_checkpoint",
    "save_policy_checkpoint",
    "HierarchicalPolicy",
    "init_hierarchical_policy",
]
