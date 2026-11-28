"""Named complete-turn agents for magnno. The historical replay policy lives in heuristic.py."""

from .policies import (
    AgentConfig, AssassinAgent, BaselineAgent, BlockaderAgent, FortressAgent, HoarderAgent,
    OptimizerAgent, RandomAgent, SaboteurAgent, SprinterAgent,
)


REGISTRY = {cls.name: cls for cls in (BaselineAgent, SprinterAgent, FortressAgent, SaboteurAgent,
            AssassinAgent, BlockaderAgent, OptimizerAgent, HoarderAgent, RandomAgent)}
AGENT_NAMES = tuple(REGISTRY)
# The nine ordered IDs above are part of the historical dataset encoding.
PLAYABLE_AGENT_NAMES = AGENT_NAMES + ("hydra_lite", "hydra_search", "value_net")


def agent_label(name):
    return {"hydra_lite": "HydraLite", "hydra_search": "HydraSearch", "value_net": "ValueNet"}.get(name, name.title())


def create_agent(name, config=None, seed=None):
    """Construct a policy from its stable ID and the policy's config or a mapping."""
    if name == "value_net":
        from .value import ValueAgent
        return ValueAgent(config=config, seed=seed)
    if name in ("hydra_lite", "hydra_search"):
        from .hydra import HydraLiteAgent, HydraSearchAgent
        factory = HydraLiteAgent if name == "hydra_lite" else HydraSearchAgent
        return factory(config=config, seed=seed)
    if name not in REGISTRY:
        raise ValueError(f"unknown agent {name!r}; choose from {', '.join(PLAYABLE_AGENT_NAMES)}")
    return REGISTRY[name](config=config, seed=seed)
