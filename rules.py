"""Context-local ruleset selection. Classic behavior remains the default."""
from contextlib import contextmanager
from contextvars import ContextVar

CLASSIC_V1 = "classic_v1"
BACKWARD_CAP_V2 = "backward_cap_v2"
RULE_NAMES = (CLASSIC_V1, BACKWARD_CAP_V2)
_ACTIVE_RULE = ContextVar("magnno_ruleset", default=CLASSIC_V1)


def current_rule():
    return _ACTIVE_RULE.get()


@contextmanager
def use_rules(name):
    """Select a ruleset for this context and restore its predecessor on exit."""
    if name not in RULE_NAMES:
        raise ValueError(f"unknown ruleset {name!r}; choose from {', '.join(RULE_NAMES)}")
    token = _ACTIVE_RULE.set(name)
    try:
        yield name
    finally:
        _ACTIVE_RULE.reset(token)
