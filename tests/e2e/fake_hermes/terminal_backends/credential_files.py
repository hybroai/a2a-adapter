from hermes_constants import get_hermes_home

SANDBOX_HOME = "/root/.hermes"  # as with Hermes's Docker backend


def to_agent_visible_cache_path(
    host_path: str, container_base: str = SANDBOX_HOME, *, task_id: str | None = None
) -> str | None:
    assert task_id and task_id.startswith("a2a-")
    return host_path.replace(str(get_hermes_home()), container_base)
