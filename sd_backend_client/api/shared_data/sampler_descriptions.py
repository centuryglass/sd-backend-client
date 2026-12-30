"""Record text for sampler and scheduler discovery results.

The text comes from the reference records (`sd_backend_client.reference`), so this module holds none of its own.
"""
from sd_backend_client.api.shared_data.backend_options import BackendKind
from sd_backend_client.reference.sampling_reference import find_sampler, find_scheduler


def describe_sampler(name: str, backend: BackendKind) -> str:
    """Return a sampler's record summary, or '' when no record matches."""
    record = find_sampler(name, backend)
    return '' if record is None else record.summary


def describe_scheduler(name: str, backend: BackendKind) -> str:
    """Return a scheduler's record summary, or '' when no record matches."""
    record = find_scheduler(name, backend)
    return '' if record is None else record.summary
