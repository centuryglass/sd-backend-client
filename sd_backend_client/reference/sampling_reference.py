"""Loads the bundled sampler and scheduler reference records.

Internal until #205 settles the schema: nothing outside `scripts/sampling_data.py` and the tests reads them yet. The
records are TOML files in `data/sampling/`, read through `importlib.resources` so they load from a wheel, an editable
install or a zip.
"""
from dataclasses import dataclass, field
from importlib.resources import files
from importlib.resources.abc import Traversable
from types import MappingProxyType
from typing import Mapping, Optional

from sd_backend_client.reference.record_base import ReferenceDataError, SourceRecord, load_keyed_file, \
    load_record_dir
from sd_backend_client.reference.sampling_records import SamplerRecord, SchedulerRecord, TagRecord


@dataclass(frozen=True)
class SamplingReference:
    """Every bundled sampler and scheduler record, tag and source, by id."""
    samplers: Mapping[str, SamplerRecord] = field(default_factory=dict)
    """Sampler records by id."""
    schedulers: Mapping[str, SchedulerRecord] = field(default_factory=dict)
    """Scheduler records by id."""
    tags: Mapping[str, TagRecord] = field(default_factory=dict)
    """The tag vocabulary by id."""
    sources: Mapping[str, SourceRecord] = field(default_factory=dict)
    """Cited sources by id."""


def data_dir() -> Traversable:
    """The bundled `data/sampling/` directory."""
    return files('sd_backend_client.reference') / 'data' / 'sampling'


def load_records(directory: Optional[Traversable] = None) -> SamplingReference:
    """Parse and validate every record file, raising `ReferenceDataError` listing every file that fails.

    Parameters
    ----------
    directory : Traversable, optional
        A `data/sampling/`-shaped directory. Defaults to the bundled one.
    """
    directory = data_dir() if directory is None else directory
    errors: list[str] = []
    sources = load_keyed_file(directory.joinpath('sources.toml'), SourceRecord, errors)
    tags = load_keyed_file(directory.joinpath('tags.toml'), TagRecord, errors)
    samplers = load_record_dir(directory.joinpath('samplers'), SamplerRecord, errors)
    schedulers = load_record_dir(directory.joinpath('schedulers'), SchedulerRecord, errors)
    if errors:
        raise ReferenceDataError('\n'.join(errors))
    return SamplingReference(MappingProxyType(samplers), MappingProxyType(schedulers), MappingProxyType(tags),
                             MappingProxyType(sources))
