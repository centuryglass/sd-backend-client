"""Loads the bundled sampler and scheduler reference records.

Internal until #204 adds the public lookups: nothing outside `scripts/sampling_data.py` and the tests reads them
yet. The records are TOML files in `data/sampling/`, read through `importlib.resources` so they load from a wheel,
an editable install or a zip.
"""
import functools
from dataclasses import dataclass, field
from importlib.resources import files
from importlib.resources.abc import Traversable
from types import MappingProxyType
from typing import Mapping, Optional

from sd_backend_client.reference.locale_overlay import localize, normalize_locale
from sd_backend_client.reference.record_base import ReferenceDataError, SourceRecord, load_keyed_file, \
    load_record_dir
from sd_backend_client.reference.sampling_records import FamilyRecord, Pairing, SamplerRecord, SchedulerRecord, \
    SharedNote, TagRecord, VariantTrait


@dataclass(frozen=True)
class SamplingReference:
    """Every bundled sampler and scheduler record and every vocabulary and table they draw on, by id."""
    samplers: Mapping[str, SamplerRecord] = field(default_factory=dict)
    """Sampler records by id."""
    schedulers: Mapping[str, SchedulerRecord] = field(default_factory=dict)
    """Scheduler records by id."""
    tags: Mapping[str, TagRecord] = field(default_factory=dict)
    """The tag vocabulary by id."""
    sources: Mapping[str, SourceRecord] = field(default_factory=dict)
    """Cited sources by id."""
    families: Mapping[str, FamilyRecord] = field(default_factory=dict)
    """Sampler families by id."""
    variants: Mapping[str, VariantTrait] = field(default_factory=dict)
    """Sampler variant traits by id."""
    pairings: Mapping[str, Pairing] = field(default_factory=dict)
    """Suggested sampler-scheduler pairings by id."""
    notes: Mapping[str, SharedNote] = field(default_factory=dict)
    """Notes several records share, by id."""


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
    families = load_keyed_file(directory.joinpath('families.toml'), FamilyRecord, errors)
    variants = load_keyed_file(directory.joinpath('variants.toml'), VariantTrait, errors)
    pairings = load_keyed_file(directory.joinpath('pairings.toml'), Pairing, errors)
    notes = load_keyed_file(directory.joinpath('notes.toml'), SharedNote, errors)
    samplers = load_record_dir(directory.joinpath('samplers'), SamplerRecord, errors)
    schedulers = load_record_dir(directory.joinpath('schedulers'), SchedulerRecord, errors)
    if errors:
        raise ReferenceDataError('\n'.join(errors))
    return SamplingReference(MappingProxyType(samplers), MappingProxyType(schedulers), MappingProxyType(tags),
                             MappingProxyType(sources), MappingProxyType(families), MappingProxyType(variants),
                             MappingProxyType(pairings), MappingProxyType(notes))


@functools.cache
def sampling_reference() -> SamplingReference:
    """Every bundled sampling record, loaded on the first call. The same read-only instance on every call."""
    return load_records()


def localized_reference(locale: str) -> SamplingReference:
    """The records with `locale`'s current translations in place of their English text, cached per locale.

    Internal until #241 adds the public `locale` parameter. `locale_overlay.localize` covers the fallbacks.
    """
    return _localized_reference(normalize_locale(locale))


@functools.cache
def _localized_reference(locale: str) -> SamplingReference:
    return localize(sampling_reference(), data_dir(), locale)
