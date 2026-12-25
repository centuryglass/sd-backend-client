"""Loads the bundled sampler and scheduler reference records and matches backend names to them.

Nothing is read until the first call to `sampling_reference` or a `find_*` function; the parsed records and the name
indexes are then cached for the life of the process. The records are TOML files in `data/sampling/`, read through
`importlib.resources` so they load from a wheel, an editable install or a zip.
"""
import functools
from dataclasses import dataclass, field, replace
from importlib.resources import files
from importlib.resources.abc import Traversable
from types import MappingProxyType
from typing import Mapping, Optional, TypeAlias, TypeVar

from sd_backend_client.api.shared_data.backend_options import BackendKind
from sd_backend_client.reference.locale_overlay import localize, normalize_locale
from sd_backend_client.reference.record_base import SERVERS, WEBUI_FORKS, ReferenceDataError, Server, \
    SourceRecord, load_keyed_file, load_record_dir
from sd_backend_client.reference.sampling_records import SamplerFamily, SamplerRecord, SamplingCategory, \
    SamplingPairing, SamplingTag, SchedulerRecord, SharedNote, VariantTrait, derived_tags

_RecordT = TypeVar('_RecordT', SamplerRecord, SchedulerRecord)


@dataclass(frozen=True)
class SamplingReference:
    """Every bundled sampler and scheduler record and every vocabulary and table they draw on, by id.

    Records name each other and the vocabularies by id: look up a `SamplerRecord.family` in `families`, its
    `variant_traits` in `variants` and its `usage.shared_notes` in `notes`. Get the shared instance from
    `sampling_reference`.
    """
    samplers: Mapping[str, SamplerRecord] = field(default_factory=dict)
    """Sampler records by id."""
    schedulers: Mapping[str, SchedulerRecord] = field(default_factory=dict)
    """Scheduler records by id."""
    tags: Mapping[str, SamplingTag] = field(default_factory=dict)
    """The tag vocabulary by id."""
    sources: Mapping[str, SourceRecord] = field(default_factory=dict)
    """Cited sources by id."""
    families: Mapping[str, SamplerFamily] = field(default_factory=dict)
    """Sampler families by id."""
    variants: Mapping[str, VariantTrait] = field(default_factory=dict)
    """Sampler variant traits by id."""
    pairings: Mapping[str, SamplingPairing] = field(default_factory=dict)
    """Suggested sampler-scheduler pairings by id."""
    notes: Mapping[str, SharedNote] = field(default_factory=dict)
    """Notes several records share, by id."""
    categories: Mapping[str, SamplingCategory] = field(default_factory=dict)
    """Labels for sampler and scheduler categories by id, and for `other`, which holds names with no record."""


def data_dir() -> Traversable:
    """The bundled `data/sampling/` directory."""
    return files('sd_backend_client.reference') / 'data' / 'sampling'


def load_records(directory: Optional[Traversable] = None) -> SamplingReference:
    """Parse and validate every record file, raising `ReferenceDataError` listing every file that fails.

    Records hold only the tags their files list. `sampling_reference` adds the derived ones.

    Parameters
    ----------
    directory : Traversable, optional
        A `data/sampling/`-shaped directory. Defaults to the bundled one.
    """
    directory = data_dir() if directory is None else directory
    errors: list[str] = []
    sources = load_keyed_file(directory.joinpath('sources.toml'), SourceRecord, errors)
    tags = load_keyed_file(directory.joinpath('tags.toml'), SamplingTag, errors)
    families = load_keyed_file(directory.joinpath('families.toml'), SamplerFamily, errors)
    variants = load_keyed_file(directory.joinpath('variants.toml'), VariantTrait, errors)
    pairings = load_keyed_file(directory.joinpath('pairings.toml'), SamplingPairing, errors)
    notes = load_keyed_file(directory.joinpath('notes.toml'), SharedNote, errors)
    categories = load_keyed_file(directory.joinpath('categories.toml'), SamplingCategory, errors)
    samplers = load_record_dir(directory.joinpath('samplers'), SamplerRecord, errors)
    schedulers = load_record_dir(directory.joinpath('schedulers'), SchedulerRecord, errors)
    if errors:
        raise ReferenceDataError('\n'.join(errors))
    return SamplingReference(MappingProxyType(samplers), MappingProxyType(schedulers), MappingProxyType(tags),
                             MappingProxyType(sources), MappingProxyType(families), MappingProxyType(variants),
                             MappingProxyType(pairings), MappingProxyType(notes),
                             MappingProxyType(categories))


@functools.cache
def sampling_reference() -> SamplingReference:
    """Return every bundled sampler and scheduler record, loading them on the first call.

    Returns
    -------
    SamplingReference
        The same instance on every call. Its mappings and records are read-only.
    """
    records = load_records()
    return replace(records, samplers=_with_derived_tags(records.samplers),
                   schedulers=_with_derived_tags(records.schedulers))


def _with_derived_tags(records: Mapping[str, _RecordT]) -> Mapping[str, _RecordT]:
    """`records` with each one's derived tags after the tags its file lists."""
    return MappingProxyType({record_id: record.model_copy(update={'tags': record.tags + derived_tags(record)})
                             for record_id, record in records.items()})


def localized_reference(locale: str) -> SamplingReference:
    """The records with `locale`'s current translations in place of their English text, cached per locale.

    Internal until #241 adds the public `locale` parameter. `locale_overlay.localize` covers the fallbacks.
    """
    return _localized_reference(normalize_locale(locale))


@functools.cache
def _localized_reference(locale: str) -> SamplingReference:
    return localize(sampling_reference(), data_dir(), locale)


_NameIndex: TypeAlias = Mapping[Server, Mapping[str, _RecordT]]
"""Server -> each name it lists -> the record."""


def _build_index(records: Mapping[str, _RecordT]) -> _NameIndex[_RecordT]:
    return {server: {name: record for record in records.values() for name in record.names.on(server)}
            for server in SERVERS}


@functools.cache
def _sampler_index() -> _NameIndex[SamplerRecord]:
    return _build_index(sampling_reference().samplers)


@functools.cache
def _scheduler_index() -> _NameIndex[SchedulerRecord]:
    return _build_index(sampling_reference().schedulers)


def backend_servers(backend: Optional[BackendKind]) -> tuple[Server, ...]:
    """The servers the records tell apart that serve one API, or all of them for None."""
    if backend is None:
        return SERVERS
    return WEBUI_FORKS if backend == BackendKind.WEBUI else ('comfyui',)


def _find(index: _NameIndex[_RecordT], name: str, backend: Optional[BackendKind]) -> Optional[_RecordT]:
    """The record for `name`: one of `backend`'s own names first, then another backend's name for a shared record."""
    servers = backend_servers(backend)
    for server in servers:
        if name in index[server]:
            return index[server][name]
    for server in SERVERS:
        record = index[server].get(name)
        if record is not None and any(record.names.on(listed) for listed in servers):
            return record
    return None


def find_sampler(name: str, backend: Optional[BackendKind] = None) -> Optional[SamplerRecord]:
    """Return the record for a sampler name, or None when no record matches.

    Finding a record doesn't mean the connected server offers the sampler: `Backend.list_samplers` says that.

    Parameters
    ----------
    name : str
        A `list_samplers` option's `name` or `display_name`, or any other name a backend lists the sampler under,
        such as `euler_ancestral`, `Euler a` or `k_euler_a`. Case matters.
    backend : BackendKind, optional
        Return only a sampler that this kind of backend has. On `WEBUI` that means A1111, Forge, reForge or Forge
        Neo. When omitted, every backend's samplers are searched.

    Returns
    -------
    SamplerRecord or None
    """
    return _find(_sampler_index(), name, backend)


def find_scheduler(name: str, backend: Optional[BackendKind] = None) -> Optional[SchedulerRecord]:
    """Return the record for a scheduler name, or None when no record matches.

    Finding a record doesn't mean the connected server offers the scheduler: `Backend.list_schedulers` says that.

    Parameters
    ----------
    name : str
        A `list_schedulers` option's `name` or `display_name`, or any other name a backend lists the scheduler
        under, such as `ddim_uniform`, `ddim` or `SGM Uniform`. Case matters.
    backend : BackendKind, optional
        Return only a scheduler that this kind of backend has. On `WEBUI` that means A1111, Forge, reForge or Forge
        Neo. When omitted, every backend's schedulers are searched.

    Returns
    -------
    SchedulerRecord or None
    """
    return _find(_scheduler_index(), name, backend)
