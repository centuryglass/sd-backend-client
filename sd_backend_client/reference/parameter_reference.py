"""Loads the bundled generation parameter and upscaler reference records.

Internal: no public name reads them yet. Nothing is read until the first call to `parameter_reference`, and the
parsed records are then cached for the life of the process. The records are TOML files in `data/parameters/`, read
through `importlib.resources` so they load from a wheel, an editable install or a zip.
"""
import functools
from dataclasses import dataclass, field
from importlib.resources import files
from importlib.resources.abc import Traversable
from types import MappingProxyType
from typing import Mapping, Optional

from sd_backend_client.reference.locale_overlay import localize, normalize_locale
from sd_backend_client.reference.parameter_records import ParameterRecord, UpscalerRecord
from sd_backend_client.reference.record_base import ReferenceDataError, SourceRecord, load_keyed_file, \
    load_record_dir


@dataclass(frozen=True)
class ParameterReference:
    """Every bundled parameter record, upscaler record and cited source, by id."""
    parameters: Mapping[str, ParameterRecord] = field(default_factory=dict)
    """Parameter records by id."""
    upscalers: Mapping[str, UpscalerRecord] = field(default_factory=dict)
    """Upscaler architecture records by id."""
    sources: Mapping[str, SourceRecord] = field(default_factory=dict)
    """Cited sources by id."""



def data_dir() -> Traversable:
    """The bundled `data/parameters/` directory."""
    return files('sd_backend_client.reference') / 'data' / 'parameters'


def load_records(directory: Optional[Traversable] = None) -> ParameterReference:
    """Parse and validate every record file, raising `ReferenceDataError` listing every file that fails.

    Parameters
    ----------
    directory : Traversable, optional
        A `data/parameters/`-shaped directory. Defaults to the bundled one.
    """
    directory = data_dir() if directory is None else directory
    errors: list[str] = []
    sources = load_keyed_file(directory.joinpath('sources.toml'), SourceRecord, errors)
    parameters = load_record_dir(directory.joinpath('parameters'), ParameterRecord, errors)
    upscalers = load_record_dir(directory.joinpath('upscalers'), UpscalerRecord, errors)
    if errors:
        raise ReferenceDataError('\n'.join(errors))
    return ParameterReference(MappingProxyType(parameters), MappingProxyType(upscalers),
                              MappingProxyType(sources))


@functools.cache
def parameter_reference() -> ParameterReference:
    """Every bundled parameter and upscaler record, loaded on the first call. Always the same read-only instance."""
    return load_records()


def localized_reference(locale: str) -> ParameterReference:
    """The records with `locale`'s current translations in place of their English text, cached per locale.

    Internal until #241 adds the public `locale` parameter. `locale_overlay.localize` covers the fallbacks.
    """
    return _localized_reference(normalize_locale(locale))


@functools.cache
def _localized_reference(locale: str) -> ParameterReference:
    return localize(parameter_reference(), data_dir(), locale)
