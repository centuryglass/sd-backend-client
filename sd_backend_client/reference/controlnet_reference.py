"""Loads the bundled ControlNet reference records and matches backend names to them.

Nothing is read until the first call to `controlnet_reference` or a `find_*` function, so importing the package
stays cheap; the parsed records and the name indexes are then cached for the life of the process. The records are
TOML files in `data/controlnet/`, read through `importlib.resources` so they load from a wheel, an editable install
or a zip.
"""
import functools
import re
import tomllib
from dataclasses import dataclass, field
from importlib.resources import files
from importlib.resources.abc import Traversable
from types import MappingProxyType
from typing import Mapping, Optional, TypeVar

from pydantic import BaseModel, ValidationError

from sd_backend_client.reference.controlnet_records import BACKENDS, ControlNetModelRecord, ControlTypeRecord, \
    PreprocessorRecord, ReferenceBackend, Scalar, SourceRecord

_RecordT = TypeVar('_RecordT', bound=BaseModel)

# WebUI ControlNet extensions append ` [<webui_hash>]` to model names. Forge Neo and ComfyUI list file names only.
_WEBUI_MODEL_NAME = re.compile(r'^(?P<name>.*?)(?: \[(?P<hash>[0-9a-f]{8})\])?$')
_WEIGHT_EXTENSION = re.compile(r'\.(safetensors|pth|ckpt|bin)$', re.IGNORECASE)



@dataclass(frozen=True)
class ControlNetReference:
    """Every bundled ControlNet reference record, by id.

    Records name each other by id: look up a `PreprocessorRecord.models` entry in `models`, and a record's `sources`
    entries in `sources`. Get the shared instance from `controlnet_reference`.
    """
    control_types: Mapping[str, ControlTypeRecord] = field(default_factory=dict)
    """Control type records by id."""
    preprocessors: Mapping[str, PreprocessorRecord] = field(default_factory=dict)
    """Preprocessor records by id."""
    models: Mapping[str, ControlNetModelRecord] = field(default_factory=dict)
    """ControlNet model records by id."""
    sources: Mapping[str, SourceRecord] = field(default_factory=dict)
    """Cited sources by id."""


class ReferenceDataError(RuntimeError):
    """One or more reference data files failed to parse or validate. The message lists every failure."""


def data_dir() -> Traversable:
    """The bundled `data/controlnet/` directory."""
    return files('sd_backend_client.reference') / 'data' / 'controlnet'


def _load_toml(entry: Traversable) -> dict:
    return tomllib.loads(entry.read_text(encoding='utf-8'))


def _load_kind(directory: Traversable, model: type[_RecordT], errors: list[str]) -> dict[str, _RecordT]:
    """Every record in one kind's directory, by id, appending each failure to `errors`."""
    records: dict[str, _RecordT] = {}
    entries = sorted((entry for entry in directory.iterdir() if entry.name.endswith('.toml')),
                     key=lambda entry: entry.name)
    for entry in entries:
        relative = f'{directory.name}/{entry.name}'
        try:
            record = model.model_validate(_load_toml(entry))
        except (OSError, tomllib.TOMLDecodeError, ValidationError) as err:
            errors.append(f'{relative}: {err}')
            continue
        record_id = getattr(record, 'id')
        if record_id != entry.name.removesuffix('.toml'):
            errors.append(f'{relative}: id "{record_id}" does not match the file name')
            continue
        records[record_id] = record
    return records


def load_records(directory: Optional[Traversable] = None) -> ControlNetReference:
    """Parse and validate every record file, raising `ReferenceDataError` listing every file that fails.

    Parameters
    ----------
    directory : Traversable, optional
        A `data/controlnet/`-shaped directory. Defaults to the bundled one.
    """
    directory = data_dir() if directory is None else directory
    errors: list[str] = []
    sources: dict[str, SourceRecord] = {}
    try:
        for source_id, source_dict in _load_toml(directory.joinpath('sources.toml')).items():
            try:
                sources[source_id] = SourceRecord.model_validate(source_dict)
            except ValidationError as err:
                errors.append(f'sources.toml [{source_id}]: {err}')
    except (OSError, tomllib.TOMLDecodeError) as err:
        errors.append(f'sources.toml: {err}')
    control_types = _load_kind(directory.joinpath('control_types'), ControlTypeRecord, errors)
    preprocessors = _load_kind(directory.joinpath('preprocessors'), PreprocessorRecord, errors)
    models = _load_kind(directory.joinpath('models'), ControlNetModelRecord, errors)
    if errors:
        raise ReferenceDataError('\n'.join(errors))
    return ControlNetReference(MappingProxyType(control_types), MappingProxyType(preprocessors),
                               MappingProxyType(models), MappingProxyType(sources))


@functools.cache
def controlnet_reference() -> ControlNetReference:
    """Return every bundled ControlNet reference record, loading them on the first call.

    Returns
    -------
    ControlNetReference
        The same instance on every call. Its mappings and records are read-only.
    """
    return load_records()


def _model_name_key(name: str) -> str:
    """A model file name with any folder and weights extension removed, case-folded."""
    base = re.split(r'[\\/]', name)[-1]
    return _WEIGHT_EXTENSION.sub('', base).casefold()


class _NameIndex:
    """Backend names, file names and hashes mapped to the record ids that claim them."""

    def __init__(self, reference: ControlNetReference) -> None:
        self.control_types: dict[str, str] = {}
        for type_id, control_type in reference.control_types.items():
            for name in (type_id, control_type.label, *(name for backend in BACKENDS
                                                        for name in getattr(control_type.names, backend))):
                self.control_types.setdefault(name.casefold(), type_id)
        self.preprocessors: dict[ReferenceBackend, dict[str, list[PreprocessorRecord]]] = {
            backend: {} for backend in BACKENDS}
        for preprocessor in reference.preprocessors.values():
            for backend in BACKENDS:
                for name in getattr(preprocessor.names, backend):
                    self.preprocessors[backend].setdefault(name, []).append(preprocessor)
        self.model_names: dict[str, set[str]] = {}
        self.model_hashes: dict[str, set[str]] = {}
        for model_id, model in reference.models.items():
            for model_file in model.files:
                for name in (model_file.filename, *model_file.also_seen_as):
                    self.model_names.setdefault(_model_name_key(name), set()).add(model_id)
                if model_file.webui_hash:
                    self.model_hashes.setdefault(model_file.webui_hash, set()).add(model_id)


@functools.cache
def _index() -> _NameIndex:
    return _NameIndex(controlnet_reference())


def find_control_type(name: str) -> Optional[ControlTypeRecord]:
    """Return the control type record for a name, or None when no record matches.

    Parameters
    ----------
    name : str
        A record id, label, or any backend's control type name, such as a `get_controlnet_type_categories` key.
        Case is ignored.

    Returns
    -------
    ControlTypeRecord or None
    """
    type_id = _index().control_types.get(name.casefold())
    return None if type_id is None else controlnet_reference().control_types[type_id]


def _pick_by_parameters(records: list[PreprocessorRecord], backend: ReferenceBackend,
                        parameters: Mapping[str, Scalar]) -> Optional[PreprocessorRecord]:
    """The record among several sharing a name whose `name_parameters` the values match, else the default one."""
    if len(records) == 1:
        return records[0]
    matching = [record for record in records
                if record.name_parameters.get(backend)
                and all(key in parameters and parameters[key] == value
                        for key, value in record.name_parameters[backend].items())]
    if matching:
        return max(matching, key=lambda record: len(record.name_parameters[backend]))
    return next((record for record in records if not record.name_parameters.get(backend)), None)


def find_preprocessor(name: str, backend: Optional[ReferenceBackend] = None,
                      parameters: Optional[Mapping[str, Scalar]] = None) -> Optional[PreprocessorRecord]:
    """Return the preprocessor record for a backend's preprocessor name, or None when no record matches.

    Parameters
    ----------
    name : str
        The preprocessor's name as the backend lists it: a WebUI module name or UI label, or a ComfyUI node class
        name. Case matters, since ComfyUI's `Canny` and WebUI's `canny` are different preprocessors.
    backend : {'webui', 'forge', 'comfyui'}, optional
        Where the name comes from. `forge` covers Forge, reForge and Forge Neo. When omitted, the backends are
        searched in that order.
    parameters : Mapping[str, str | int | float | bool], optional
        The preprocessor's parameter values. Some ComfyUI nodes cover several preprocessors, chosen by a switch
        (`LineArtPreprocessor` with `coarse = "enable"` is the coarse line art preprocessor), and these values pick
        among them. Without them, the record for the node's default settings is returned.

    Returns
    -------
    PreprocessorRecord or None
    """
    index = _index()
    for searched in (backend,) if backend is not None else BACKENDS:
        records = index.preprocessors[searched].get(name)
        if records:
            return _pick_by_parameters(records, searched, parameters or {})
    return None


def find_controlnet_model(name: str) -> Optional[ControlNetModelRecord]:
    """Return the model record for a ControlNet model name or file name, or None when no single record matches.

    The name is matched against each record's file names and `also_seen_as` names, ignoring case, folders and the
    weights extension. A WebUI name's ` [hash]` suffix is matched against `ModelFile.webui_hash`: it picks among
    records sharing the file name, and finds a renamed file whose name matches nothing. A name several records share,
    such as diffusers' `diffusion_pytorch_model.safetensors`, returns None unless the hash settles it.

    Parameters
    ----------
    name : str
        A model name as a backend lists it, such as `ControlNetModel.full_model_name`
        (`control_v11p_sd15_canny [d14c016b]`, or `sdxl/diffusers_xl_canny_full.safetensors` on ComfyUI), or a
        bare file name.

    Returns
    -------
    ControlNetModelRecord or None
    """
    match = _WEBUI_MODEL_NAME.match(name.strip())
    assert match is not None  # the pattern matches any string
    index = _index()
    named = index.model_names.get(_model_name_key(match['name']), set())
    pools = [named]
    if match['hash'] is not None:
        hashed = index.model_hashes.get(match['hash'], set())
        pools = [named & hashed, named, hashed if not named else set()]
    for pool in pools:
        if len(pool) == 1:
            return controlnet_reference().models[next(iter(pool))]
        if pool:
            return None
    return None
