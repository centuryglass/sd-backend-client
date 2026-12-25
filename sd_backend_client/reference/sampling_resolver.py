"""Works out what a sampler does on one kind of backend, with one kind of model, from its record's scoped values.

A caller can't say which WebUI fork it is connected to, and may not know which model is loaded. So `resolve_sampler`
applies the record to every case that fits what the caller does know, and reports a value only where they all agree.
"""
from dataclasses import dataclass
from itertools import product
from typing import Any, Collection, Mapping, Optional, TypeAlias, get_args

from sd_backend_client.api.shared_data.backend_options import BackendKind
from sd_backend_client.reference.record_base import WEBUI_FORKS, ModelFamily, ModelKind, Server, UsageNote
from sd_backend_client.reference.sampling_records import DERIVED_TAG_RULES, FloatRange, IgnoredParameter, IntRange, \
    SamplerRecord, SamplingSetting, SettingBinding, SharedNote, derived_tags
from sd_backend_client.reference.sampling_reference import backend_servers, find_sampler, sampling_reference

_Case: TypeAlias = tuple[Server, ModelFamily, tuple[ModelKind, ...]]
"""One server, model family and set of model kinds a sampler could be running with."""

_FAMILIES: tuple[ModelFamily, ...] = get_args(ModelFamily)
_KINDS: tuple[ModelKind, ...] = get_args(ModelKind)
_KIND_SETS: tuple[tuple[ModelKind, ...], ...] = ((), *((kind,) for kind in _KINDS), _KINDS)


@dataclass(frozen=True)
class ResolvedSetting:
    """One of a sampler's settings, with how the connected backend may expose it."""
    setting: SamplingSetting
    """The setting's label, type, range and default."""
    binding: Optional[SettingBinding]
    """How the backend exposes it, or None when that depends on the WebUI fork."""
    possible_bindings: tuple[SettingBinding, ...]
    """Each different binding it could have. When `binding` is None, a WebUI's `/sdapi/v1/options` shows which
    `SettingBinding.name` the server has. It may have none of them."""


@dataclass(frozen=True)
class ResolvedSampler:
    """What a sampler does on one kind of backend, with its record's `overrides` applied.

    A value that depends on something unknown, such as the WebUI fork or the loaded model, is left at None and named
    in `varies`. Get one from `resolve_sampler`.
    """
    record: SamplerRecord
    """The sampler's record, whose own values are unresolved."""
    convergent: Optional[bool]
    """Whether the image settles as steps increase, or None when it varies or is unrecorded."""
    ignores: tuple[IgnoredParameter, ...]
    """`DiffusionParams` fields it is sure to ignore. When `varies` names `ignores`, it may ignore others too."""
    steps: Optional[IntRange]
    """The step range it needs, or None when it varies or the sampler has none."""
    cfg: Optional[FloatRange]
    """The CFG scale range it needs, or None when it varies or the sampler has none."""
    automatic_scheduler: Optional[str]
    """The id of the scheduler record that WebUI's Automatic scheduler runs for it. None when it varies, and always
    None on ComfyUI, which has no Automatic scheduler."""
    tags: tuple[str, ...]
    """Tag ids from `SamplingReference.tags` that are sure to apply, worked out from the resolved values."""
    settings: tuple[ResolvedSetting, ...]
    """The sampler's settings that the backend may expose."""
    notes: tuple[UsageNote | SharedNote, ...]
    """Usage notes, the record's own and shared ones, that may apply."""
    varies: frozenset[str]
    """Names of the fields here, out of `convergent`, `ignores`, `steps`, `cfg` and `automatic_scheduler`, whose value
    depends on something unknown."""


def _candidate_servers(record: SamplerRecord, name: str, backend: BackendKind) -> tuple[Server, ...]:
    """The servers that could have listed `name`.

    A shared name, which discovery puts in place of the WebUI's own, could come from any fork that has the record.
    """
    servers = backend_servers(backend)
    by_name = tuple(server for server in servers if name in record.names.on(server))
    return by_name or tuple(server for server in servers if record.names.on(server))


def _automatic_fallback(case: _Case) -> Optional[str]:
    """The scheduler Automatic runs in `case` for a sampler that names none."""
    return next((fallback.scheduler for scheduler in sampling_reference().schedulers.values()
                 for fallback in scheduler.fallbacks if fallback.holds(*case)), None)


def _values(record: SamplerRecord, case: _Case) -> dict[str, Any]:
    """The record's overridable values in one case, and its tags."""
    values: dict[str, Any] = {'convergent': record.convergent}
    for name in ('ignores', 'steps', 'cfg', 'automatic_scheduler'):
        values[name] = getattr(record.usage, name)
    for override in record.overrides:
        if override.holds(*case):
            values.update({name: getattr(override, name) for name in override.set_fields()})
    usage = record.usage.model_copy(update={name: value for name, value in values.items() if name != 'convergent'})
    resolved = record.model_copy(update={'convergent': values['convergent'], 'usage': usage})
    assigned = tuple(tag for tag in record.tags if tag not in DERIVED_TAG_RULES)
    if case[0] not in WEBUI_FORKS:
        values['automatic_scheduler'] = None
    elif values['automatic_scheduler'] is None:
        values['automatic_scheduler'] = _automatic_fallback(case)
    return {**values, 'tags': assigned + derived_tags(resolved)}


def _in_every(values: list[tuple[Any, ...]]) -> tuple[Any, ...]:
    """The entries every tuple holds, in the first one's order."""
    return tuple(entry for entry in values[0] if all(entry in other for other in values))


def _resolve_settings(record: SamplerRecord, servers: tuple[Server, ...]) -> tuple[ResolvedSetting, ...]:
    resolved = []
    for setting in record.usage.settings:
        bindings = [setting.binding(server) for server in servers]
        possible: list[SettingBinding] = []
        for binding in bindings:
            if binding is not None and binding not in possible:
                possible.append(binding)
        if possible:
            agreed = bindings[0] if all(binding == bindings[0] for binding in bindings) else None
            resolved.append(ResolvedSetting(setting, agreed, tuple(possible)))
    return tuple(resolved)


def _check_model(base_model: Optional[str], model_kinds: Optional[Collection[str]]) -> None:
    if base_model is not None and base_model not in _FAMILIES:
        raise ValueError(f'"{base_model}" is not a known model family: use one of {", ".join(_FAMILIES)}, or None')
    unknown = [kind for kind in model_kinds or () if kind not in _KINDS]
    if unknown:
        raise ValueError(f'unknown model kinds {unknown}: model_kinds is a collection of {", ".join(_KINDS)}, or None')


def resolve_sampler(name: str, backend: BackendKind, base_model: Optional[ModelFamily] = None,
                    model_kinds: Optional[Collection[ModelKind]] = None) -> Optional[ResolvedSampler]:
    """Return what a sampler does on a backend, or None when no record of a sampler it has matches.

    The WebUI forks differ in what some samplers do. On `WEBUI`, the forks considered are those that list `name`, so a
    value they disagree on is reported as varying, never guessed.

    Parameters
    ----------
    name : str
        The sampler's name, as `find_sampler` takes it. On WebUI, a `list_samplers` option's `display_name` can narrow
        the forks further than a shared `name` does.
    backend : BackendKind
        The kind of backend it runs on, such as `Backend.kind`.
    base_model : {'sd15', 'sd2', 'sdxl', 'sd3', 'flux', 'anima'}, optional
        The loaded model's family. When omitted, values that depend on it vary.
    model_kinds : collection of {'distilled', 'flow'}, optional
        Every listed kind the loaded model is, where `distilled` covers LCM, TCD, Lightning, Turbo and Hyper models
        and LoRAs. Pass an empty collection for a model that is neither. When omitted, values that depend on it vary.

    Returns
    -------
    ResolvedSampler or None

    Raises
    ------
    ValueError
        If `base_model` or an entry in `model_kinds` isn't one of the listed values.
    """
    _check_model(base_model, model_kinds)
    record = find_sampler(name, backend)
    if record is None:
        return None
    servers = _candidate_servers(record, name, backend)
    cases: list[_Case] = list(product(servers, _FAMILIES if base_model is None else (base_model,),
                                      _KIND_SETS if model_kinds is None else (tuple(model_kinds),)))
    by_case = [_values(record, case) for case in cases]
    agreed: Mapping[str, Any] = by_case[0]
    varies = frozenset(field for field in agreed
                       if field != 'tags' and any(values[field] != agreed[field] for values in by_case))
    shared_notes = sampling_reference().notes
    notes: list[UsageNote | SharedNote] = [*record.usage.notes]
    notes += [shared_notes[note_id] for note_id in record.usage.shared_notes]

    def settled(field: str) -> Any:
        return None if field in varies else agreed[field]

    return ResolvedSampler(
        record=record,
        convergent=settled('convergent'),
        ignores=_in_every([values['ignores'] for values in by_case]),
        steps=settled('steps'),
        cfg=settled('cfg'),
        automatic_scheduler=settled('automatic_scheduler'),
        tags=_in_every([values['tags'] for values in by_case]),
        settings=_resolve_settings(record, servers),
        notes=tuple(note for note in notes if any(note.holds(*case) for case in cases)),
        varies=varies)
