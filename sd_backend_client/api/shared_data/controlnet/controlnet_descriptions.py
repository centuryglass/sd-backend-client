"""Record text for ControlNet discovery results: descriptions, and preprocessor setting labels and tooltips.

The text comes from the reference records (`sd_backend_client.reference`), so this module holds none of its own.
A name with no record falls back to the description of the control type whose `STATIC_CONTROL_TYPE_DEFS` pattern
matches it, so a preprocessor or model the records don't know yet still gets a generic description.
"""
import re
from typing import Literal, Sequence

from sd_backend_client.api.shared_data.controlnet.controlnet_constants import STATIC_CONTROL_TYPE_DEFS
from sd_backend_client.api.shared_data.parameter_def import ParameterDef
from sd_backend_client.reference.controlnet_records import ReferenceBackend
from sd_backend_client.reference.controlnet_reference import find_control_type, find_controlnet_model, \
    find_preprocessor

# The catch-all type in STATIC_CONTROL_TYPE_DEFS. Its patterns match everything, and it has no record.
_ALL_TYPES = 'All'


def describe_control_type(name: str) -> str:
    """Return a control type's record summary, or '' when no record matches, as for `All`."""
    record = find_control_type(name)
    return '' if record is None else record.summary


def _describe_by_pattern(pattern_key: Literal['preprocessor_pattern', 'model_pattern'], *texts: str) -> str:
    """The description of the first control type whose pattern matches the earliest non-empty text, or ''.

    Each text is tried against every type before the next text is tried, so a match on a name beats a match on a
    ComfyUI category.
    """
    for text in texts:
        if not text:
            continue
        for type_name, definition in STATIC_CONTROL_TYPE_DEFS.items():
            pattern = definition.get(pattern_key)
            if type_name == _ALL_TYPES or pattern is None or not re.search(pattern, text):
                continue
            description = describe_control_type(type_name)
            if description:
                return description
    return ''


def describe_preprocessor(name: str, backends: tuple[ReferenceBackend, ...], category: str = '') -> str:
    """Return a preprocessor's record summary, or its control type's when no record matches, or ''.

    Parameters
    ----------
    name : str
        The preprocessor's name on the server: a WebUI module name or a ComfyUI node class name.
    backends : tuple of {'webui', 'forge', 'comfyui'}
        Reference backends to search for the name, in order.
    category : str, optional
        The ComfyUI node category, matched against control type patterns when neither a record nor the name does.
    """
    for backend in backends:
        record = find_preprocessor(name, backend)
        if record is not None and record.summary:
            return record.summary
    return _describe_by_pattern('preprocessor_pattern', name, category)


def describe_preprocessor_parameters(name: str, backends: tuple[ReferenceBackend, ...],
                                    parameters: Sequence[ParameterDef]) -> list[ParameterDef]:
    """Return copies of a preprocessor's parameters with label and tooltip text from its record's settings.

    A parameter whose key is a setting's name on the backend whose record matched takes the setting's `label` as its
    `display_name`, and its `summary` as its `description`, followed by a blank line and any server tooltip. A
    parameter with no matching setting keeps the server's text. A ComfyUI node covering several records uses the one
    for its default settings.

    Parameters
    ----------
    name : str
        The preprocessor's name on the server: a WebUI module name or a ComfyUI node class name.
    backends : tuple of {'webui', 'forge', 'comfyui'}
        Reference backends to search for the name, in order.
    parameters : Sequence[ParameterDef]
        The parameters as the server reports them.
    """
    for backend in backends:
        record = find_preprocessor(name, backend)
        if record is not None:
            break
    else:
        return list(parameters)
    settings = {setting.names[backend]: setting for setting in record.parameters if backend in setting.names}
    described: list[ParameterDef] = []
    for parameter in parameters:
        setting = settings.get(parameter.key)
        if setting is None:
            described.append(parameter)
            continue
        description = parameter.description
        if setting.summary:
            description = f'{setting.summary}\n\n{description}' if description else setting.summary
        described.append(parameter.model_copy(update={'display_name': setting.label, 'description': description}))
    return described


def describe_model(full_model_name: str) -> str:
    """Return a ControlNet model's record summary, or its control type's when no single record matches, or ''."""
    record = find_controlnet_model(full_model_name)
    if record is not None and record.summary:
        return record.summary
    return _describe_by_pattern('model_pattern', full_model_name)
