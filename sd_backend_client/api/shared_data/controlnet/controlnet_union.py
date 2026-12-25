"""Infers the control type a union ControlNet model should run as, from the unit's model and preprocessor names.

A union model covers several control types and is told which one each control image is. The numbering here is the one
xinsir's SDXL Union and Union ProMax models were trained with. Everything uncertain resolves to None, which leaves the
unit untyped.
"""
import re
from enum import IntEnum
from typing import Mapping, Optional

from sd_backend_client.api.shared_data.controlnet.controlnet_constants import STATIC_CONTROL_TYPE_DEFS
from sd_backend_client.reference.controlnet_records import ReferenceBackend, Scalar
from sd_backend_client.reference.controlnet_reference import find_control_type, find_controlnet_model, \
    find_preprocessor


class UnionControlType(IntEnum):
    """A control type of xinsir's union models. Values are the type ids the models were trained with."""
    OPENPOSE = 0
    DEPTH = 1
    THICK_LINE = 2
    THIN_LINE = 3
    NORMAL = 4
    SEGMENT = 5
    TILE = 6
    REPAINT = 7


_PROMAX_ONLY = frozenset({UnionControlType.TILE, UnionControlType.REPAINT})
_BASE_TYPES = frozenset(UnionControlType) - _PROMAX_ONLY

# Model record ids with `adapter = "union"`, and the types each accepts.
_RECORD_TYPES: dict[str, frozenset[UnionControlType]] = {
    'xinsir_union_sdxl': _BASE_TYPES,
    'xinsir_union_promax_sdxl': frozenset(UnionControlType),
}

# Control type record ids. A control type that isn't listed has no union equivalent.
_UNION_TYPES: dict[str, UnionControlType] = {
    'openpose': UnionControlType.OPENPOSE,
    'depth': UnionControlType.DEPTH,
    'softedge': UnionControlType.THICK_LINE,
    'scribble': UnionControlType.THICK_LINE,
    'canny': UnionControlType.THIN_LINE,
    'lineart': UnionControlType.THIN_LINE,
    'mlsd': UnionControlType.THIN_LINE,
    'normal_map': UnionControlType.NORMAL,
    'segmentation': UnionControlType.SEGMENT,
    'tile': UnionControlType.TILE,
    'inpaint': UnionControlType.REPAINT,
}

_PROMAX_NAME = re.compile(r'pro[ _-]?max', re.IGNORECASE)
_UNION_NAME = re.compile(r'union', re.IGNORECASE)
_XINSIR_FAMILY_NAME = re.compile(r'xinsir|xl(?![a-z])', re.IGNORECASE)


def supported_union_types(model_name: str) -> frozenset[UnionControlType]:
    """Return the union control types a ControlNet model accepts, empty for a model not known to be a union model.

    A model with a reference record is judged by the record alone. Any other is judged by its name:

    - `promax` in the file name accepts every type. A folder name doesn't count, since the base model fails when it is
      sent a ProMax type.
    - `union` with `xinsir` or `xl` anywhere in the path accepts the base model's types. `union` alone isn't enough:
      union models for other base models, such as Flux, number their types differently.

    Parameters
    ----------
    model_name : str
        The model's name as the backend lists it, with any folder.
    """
    record = find_controlnet_model(model_name)
    if record is not None:
        return _RECORD_TYPES.get(record.id, frozenset())
    if _PROMAX_NAME.search(re.split(r'[\\/]', model_name)[-1]):
        return frozenset(UnionControlType)
    if _UNION_NAME.search(model_name) and _XINSIR_FAMILY_NAME.search(model_name):
        return _BASE_TYPES
    return frozenset()


def _control_type_ids(preprocessor_name: str, backend: ReferenceBackend,
                      parameters: Optional[Mapping[str, Scalar]]) -> set[str]:
    """Record ids of the control types a preprocessor serves, by its record or else by name pattern."""
    record = find_preprocessor(preprocessor_name, backend, parameters)
    if record is not None:
        return set(record.control_types)
    type_ids: set[str] = set()
    for type_name, definition in STATIC_CONTROL_TYPE_DEFS.items():
        pattern = definition.get('preprocessor_pattern')
        control_type = find_control_type(type_name)
        if control_type is not None and pattern is not None and re.search(pattern, preprocessor_name):
            type_ids.add(control_type.id)
    return type_ids


def infer_union_control_type(model_name: str, preprocessor_name: str, backend: ReferenceBackend,
                             parameters: Optional[Mapping[str, Scalar]] = None) -> Optional[UnionControlType]:
    """Return the control type to run a union model as, or None to leave the unit untyped.

    None covers a model that isn't a known union model, a preprocessor that is unrecognized or serves more than one
    union type, and a type the model doesn't accept.

    Parameters
    ----------
    model_name : str
        The ControlNet model's name as the backend lists it.
    preprocessor_name : str
        The preprocessor's name as the backend lists it.
    backend : {'webui', 'forge', 'comfyui'}
        The backend both names come from.
    parameters : Mapping[str, str | int | float | bool], optional
        The preprocessor's parameter values, as for `find_preprocessor`.
    """
    supported = supported_union_types(model_name)
    if not supported:
        return None
    union_types = {_UNION_TYPES[type_id] for type_id in _control_type_ids(preprocessor_name, backend, parameters)
                   if type_id in _UNION_TYPES}
    if len(union_types) != 1:
        return None
    union_type = union_types.pop()
    return union_type if union_type in supported else None
