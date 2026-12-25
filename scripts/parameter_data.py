"""Cross-record checks, field coverage and a status count for the parameter and upscaler reference data.

The records are TOML files in `sd_backend_client/reference/data/parameters/` (its README describes the layout and the
writing rules), with their schema in `sd_backend_client/reference/parameter_records.py`. The `*_errors` functions
here run the checks that span records, which `tests/unit/test_parameter_data.py` asserts are empty.

`coverage_errors` holds the dataset to every field of `COVERED_MODELS`: each must be named by one record's
`names.library` or be listed in `PLUMBING`, so a new parameter field can't land undocumented.

Usage: python scripts/parameter_data.py    # load everything and print a status count, or the errors
"""
import sys
import typing
from enum import Enum
from types import MappingProxyType
from typing import Iterable, Mapping, Optional

from pydantic import BaseModel

from sd_backend_client.api.comfyui.comfyui_diffusion_params import ComfyUIDiffusionParams
from sd_backend_client.api.comfyui.nodes.model_extensions.differential_diffusion_node import STRENGTH_KEY
from sd_backend_client.api.shared_data.api_datatypes import DiffusionUpscalingParams
from sd_backend_client.api.shared_data.controlnet.controlnet_unit import ControlNetUnit
from sd_backend_client.api.shared_data.diffusion_params import DiffusionParams
from sd_backend_client.api.webui.diffusion_request_body import DiffusionRequestBody
from sd_backend_client.api.webui.soft_inpainting import SOFT_INPAINTING_PARAMETERS
from sd_backend_client.reference.parameter_reference import ParameterReference, load_records
from sd_backend_client.reference.record_base import ReferenceDataError, TextRecord, forbidden_character_errors, \
    verified_status_errors

COVERED_MODELS: tuple[type[BaseModel], ...] = (DiffusionParams, DiffusionRequestBody, ComfyUIDiffusionParams,
                                               DiffusionUpscalingParams, ControlNetUnit)
"""Models whose own fields need a record or a `PLUMBING` entry. A subclass's inherited fields count on its base."""

SOFT_INPAINTING_FIELD = 'DiffusionParams.soft_inpainting_params'
SOFT_INPAINTING_KEYS: tuple[str, ...] = tuple(parameter.key for parameter in SOFT_INPAINTING_PARAMETERS) \
    + (STRENGTH_KEY,)
"""`ParameterDef` keys each backend's soft inpainting takes, covered as `<SOFT_INPAINTING_FIELD>.<key>`."""

PLUMBING: Mapping[str, str] = MappingProxyType({
    'DiffusionParams.init_images': 'the source images, which the img2img records describe',
    'DiffusionParams.mask': 'the inpainting mask image, which the inpainting records describe',
    'DiffusionParams.inpaint_crop_points': 'crop geometry an application computes, not a user setting',
    SOFT_INPAINTING_FIELD: 'a container; each key has its own record',
    'DiffusionParams.return_uncomposited': 'a result option for applications',
    'DiffusionParams.controlnet_units': 'a container; ControlNetUnit fields have their own records',
    'DiffusionRequestBody.include_init_images': 'response contents',
    'DiffusionRequestBody.infotext': 'generation metadata',
    'DiffusionRequestBody.override_settings': 'server settings passthrough',
    'DiffusionRequestBody.override_settings_restore_afterwards': 'server settings passthrough',
    'DiffusionRequestBody.do_not_save_samples': 'server-side file saving',
    'DiffusionRequestBody.do_not_save_grid': 'server-side file saving',
    'DiffusionRequestBody.disable_extra_networks': 'prompt parsing switch for applications',
    'DiffusionRequestBody.send_images': 'response contents',
    'DiffusionRequestBody.save_images': 'server-side file saving',
    'DiffusionRequestBody.comments': 'generation metadata',
    'DiffusionRequestBody.force_task_id': 'server task tracking',
    'DiffusionRequestBody.firstpass_image': 'an input image for applications, not a setting',
    'DiffusionRequestBody.firstphase_width': 'a legacy override of the image width, which has its own record',
    'DiffusionRequestBody.firstphase_height': 'a legacy override of the image height, which has its own record',
    'DiffusionRequestBody.script_name': 'script passthrough',
    'DiffusionRequestBody.script_args': 'script passthrough',
    'DiffusionRequestBody.alwayson_scripts': 'script passthrough',
    'DiffusionRequestBody.sampler_index': 'a deprecated alias of the sampler',
    'DiffusionUpscalingParams.diffusion_params': 'a container; its fields have their own records',
    'DiffusionUpscalingParams.save_upscaled_image': 'server-side file saving',
    'DiffusionUpscalingParams.save_seams_fix_image': 'server-side file saving',
    'DiffusionUpscalingParams.tile_controlnet': 'a ControlNetUnit, whose fields have their own records',
    'ControlNetUnit.image': 'the control image, which the ControlNet records describe',
    'ControlNetUnit.preprocessor': 'described by the ControlNet preprocessor records',
    'ControlNetUnit.model': 'described by the ControlNet model records',
})
"""Covered fields that get no record, each with the reason."""


def own_fields(model: type[BaseModel]) -> list[str]:
    """`model`'s fields that no pydantic base class defines, as `Model.field` paths."""
    inherited: set[str] = set()
    for base in model.__mro__[1:]:
        if isinstance(base, type) and issubclass(base, BaseModel) and base is not BaseModel:
            inherited.update(base.model_fields)
    return [f'{model.__name__}.{name}' for name in model.model_fields if name not in inherited]


def covered_paths(models: Iterable[type[BaseModel]] = COVERED_MODELS) -> list[str]:
    """Every path that needs a record or a `PLUMBING` entry: each model's own fields and each soft inpainting key."""
    paths = [path for model in models for path in own_fields(model)]
    if SOFT_INPAINTING_FIELD in paths:
        paths.extend(f'{SOFT_INPAINTING_FIELD}.{key}' for key in dict.fromkeys(SOFT_INPAINTING_KEYS))
    return paths


def coverage_errors(data: ParameterReference, models: Iterable[type[BaseModel]] = COVERED_MODELS,
                    plumbing: Mapping[str, str] = PLUMBING) -> list[str]:
    """Every covered path with no record or more than one, and every record or plumbing path that names no field."""
    paths = covered_paths(models)
    known = set(paths)
    named: dict[str, list[str]] = {}
    errors: list[str] = []
    for record_id, record in data.parameters.items():
        for path in record.names.library:
            named.setdefault(path, []).append(record_id)
            if path not in known:
                errors.append(f'parameters/{record_id}: names.library names unknown field "{path}"')
    errors.extend(f'PLUMBING names unknown field "{path}"' for path in plumbing if path not in known)
    for path in paths:
        owners = named.get(path, [])
        if path in plumbing and owners:
            errors.append(f'{path}: listed as plumbing, but named by {", ".join(owners)}')
        elif path not in plumbing and not owners:
            errors.append(f'{path}: no record names it, and it is not listed as plumbing')
        elif len(owners) > 1:
            errors.append(f'{path}: named by several records: {", ".join(owners)}')
    return errors


def _field_choices(path: str, models: Iterable[type[BaseModel]]) -> Optional[list[str]]:
    """The fixed choices of the field at `path`, as enum member names or literal strings, or None if it has none."""
    class_name, _, field_name = path.partition('.')
    model = next((model for model in models if model.__name__ == class_name), None)
    if model is None or field_name not in model.model_fields:
        return None
    annotation = model.model_fields[field_name].annotation
    for candidate in (annotation, *typing.get_args(annotation)):
        if isinstance(candidate, type) and issubclass(candidate, Enum):
            return [member.name for member in candidate]
        if typing.get_origin(candidate) is typing.Literal:
            return [str(choice) for choice in typing.get_args(candidate)]
    return None


def value_errors(data: ParameterReference, models: Iterable[type[BaseModel]] = COVERED_MODELS) -> list[str]:
    """Every record whose `values` don't match the choices of a fixed-choice field it names, in either direction."""
    models = tuple(models)
    errors: list[str] = []
    for record_id, record in data.parameters.items():
        keys = [str(value.value) for value in record.values]
        for path in record.names.library:
            choices = _field_choices(path, models)
            if choices is not None and sorted(choices) != sorted(keys):
                errors.append(f'parameters/{record_id}: values {keys} do not match {path}\'s choices {choices}')
    return errors


def _text_records(data: ParameterReference) -> list[tuple[str, TextRecord]]:
    """Every parameter and upscaler record, with the name errors give it."""
    return [*((f'parameters/{record_id}', record) for record_id, record in data.parameters.items()),
            *((f'upscalers/{record_id}', record) for record_id, record in data.upscalers.items())]


def reference_errors(data: ParameterReference) -> list[str]:
    """Every source or related id that doesn't resolve, and every `related` link missing its other side."""
    errors = [f'{owner}: sources names unknown id "{ref}"' for owner, record in _text_records(data)
              for ref in record.sources if ref not in data.sources]
    for record_id, record in data.parameters.items():
        owner = f'parameters/{record_id}'
        for ref in record.related:
            other = data.parameters.get(ref)
            if other is None:
                errors.append(f'{owner}: related names unknown id "{ref}"')
            elif record_id not in other.related:
                errors.append(f'{owner}: related names "{ref}", which does not name it back')
    return errors


def status_errors(data: ParameterReference) -> list[str]:
    """Every `verified` record without a non-tutorial source, or with open questions left."""
    return [error for owner, record in _text_records(data)
            for error in verified_status_errors(owner, record, data.sources)]


def text_errors(data: ParameterReference) -> list[str]:
    """Every record whose text contains a character the writing rules exclude."""
    return [error for owner, record in _text_records(data) for error in forbidden_character_errors(owner, record)]


def upscaler_name_errors(data: ParameterReference) -> list[str]:
    """Every upscaler name that two records claim, since a name must lead to one record."""
    owners: dict[str, list[str]] = {}
    for record_id, record in data.upscalers.items():
        for variant in record.variants:
            for name in variant.names:
                owners.setdefault(name, []).append(record_id)
    return [f'upscaler name "{name}": claimed by several records: {", ".join(ids)}'
            for name, ids in owners.items() if len(ids) > 1]


def all_errors(data: ParameterReference) -> list[str]:
    """Every error the checks above find."""
    return (coverage_errors(data) + value_errors(data) + reference_errors(data) + status_errors(data)
            + text_errors(data) + upscaler_name_errors(data))


def main() -> int:
    """Load everything and print every error, then a status count."""
    try:
        reference = load_records()
    except ReferenceDataError as err:
        print(err)
        return 1
    errors = all_errors(reference)
    lines = list(errors)
    kinds: dict[str, Mapping[str, TextRecord]] = {'parameters': reference.parameters, 'upscalers': reference.upscalers}
    for kind, records in kinds.items():
        counts = ', '.join(f'{sum(1 for record in records.values() if record.research_status == status)} {status}'
                           for status in ('stub', 'drafted', 'verified'))
        lines.append(f'{kind}: {len(records)} records, {counts}')
    print('\n'.join([*lines, f'sources: {len(reference.sources)}']))
    return 1 if errors else 0

if __name__ == '__main__':
    sys.exit(main())
