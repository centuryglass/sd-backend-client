"""Cross-record checks and a status count for the ControlNet reference data in the package.

The records are TOML files in `sd_backend_client/reference/data/controlnet/` (its README describes the layout and the
writing rules), with their schema in `sd_backend_client/reference/controlnet_records.py`. The `*_errors` functions
here run the checks that span records, which `tests/unit/test_controlnet_data.py` asserts are empty and the guide's
build (`scripts/guide_hooks.py`) runs before generating pages.

Usage: python scripts/controlnet_data.py    # load everything and print a status count, or the errors
"""
import sys
from typing import Mapping, Sequence

from sd_backend_client.reference.controlnet_records import BACKENDS, ControlNetModelRecord, ControlTypeRecord, \
    PreprocessorRecord
from sd_backend_client.reference.controlnet_reference import ControlNetReference, ReferenceDataError, load_records

# Characters the writing rules exclude from every text field: em and en dashes.
FORBIDDEN_CHARACTERS = ('—', '–')

_Record = ControlTypeRecord | PreprocessorRecord | ControlNetModelRecord

# ControlNetReference fields holding records, in report order.
_RECORD_KINDS = ('control_types', 'preprocessors', 'models')


def _all_records(data: ControlNetReference) -> list[tuple[str, _Record]]:
    """(kind/id, record) for every record, for error messages."""
    return [(f'{dir_name}/{record_id}', record)
            for dir_name in _RECORD_KINDS
            for record_id, record in getattr(data, dir_name).items()]


def reference_errors(data: ControlNetReference) -> list[str]:
    """Every id reference that doesn't resolve to a record of the right kind."""
    errors: list[str] = []

    def check(owner: str, field_name: str, ids: Sequence[str], known: Mapping) -> None:
        errors.extend(f'{owner}: {field_name} names unknown id "{ref}"' for ref in ids if ref not in known)

    for owner, record in _all_records(data):
        check(owner, 'sources', record.sources, data.sources)
        if isinstance(record, ControlTypeRecord):
            check(owner, 'choosing.preprocessors', record.choosing.preprocessors, data.preprocessors)
            check(owner, 'choosing.models', record.choosing.models, data.models)
        elif isinstance(record, PreprocessorRecord):
            check(owner, 'control_types', record.control_types, data.control_types)
            check(owner, 'models', record.models, data.models)
        elif isinstance(record, ControlNetModelRecord):
            check(owner, 'control_types', record.control_types, data.control_types)
            check(owner, 'preprocessors', record.preprocessors, data.preprocessors)
    return errors


def link_errors(data: ControlNetReference) -> list[str]:
    """Every link between records that only one side records.

    A control type's `choosing` lists and each listed record's `control_types` name each other, and so do a
    preprocessor's `models` and a model's `preprocessors`. A model may still list a preprocessor from another control
    type, such as a scribble model reading PiDiNet soft edges.
    """
    errors: list[str] = []
    for type_id, control_type in data.control_types.items():
        for kind, ids, records in (('preprocessors', control_type.choosing.preprocessors, data.preprocessors),
                                   ('models', control_type.choosing.models, data.models)):
            errors.extend(f'control_types/{type_id}: choosing.{kind} lists "{ref}", whose control_types lack it'
                          for ref in ids if ref in records and type_id not in records[ref].control_types)
    for kind, records in (('preprocessors', data.preprocessors), ('models', data.models)):
        for record_id, record in records.items():
            errors.extend(f'{kind}/{record_id}: control type "{type_id}" lacks it in choosing.{kind}'
                          for type_id in record.control_types
                          if type_id in data.control_types
                          and record_id not in getattr(data.control_types[type_id].choosing, kind))
    for preprocessor_id, preprocessor in data.preprocessors.items():
        errors.extend(f'preprocessors/{preprocessor_id}: lists model "{ref}", whose preprocessors lack it'
                      for ref in preprocessor.models
                      if ref in data.models and preprocessor_id not in data.models[ref].preprocessors)
    for model_id, model in data.models.items():
        errors.extend(f'models/{model_id}: lists preprocessor "{ref}", whose models lack it'
                      for ref in model.preprocessors
                      if ref in data.preprocessors and model_id not in data.preprocessors[ref].models)
    return errors


def status_errors(data: ControlNetReference) -> list[str]:
    """Every `verified` record without a non-tutorial source, or with open questions left."""
    errors: list[str] = []
    for owner, record in _all_records(data):
        if record.research_status != 'verified':
            continue
        if record.open_questions:
            errors.append(f'{owner}: verified, but has open_questions')
        if not any(data.sources[ref].kind != 'tutorial' for ref in record.sources if ref in data.sources):
            errors.append(f'{owner}: verified, but has no non-tutorial source')
    return errors


def text_errors(data: ControlNetReference) -> list[str]:
    """Every record whose text contains a character the writing rules exclude."""
    errors: list[str] = []
    for owner, record in _all_records(data):
        text = record.model_dump_json()
        for character in FORBIDDEN_CHARACTERS:
            if character in text:
                errors.append(f'{owner}: contains {character!r}; use ASCII hyphens')
    return errors


def name_collision_errors(data: ControlNetReference) -> list[str]:
    """Every backend name claimed by several records of one kind without `name_parameters` telling them apart.

    Records sharing a name must all set `name_parameters` for that backend, except at most one (the node's default
    behavior).
    """
    errors: list[str] = []
    for kind in ('control_types', 'preprocessors'):
        for backend in BACKENDS:
            claims: dict[str, list[_Record]] = {}
            for record in getattr(data, kind).values():
                for name in getattr(record.names, backend):
                    claims.setdefault(name, []).append(record)
            for name, records in claims.items():
                if len(records) < 2:
                    continue
                unparameterized = [record.id for record in records
                                   if not getattr(record, 'name_parameters', {}).get(backend)]
                if len(unparameterized) > 1:
                    errors.append(f'{kind}: {backend} name "{name}" is claimed by {", ".join(unparameterized)}, '
                                  'and only one of them may omit name_parameters')
    return errors


def all_errors(data: ControlNetReference) -> list[str]:
    """Every cross-record check's errors."""
    return (reference_errors(data) + link_errors(data) + status_errors(data) + text_errors(data)
            + name_collision_errors(data))


def main() -> int:
    """Load everything and print a status count, or every error."""
    try:
        data = load_records()
    except ReferenceDataError as err:
        print(err)
        return 1
    errors = all_errors(data)
    for error in errors:
        print(error)
    for owner_kind in _RECORD_KINDS:
        records = getattr(data, owner_kind).values()
        counts = {status: sum(1 for record in records if record.research_status == status)
                  for status in ('stub', 'drafted', 'verified')}
        print(f'{owner_kind}: {len(records)} records, '
              + ', '.join(f'{count} {status}' for status, count in counts.items()))
    print(f'sources: {len(data.sources)}')
    return 1 if errors else 0


if __name__ == '__main__':
    sys.exit(main())
