"""Cross-record checks and a status count for the sampler and scheduler reference data in the package.

The records are TOML files in `sd_backend_client/reference/data/sampling/` (its README describes the layout and the
writing rules), with their schema in `sd_backend_client/reference/sampling_records.py`. The `*_errors` functions here
run the checks that span records, which `tests/unit/test_sampling_data.py` asserts are empty.

Usage: python scripts/sampling_data.py    # load everything and print a status count, or the errors
"""
import sys
from typing import Mapping, Sequence

from sd_backend_client.reference.record_base import BACKENDS, ReferenceDataError, forbidden_character_errors, \
    verified_status_errors
from sd_backend_client.reference.sampling_records import DERIVED_TAG_RULES, SamplerRecord, SamplingRecord
from sd_backend_client.reference.sampling_reference import SamplingReference, load_records

# SamplingReference fields holding records, in report order, with the tag target each kind is.
_RECORD_KINDS = {'samplers': 'sampler', 'schedulers': 'scheduler'}


def _all_records(data: SamplingReference) -> list[tuple[str, SamplingRecord]]:
    """(kind/id, record) for every record, for error messages."""
    return [(f'{kind}/{record_id}', record)
            for kind in _RECORD_KINDS
            for record_id, record in getattr(data, kind).items()]


def reference_errors(data: SamplingReference) -> list[str]:
    """Every id reference that doesn't resolve to an entry of the right kind."""
    errors: list[str] = []

    def check(owner: str, field_name: str, ids: Sequence[str], known: Mapping) -> None:
        errors.extend(f'{owner}: {field_name} names unknown id "{ref}"' for ref in ids if ref not in known)

    for owner, record in _all_records(data):
        same_kind = data.samplers if isinstance(record, SamplerRecord) else data.schedulers
        check(owner, 'sources', record.sources, data.sources)
        check(owner, 'tier_sources', record.tier_sources, data.sources)
        check(owner, 'tags', record.tags, data.tags)
        check(owner, 'similar_to', record.similar_to, same_kind)
        if record.origin is not None:
            check(owner, 'origin.source', (record.origin.source,), data.sources)
        if isinstance(record, SamplerRecord):
            check(owner, 'family', () if record.family is None else (record.family,), data.samplers)
            check(owner, 'variant_of', () if record.variant_of is None else (record.variant_of,), data.samplers)
            check(owner, 'usage.suggested_schedulers', [pair.id for pair in record.usage.suggested_schedulers],
                  data.schedulers)
        else:
            check(owner, 'usage.suggested_samplers', [pair.id for pair in record.usage.suggested_samplers],
                  data.samplers)
    return errors


def tag_errors(data: SamplingReference) -> list[str]:
    """Every misused tag, and every mismatch between `tags.toml`'s derived tags and `DERIVED_TAG_RULES`.

    A tag a record lists by hand must not be derived, and must apply to the record's kind.
    """
    errors: list[str] = []
    derived = {tag_id for tag_id, tag in data.tags.items() if tag.derived}
    errors.extend(f'tags.toml: derived tag "{tag_id}" has no rule in DERIVED_TAG_RULES'
                  for tag_id in sorted(derived - DERIVED_TAG_RULES.keys()))
    errors.extend(f'tags.toml: DERIVED_TAG_RULES has "{tag_id}", which is not a derived tag'
                  for tag_id in sorted(DERIVED_TAG_RULES.keys() - derived))
    for kind, target in _RECORD_KINDS.items():
        for record_id, record in getattr(data, kind).items():
            for tag_id in record.tags:
                tag = data.tags.get(tag_id)
                if tag is None:
                    continue
                if tag.derived:
                    errors.append(f'{kind}/{record_id}: tag "{tag_id}" is derived from traits; remove it')
                if target not in tag.applies_to:
                    errors.append(f'{kind}/{record_id}: tag "{tag_id}" does not apply to a {target}')
    return errors


def link_errors(data: SamplingReference) -> list[str]:
    """Every pairing only one side records.

    A sampler's `usage.suggested_schedulers` and each listed scheduler's `usage.suggested_samplers` name each other.
    """
    errors: list[str] = []
    for sampler_id, sampler in data.samplers.items():
        for pair in sampler.usage.suggested_schedulers:
            scheduler = data.schedulers.get(pair.id)
            if scheduler is not None and sampler_id not in {back.id for back in scheduler.usage.suggested_samplers}:
                errors.append(f'samplers/{sampler_id}: suggests scheduler "{pair.id}", which does not suggest it back')
    for scheduler_id, scheduler in data.schedulers.items():
        for pair in scheduler.usage.suggested_samplers:
            sampler = data.samplers.get(pair.id)
            if sampler is not None and scheduler_id not in {back.id for back in sampler.usage.suggested_schedulers}:
                errors.append(f'schedulers/{scheduler_id}: suggests sampler "{pair.id}", which does not suggest it '
                              'back')
    return errors


def family_errors(data: SamplingReference) -> list[str]:
    """Every variant whose family differs from its base's, and every family that names a record outside itself.

    A family is the id of its base algorithm's record, so that record's own `family` is its id.
    """
    errors: list[str] = []
    for sampler_id, sampler in data.samplers.items():
        base = data.samplers.get(sampler.variant_of or '')
        if base is not None and None not in (sampler.family, base.family) and sampler.family != base.family:
            errors.append(f'samplers/{sampler_id}: family "{sampler.family}" differs from its base "{base.id}"\'s '
                          f'family "{base.family}"')
        family = data.samplers.get(sampler.family or '')
        if family is not None and family.family is not None and family.family != family.id:
            errors.append(f'samplers/{sampler_id}: family "{family.id}" is itself in family "{family.family}"')
    return errors


def tier_errors(data: SamplingReference) -> list[str]:
    """Every record whose tier is not `standard` and cites no `tier_sources`."""
    return [f'{owner}: tier "{record.tier}" needs tier_sources'
            for owner, record in _all_records(data)
            if record.tier not in (None, 'standard') and not record.tier_sources]


def status_errors(data: SamplingReference) -> list[str]:
    """Every `verified` record without a non-tutorial source, or with open questions left."""
    return [error for owner, record in _all_records(data)
            for error in verified_status_errors(owner, record, data.sources)]


def text_errors(data: SamplingReference) -> list[str]:
    """Every record or tag whose text contains a character the writing rules exclude."""
    entries = [*_all_records(data), *((f'tags.toml [{tag_id}]', tag) for tag_id, tag in data.tags.items())]
    return [error for owner, entry in entries for error in forbidden_character_errors(owner, entry)]


def name_collision_errors(data: SamplingReference) -> list[str]:
    """Every backend name that several records of one kind claim."""
    errors: list[str] = []
    for kind in _RECORD_KINDS:
        for backend in BACKENDS:
            claims: dict[str, list[str]] = {}
            for record_id, record in getattr(data, kind).items():
                for name in getattr(record.names, backend):
                    claims.setdefault(name, []).append(record_id)
            errors.extend(f'{kind}: {backend} name "{name}" is claimed by {", ".join(record_ids)}'
                          for name, record_ids in claims.items() if len(record_ids) > 1)
    return errors


def all_errors(data: SamplingReference) -> list[str]:
    """Every cross-record check's errors."""
    return (reference_errors(data) + tag_errors(data) + link_errors(data) + family_errors(data) + tier_errors(data)
            + status_errors(data) + text_errors(data) + name_collision_errors(data))


def main() -> int:
    """Load everything and print a status count, or every error."""
    try:
        data = load_records()
        errors = all_errors(data)
    except ReferenceDataError as err:
        errors, data = [str(err)], None
    if errors:
        print('\n'.join(errors))
    if data is not None:
        for kind in _RECORD_KINDS:
            records = getattr(data, kind).values()
            counts = ', '.join(f'{sum(1 for record in records if record.research_status == status)} {status}'
                               for status in ('stub', 'drafted', 'verified'))
            print(f'{kind}: {len(records)} records, {counts}')
        print(f'tags: {len(data.tags)}, sources: {len(data.sources)}')
    return 1 if errors else 0


if __name__ == '__main__':
    sys.exit(main())
