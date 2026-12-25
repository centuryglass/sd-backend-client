"""Cross-record checks and a status count for the sampler and scheduler reference data in the package.

The records are TOML files in `sd_backend_client/reference/data/sampling/` (its README describes the layout and the
writing rules), with their schema in `sd_backend_client/reference/sampling_records.py`. The `*_errors` functions here
run the checks that span records, which `tests/unit/test_sampling_data.py` asserts are empty.

Usage: python scripts/sampling_data.py    # load everything and print a status count, or the errors
"""
import sys
from itertools import combinations
from typing import Iterable, Mapping, get_args

from sd_backend_client.reference.record_base import SERVERS, ReferenceDataError, Scope, forbidden_character_errors, \
    verified_status_errors
from sd_backend_client.reference.sampling_records import DERIVED_TAG_RULES, SamplerCategory, SamplerRecord, \
    SamplingRecord, SchedulerCategory
from sd_backend_client.reference.sampling_reference import SamplingReference, load_records

# SamplingReference fields holding records, in report order, with the tag target each kind is.
_RECORD_KINDS = {'samplers': 'sampler', 'schedulers': 'scheduler'}


def _all_records(data: SamplingReference) -> list[tuple[str, SamplingRecord]]:
    """(kind/id, record) for every record, for error messages."""
    return [(f'{kind}/{record_id}', record)
            for kind in _RECORD_KINDS
            for record_id, record in getattr(data, kind).items()]


def _scoped_entries(record: SamplingRecord) -> list[tuple[str, Scope]]:
    """(field name, entry) for every scoped entry on a record."""
    entries: list[tuple[str, Scope]] = [('usage.notes', note) for note in record.usage.notes]
    if isinstance(record, SamplerRecord):
        entries += [('overrides', override) for override in record.overrides]
        entries += [('equivalents', equivalent) for equivalent in record.equivalents]
    else:
        entries += [('fallbacks', fallback) for fallback in record.fallbacks]
    return entries


def reference_errors(data: SamplingReference) -> list[str]:
    """Every id reference that doesn't resolve to an entry of the right kind."""
    errors: list[str] = []

    def check(owner: str, field_name: str, ids: Iterable[str], known: Mapping) -> None:
        errors.extend(f'{owner}: {field_name} names unknown id "{ref}"' for ref in ids if ref not in known)

    for owner, record in _all_records(data):
        same_kind = data.samplers if isinstance(record, SamplerRecord) else data.schedulers
        check(owner, 'sources', record.sources, data.sources)
        check(owner, 'tier_sources', record.tier_sources, data.sources)
        check(owner, 'tags', record.tags, data.tags)
        check(owner, 'similar_to', record.similar_to, same_kind)
        check(owner, 'usage.shared_notes', record.usage.shared_notes, data.notes)
        if record.origin is not None:
            check(owner, 'origin.source', (record.origin.source,), data.sources)
        if isinstance(record, SamplerRecord):
            check(owner, 'family', () if record.family is None else (record.family,), data.families)
            check(owner, 'variant_traits', record.variant_traits, data.variants)
            automatic = [record.usage.automatic_scheduler] + [override.automatic_scheduler
                                                              for override in record.overrides]
            check(owner, 'automatic_scheduler', [ref for ref in automatic if ref is not None], data.schedulers)
            for equivalent in record.equivalents:
                check(owner, 'equivalents.sampler', (equivalent.sampler,), data.samplers)
                if equivalent.scheduler is not None:
                    check(owner, 'equivalents.scheduler', (equivalent.scheduler,), data.schedulers)
                other = data.samplers.get(equivalent.sampler)
                if other is not None:
                    check(owner, f'equivalents ({equivalent.sampler}) settings', equivalent.settings,
                          {setting.id: setting for setting in other.usage.settings})
        else:
            check(owner, 'fallbacks.scheduler', [fallback.scheduler for fallback in record.fallbacks],
                  data.schedulers)
    for pairing_id, pairing in data.pairings.items():
        owner = f'pairings.toml [{pairing_id}]'
        check(owner, 'sampler', (pairing.sampler,), data.samplers)
        check(owner, 'scheduler', (pairing.scheduler,), data.schedulers)
        check(owner, 'sources', pairing.sources, data.sources)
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


def category_errors(data: SamplingReference) -> list[str]:
    """Every category a sampler family or scheduler can have, and `other`, without a `categories.toml` entry for that
    kind, and every entry that is none of them."""
    expected = {'sampler': {*get_args(SamplerCategory), 'other'}, 'scheduler': {*get_args(SchedulerCategory), 'other'}}
    errors: list[str] = []
    for target, wanted in expected.items():
        labelled = {category_id for category_id, category in data.categories.items() if target in category.applies_to}
        errors.extend(f'categories.toml: no {target} category "{category_id}"'
                      for category_id in sorted(wanted - labelled))
        errors.extend(f'categories.toml: "{category_id}" is not a {target} category'
                      for category_id in sorted(labelled - wanted))
    return errors


def backend_errors(data: SamplingReference) -> list[str]:
    """Every scope or setting binding that names a backend the record isn't on.

    A record is on a backend whose `names` list it. ComfyUI also counts when the record has `names.comfyui_nodes`,
    and a scope may always name `webui`. `equivalents` are exempt, since they say how to get the record's results
    where it isn't listed.
    """
    errors: list[str] = []
    for owner, record in _all_records(data):
        present = set(record.names.backends())
        if record.names.comfyui_nodes:
            present.add('comfyui')
        named = [(field_name, entry.backends) for field_name, entry in _scoped_entries(record)
                 if field_name != 'equivalents']
        named += [(f'setting "{setting.id}"', tuple(setting.backends)) for setting in record.usage.settings]
        errors.extend(f'{owner}: {where} names {backend}, which does not list this record'
                      for where, backends in named for backend in backends
                      if backend != 'webui' and backend not in present)
        for setting in record.usage.settings:
            comfyui = setting.backends.get('comfyui')
            if comfyui is not None and comfyui.node and comfyui.node not in record.names.comfyui_nodes:
                errors.append(f'{owner}: setting "{setting.id}" names node {comfyui.node}, which is not in '
                              'names.comfyui_nodes')
    return errors


def overlap_errors(data: SamplingReference) -> list[str]:
    """Every pair of overrides that can hold in one case and set the same field, and every overlapping fallbacks.

    This is what keeps the result of applying overrides independent of their order.
    """
    errors: list[str] = []
    for owner, record in _all_records(data):
        if isinstance(record, SamplerRecord):
            for (first, a), (second, b) in combinations(enumerate(record.overrides), 2):
                shared = set(a.set_fields()) & set(b.set_fields())
                if shared and a.overlaps(b):
                    errors.append(f'{owner}: overrides {first} and {second} overlap and both set '
                                  f'{", ".join(sorted(shared))}')
        else:
            for (first, a), (second, b) in combinations(enumerate(record.fallbacks), 2):
                if a.overlaps(b):
                    errors.append(f'{owner}: fallbacks {first} and {second} overlap')
    return errors


def variant_errors(data: SamplingReference) -> list[str]:
    """Every sampler sharing its family and set of variant traits with another.

    A family's records differ by their traits, so the pair identifies one record.
    """
    seen: dict[tuple[str, frozenset[str]], str] = {}
    errors: list[str] = []
    for sampler_id, sampler in data.samplers.items():
        if sampler.family is None:
            continue
        key = (sampler.family, frozenset(sampler.variant_traits))
        if key in seen:
            errors.append(f'samplers/{sampler_id}: same family and variant traits as samplers/{seen[key]}')
        else:
            seen[key] = sampler_id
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
    """Every record or vocabulary entry whose text contains a character the writing rules exclude."""
    entries = [*_all_records(data)]
    for file_name, table in (('tags.toml', data.tags), ('families.toml', data.families),
                             ('variants.toml', data.variants), ('notes.toml', data.notes),
                             ('categories.toml', data.categories),
                             ('pairings.toml', data.pairings)):
        entries.extend((f'{file_name} [{entry_id}]', entry) for entry_id, entry in table.items())
    return [error for owner, entry in entries for error in forbidden_character_errors(owner, entry)]


def name_collision_errors(data: SamplingReference) -> list[str]:
    """Every backend name that several records of one kind claim."""
    errors: list[str] = []
    for kind in _RECORD_KINDS:
        for backend in SERVERS:
            claims: dict[str, list[str]] = {}
            for record_id, record in getattr(data, kind).items():
                for name in record.names.on(backend):
                    claims.setdefault(name, []).append(record_id)
            errors.extend(f'{kind}: {backend} name "{name}" is claimed by {", ".join(record_ids)}'
                          for name, record_ids in claims.items() if len(record_ids) > 1)
    return errors


def all_errors(data: SamplingReference) -> list[str]:
    """Every cross-record check's errors."""
    return (reference_errors(data) + tag_errors(data) + category_errors(data) + backend_errors(data)
            + overlap_errors(data) + variant_errors(data) + tier_errors(data) + status_errors(data) + text_errors(data)
            + name_collision_errors(data))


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
        print(f'tags: {len(data.tags)}, sources: {len(data.sources)}, families: {len(data.families)}, '
              f'variant traits: {len(data.variants)}, pairings: {len(data.pairings)}, shared notes: {len(data.notes)}')
    return 1 if errors else 0


if __name__ == '__main__':
    sys.exit(main())
