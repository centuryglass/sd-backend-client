"""Groups a server's samplers and schedulers for an advanced-mode list, best choices first.

The order comes from each record's `tier`. Every option given is in the result once, so a client can show the whole
list from the groups alone.
"""
from dataclasses import dataclass
from typing import Callable, Iterable, Optional, get_args

from sd_backend_client.api.shared_data.backend_options import BackendOption
from sd_backend_client.reference.sampling_records import SamplerCategory, SamplerRecord, SamplingRecord, \
    SchedulerCategory, SchedulerRecord, Tier
from sd_backend_client.reference.sampling_reference import find_sampler, find_scheduler, sampling_reference

_TIER_ORDER: tuple[Tier, ...] = ('recommended', 'standard', 'experimental', 'legacy')
_CATEGORY_ORDER: tuple[str, ...] = (*get_args(SamplerCategory), *get_args(SchedulerCategory))

OTHER_CATEGORY = 'other'
"""The `categories.toml` id for names no record has."""


@dataclass(frozen=True)
class OptionGroup:
    """Samplers or schedulers that belong together on a list, best first."""
    id: str
    """A family id from `SamplingReference.families` for samplers, a category id for schedulers, or `other`."""
    label: str
    """The group's header."""
    category: str
    """An id from `SamplingReference.categories`, whose label heads the groups that share it. For schedulers and
    `other`, it is the group's own id."""
    options: tuple[BackendOption, ...]
    """The options in the group, ordered by their records' `tier`."""


def _tier_rank(record: SamplingRecord) -> int:
    return _TIER_ORDER.index(record.tier or 'standard')


def _group(options: Iterable[BackendOption], find: Callable[[str], Optional[SamplingRecord]],
           group_of: Callable[[SamplingRecord], Optional[tuple[str, str, str]]]) -> list[OptionGroup]:
    """The options grouped by `group_of`, which gives a record's group as (category, group id, label), or None.

    Python's sort is stable, so ties keep the server's order.
    """
    grouped: dict[tuple[str, str, str], list[tuple[int, BackendOption]]] = {}
    other: list[BackendOption] = []
    for option in options:
        record = find(option.name)
        key = None if record is None else group_of(record)
        if record is None or key is None:
            other.append(option)
        else:
            grouped.setdefault(key, []).append((_tier_rank(record), option))
    best = {key: min(rank for rank, _ in entries) for key, entries in grouped.items()}
    category_best: dict[str, int] = {}
    for (category, _, _), rank in best.items():
        category_best[category] = min(rank, category_best.get(category, rank))
    ordered = sorted(grouped, key=lambda key: (category_best[key[0]], _CATEGORY_ORDER.index(key[0]), best[key]))
    groups = [OptionGroup(group_id, label, category,
                          tuple(option for _, option in sorted(grouped[category, group_id, label],
                                                               key=lambda entry: entry[0])))
              for category, group_id, label in ordered]
    if other:
        label = sampling_reference().categories[OTHER_CATEGORY].label
        groups.append(OptionGroup(OTHER_CATEGORY, label, OTHER_CATEGORY, tuple(other)))
    return groups


def _sampler_group(record: SamplingRecord) -> Optional[tuple[str, str, str]]:
    if not isinstance(record, SamplerRecord) or record.family is None:
        return None
    family = sampling_reference().families[record.family]
    return family.category, record.family, family.label


def _scheduler_group(record: SamplingRecord) -> Optional[tuple[str, str, str]]:
    if not isinstance(record, SchedulerRecord) or record.category is None:
        return None
    return record.category, record.category, sampling_reference().categories[record.category].label


def group_samplers(options: Iterable[BackendOption]) -> list[OptionGroup]:
    """Group samplers by family for an advanced-mode list, with recommended choices first.

    Families that share a category are next to each other. Categories, the families in one, and the samplers in a
    family are each ordered by their best tier: recommended, standard, experimental, then legacy. Ties keep the
    server's order, except that tied categories have a fixed order. Samplers with no reference record, such as a
    custom node's, form a final `other` group.

    Parameters
    ----------
    options : iterable of BackendOption
        A server's samplers, from `Backend.list_samplers`.

    Returns
    -------
    list of OptionGroup
        Every option, in exactly one group. Empty groups are left out.
    """
    return _group(options, find_sampler, _sampler_group)


def group_schedulers(options: Iterable[BackendOption]) -> list[OptionGroup]:
    """Group schedulers by category for an advanced-mode list, with recommended choices first.

    Categories, and the schedulers in one, are ordered as `group_samplers` orders its groups. Schedulers with no
    reference record form a final `other` group.

    Parameters
    ----------
    options : iterable of BackendOption
        A server's schedulers, from `Backend.list_schedulers`.

    Returns
    -------
    list of OptionGroup
        Every option, in exactly one group. Empty groups are left out.
    """
    return _group(options, find_scheduler, _scheduler_group)
