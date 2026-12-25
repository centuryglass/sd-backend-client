# Sampler and scheduler reference data

The package ships a sourced reference for every sampler and scheduler that ComfyUI, A1111, Forge, reForge and Forge
Neo list: a label, a one-sentence summary for tooltips, a description for artists and a note on how each one works, plus
tiers, tags, usage guidance, settings and citations.

`find_sampler` and `find_scheduler` take a name from discovery and return its record, or `None` when no record matches,
as for a sampler a custom node adds. Nothing is loaded until the first lookup. Discovery applies the short text itself:
each `list_samplers()` and `list_schedulers()` option's `description` is its record's summary.

```python
from sd_backend_client import connect_to_backend, find_sampler

backend = connect_to_backend('http://127.0.0.1:7860')
for option in backend.list_samplers():
    record = find_sampler(option.name, backend.kind)
    if record is not None:
        print(option.name, record.tier, record.tags, option.description)
```

Records name each other and their vocabularies by id. Follow those ids through `sampling_reference()`, which holds
everything. A sampler shares its `family` with its variants, and its `variant_traits` say how it differs from the
family's plain form:

```python
from sd_backend_client import find_sampler, sampling_reference

reference = sampling_reference()
sampler = find_sampler('euler_ancestral')
print(reference.families[sampler.family].label)                          # Euler
print([reference.variants[trait].label for trait in sampler.variant_traits])  # ['Ancestral']
print([reference.tags[tag].label for tag in sampler.tags])               # ['Stochastic']
schedulers = [pairing.scheduler for pairing in reference.pairings.values() if pairing.sampler == 'dpmpp_2m']
```

## What a sampler does on your server

A record's values and `tags` are its own, before any `overrides` for a backend or model. `resolve_sampler` applies them
for the connected backend, so a client can disable a control the sampler ignores or offer the range it needs:

```python
from sd_backend_client import resolve_sampler

sampler = resolve_sampler('dpm_adaptive', backend.kind, base_model='sd15', model_kinds=())
if 'steps' in sampler.ignores:
    print('The step count has no effect')
```

The WebUI API doesn't say which fork is serving it, and the forks differ. A value that depends on the fork, or on a
model you didn't describe, is `None` and named in `ResolvedSampler.varies`.

## Listing every option

`group_samplers` and `group_schedulers` arrange a server's options for a menu that shows all of them. Recommended choices
come first and legacy ones last, and names with no record go in a final "Other" group. Samplers are grouped by family,
and the families in one category are next to each other:

```python
from itertools import groupby

from sd_backend_client import group_samplers

for category, groups in groupby(group_samplers(backend.list_samplers()), key=lambda group: group.category):
    print(reference.categories[category].label)
    for group in groups:
        print('  ', group.label, [option.display_name or option.name for option in group.options])
```

## Research status

A record's `research_status` is `verified` when every claim is sourced, or `drafted` while `open_questions` remain.
The text is English only. A field typed `RecordId` or `TranslatableText` holds a plain `str`.

## Lookups

::: sd_backend_client.find_sampler

::: sd_backend_client.find_scheduler

::: sd_backend_client.resolve_sampler

::: sd_backend_client.ResolvedSampler

::: sd_backend_client.ResolvedSetting

::: sd_backend_client.group_samplers

::: sd_backend_client.group_schedulers

::: sd_backend_client.OptionGroup

::: sd_backend_client.sampling_reference

::: sd_backend_client.SamplingReference

## Records

::: sd_backend_client.SamplerRecord
    options:
      inherited_members: true

::: sd_backend_client.SchedulerRecord
    options:
      inherited_members: true

## Vocabularies

::: sd_backend_client.SamplerFamily

::: sd_backend_client.SamplingCategory

::: sd_backend_client.VariantTrait

::: sd_backend_client.SamplingTag

::: sd_backend_client.SamplingPairing
    options:
      inherited_members: true

::: sd_backend_client.SharedNote
    options:
      inherited_members: true

## Record parts

::: sd_backend_client.SamplingNames

::: sd_backend_client.SamplerUsage
    options:
      inherited_members: true

::: sd_backend_client.SchedulerUsage
    options:
      inherited_members: true

::: sd_backend_client.SamplerOverride
    options:
      inherited_members: true

::: sd_backend_client.SamplerEquivalent
    options:
      inherited_members: true

::: sd_backend_client.AutomaticFallback
    options:
      inherited_members: true

::: sd_backend_client.SamplingSetting

::: sd_backend_client.SettingBinding

::: sd_backend_client.SamplingOrigin

::: sd_backend_client.UsageNote
    options:
      inherited_members: true

::: sd_backend_client.IntRange

::: sd_backend_client.FloatRange
