# Sampler and scheduler reference data

A sourced reference for every sampler and scheduler the supported backends list. It feeds UI text (labels,
tooltips), the tags and categories a client groups choices by, and usage guidance a client can act on: which model a
sampler needs, which settings it ignores, and what step and CFG ranges it wants.

**The structure is provisional.** The schema validates records while they are researched, and
[#205](https://github.com/centuryglass/sd-backend-client/issues/205) reviews it against the finished data. Until
then nothing in the public API reads these records. Note structural problems found during research for #205 instead
of changing the schema mid-research.

This dataset follows the [ControlNet records' README](../controlnet/README.md) wherever this file is silent: its
[Text tiers](../controlnet/README.md#text-tiers), [Writing rules](../controlnet/README.md#writing-rules),
[Sources](../controlnet/README.md#sources) and [Research method](../controlnet/README.md#research-method).

## Layout

```
sd_backend_client/reference/data/sampling/
  README.md              # this file
  sources.toml           # every cited source, by id
  tags.toml              # the tag vocabulary, by id
  samplers/<id>.toml
  schedulers/<id>.toml
```

- **One TOML file per record,** named by its `id`.
- **A record's id is its ComfyUI name** where ComfyUI has the sampler or scheduler (`dpmpp_2m`, `ddim_uniform`).
  Otherwise it is the snake_case form of the Forge-family alias (`euler_dy`, `ode_bosh3`).
- **`names` holds every name each backend lists.** `webui` and `forge` hold the `name` from `/sdapi/v1/samplers` or
  `/sdapi/v1/schedulers`, then its `aliases` and scheduler `label`. `forge` covers Forge, reForge and Forge Neo.
  `comfyui` holds the KSampler option.
- **Sources are this dataset's own.** `sources.toml` is separate from the ControlNet one, since the two cite
  almost nothing in common.

## Schema

The pydantic models in [`sampling_records.py`](../../sampling_records.py) are the schema, with each field documented
there, built on the shared parts in [`record_base.py`](../../record_base.py).
[`scripts/sampling_data.py`](../../../../scripts/sampling_data.py) holds the checks that span records, and
`tests/unit/test_sampling_data.py` runs both in CI. Run `python scripts/sampling_data.py` to load everything and
print a status count.

## Priorities

A record serves four purposes, in this order. Research the higher ones first, and don't hold a record back for a
lower one.

1. **Tooltip text** (`label`, `summary`): what the sampler is good for and when you'd pick it.
2. **Tags and classification:** what a client groups and filters choices by.
3. **Usage guidance** (`usage`): what to do differently with it.
4. **History and mechanism** (`how_it_works`, `origin`): for curious readers.

## Text tiers

- **`summary` says when you'd pick it.** It names a practical strength or use, not the algorithm class. "A
  second-order multistep solver" fails this rule.
- **`how_it_works` is optional at every research status.** Fill it wherever the sampler's code or paper explains
  the mechanism, and list a gap in `open_questions`. The implementation in k-diffusion, ComfyUI or the Forge-family
  code is the main source for it. A sentence on the mechanism is enough when nothing more is documented.
- **`origin` names the paper or pull request that introduced it,** with the year.

## Records and variants

- **Each distinct algorithm is one record, and so is each variant of one** (ancestral, SDE, CFG++, GPU noise, a
  rectified-flow port, a backend's own reimplementation). A variant sets `variant_of` and `variant_kinds`, and
  shares its base's `family`. A family is the id of its base algorithm's record.
- **`similar_to` names records that give close to the same results,** separate from `variant_of`.

## Classification

- **`category`** is one value, the group a record sits in on an advanced-mode list.
- **`tier`** sets the order within a list. A tier other than `standard` cites `tier_sources`: a source, or a
  fixed-seed comparison grid whose script and settings are committed under `scripts/` and that the maintainer has
  reviewed. `similar_to` and judgement tags need the same backing.
- **`base_models` lists the model families the tier and advice were judged on.** Advice that holds only for some
  families goes in a scoped `usage.notes` entry.
- **`convergent` and `model_calls_per_step`** come from the sampler's code.

## Tags

- **`tags.toml` is the whole vocabulary.** A record's `tags` names ids from it, and a new tag is added there with a
  `label` and `summary`.
- **`derived` tags are worked out from traits** by `DERIVED_TAG_RULES` in `sampling_records.py`, so a record never
  lists them. Adding one means adding its rule.
- **Hand-assigned tags cover only what traits can't express.** A judgement tag ("good at low step counts") needs a
  source on each record that carries it.

## Usage guidance

- **Use a structured field wherever one fits,** since a client can act on it: `requires`, `ignores`, `steps`, `cfg`,
  `suggested_schedulers` (or `suggested_samplers`) and `settings`. Every value needs a source.
- **`steps` is an absolute range,** set only for samplers with a real operating range such as LCM. Don't record
  relative advice ("half as many steps as usual"): per-step cost follows from `model_calls_per_step`.
- **Pairings are recorded on both sides.** A sampler's `suggested_schedulers` and each listed scheduler's
  `suggested_samplers` name each other.
- **`notes` are short, independent sentences,** each with an id, so a client can show, scope or translate one on its
  own. Scope a note by `base_models`, `backends` or `contexts` when it doesn't hold everywhere. Backend differences
  under one name (default eta, how `automatic` resolves) and reproducibility across hardware go here.
- **Text has no markup.** Translations ([#149](https://github.com/centuryglass/sd-backend-client/issues/149)) overlay each text field by record id and field name, or by note and
  setting id.

## Scope

- **Every sampler and scheduler name in the recorded fixtures** (`tests/unit/fixtures/recorded/`) has a record, which
  `tests/unit/test_sampling_data.py` checks.
- **Model families:** `sd15`, `sd2`, `sdxl`, `sd3` and `flux`. Add a value to `ModelFamily` when advice needs one.

## Status

| Kind | Records | Stub | Drafted | Verified |
|---|---|---|---|---|
| Samplers | 86 | 0 | 46 | 40 |
| Schedulers | 29 | 0 | 16 | 13 |

`python scripts/sampling_data.py` prints the current counts. Update this table when a session changes them.
