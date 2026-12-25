# Sampler and scheduler reference data

A sourced reference for every sampler and scheduler the supported backends list. It feeds UI text (labels,
tooltips), the tags and categories a client groups choices by, and usage guidance a client can act on: which model a
sampler needs, which settings it ignores, and what step and CFG ranges it wants.

The records ship in the wheel, and the package's public lookups (`find_sampler`, `find_scheduler`) match them to
backend names. `Backend.list_samplers` and `Backend.list_schedulers` fill each option's `description` from `summary`.

This dataset follows the [ControlNet records' README](../controlnet/README.md) wherever this file is silent: its
[Text tiers](../controlnet/README.md#text-tiers), [Writing rules](../controlnet/README.md#writing-rules),
[Translations](../controlnet/README.md#translations),
[Sources](../controlnet/README.md#sources) and [Research method](../controlnet/README.md#research-method).

## Layout

```
sd_backend_client/reference/data/sampling/
  README.md              # this file
  sources.toml           # every cited source, by id
  tags.toml              # the tag vocabulary, by id
  families.toml          # sampler families: group label and solver category, by id
  categories.toml        # group headers for sampler and scheduler categories, by id
  variants.toml          # the variant traits samplers combine, by id
  pairings.toml          # suggested sampler-scheduler pairings, by id
  notes.toml             # notes several records share word for word, by id
  samplers/<id>.toml
  schedulers/<id>.toml
  locales/<locale>/...     # translations of the files above
```

- **One TOML file per record,** named by its `id`.
- **A record's id is its ComfyUI name** where ComfyUI has the sampler or scheduler (`dpmpp_2m`, `ddim_uniform`).
  Otherwise it is the snake_case form of the Forge-family alias (`euler_dy`, `ode_bosh3`).
- **`names` holds every name each backend lists, one key per server:** `a1111`, `forge`, `reforge`, `forge_neo` and
  `comfyui`. A WebUI fork's names are the `name` from `/sdapi/v1/samplers` or `/sdapi/v1/schedulers`, then its
  `aliases` and scheduler `label`, as its recorded fixture lists them. `comfyui` holds the KSampler option.
- **`names.comfyui_nodes` lists ComfyUI nodes that run the record outside the KSampler,** such as `SamplerSASolver`
  or `AlignYourStepsScheduler`. They are not lookup names.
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
  rectified-flow port, a backend's own reimplementation).
- **A sampler names its `family` from `families.toml` and its `variant_traits` from `variants.toml`.** The traits say
  how it differs from the family's plain form, which has none. No two records in a family list the same set of
  traits, so a client finds a record's ancestral or CFG++ counterpart by adding or removing one trait. A family's
  plain form needn't exist: DPM++ 3M has only SDE and DY forms.
- **Add a trait to `variants.toml`** when a variant differs in a way no trait names, with a label suited to a
  toggle.
- **`equivalents` names another sampler that gives the same results** with some of its settings, a scheduler, or
  both, in the cases its scope covers: `uni_pc_bh2` is `uni_pc` with its variant setting at `bh2` in the WebUIs.
- **`similar_to` names records that give close to the same results,** separate from traits and equivalents.

## Classification

- **A sampler's category is its family's,** in `families.toml`: how its solver works (`first_order`, `single_step`
  for several model calls per step, `multistep`, `adaptive`, or `dispatcher` for one that runs another sampler chosen
  by a setting). Convergence, tier and model fit are separate fields, never categories. A scheduler sets its own
  `category`. `categories.toml` labels every category of either kind, and `other`, for names with no record.
- **`tier`** sets the order within a list: `recommended`, `standard`, `experimental`, then `legacy`. A
  tier other than `standard` cites `tier_sources`: a source, or a fixed-seed comparison grid whose script and settings are committed under `scripts/` and that the maintainer has
  reviewed. `similar_to` and judgement tags need the same backing.
- **`base_models` lists the model families the tier and advice were judged on.** Advice that holds only for some
  families is scoped (see "Scopes").
- **`convergent` and `model_calls_per_step`** come from the sampler's code. `model_calls_per_step` is a typical
  step's cost, or for a sampler that ignores the step count, the cost of each attempted step. Where steps cost
  different amounts, `average_model_calls_per_step` gives a sourced average over a run.

## Tags

- **`tags.toml` is the whole vocabulary.** A record's `tags` names ids from it, and a new tag is added there with a
  `label` and `summary`.
- **`derived` tags are worked out from traits** by `DERIVED_TAG_RULES` in `sampling_records.py`, so a record never
  lists them. Adding one means adding its rule.
- **Hand-assigned tags cover only what traits can't express.** A judgement tag ("good at low step counts") needs a
  source on each record that carries it.

## Scopes

Notes, overrides, equivalents, pairings and Automatic fallbacks each hold in the cases their scope covers:

- **`backends`** names servers by `names` key. `webui` stands for all four WebUI forks.
- **`base_models`** names model families.
- **`model_kinds`** names kinds of loaded model: `distilled` (LCM, TCD, Lightning, Turbo, Hyper) or `flow`.

An empty field covers every case. Fields combine with AND, and the values in one field with OR. A record's scopes and
setting bindings may only name backends that list it, except in `equivalents`.

## Usage guidance

- **Use a structured field wherever one fits,** since a client can act on it. Every value needs a source.
  - `requires` is a model kind the record needs to work. `made_for` is one it was named or tuned for but doesn't
    need, such as the Turbo samplers' distilled models.
  - `ignores`, `steps` and `cfg` say which controls to disable and what ranges to offer.
  - `automatic_scheduler` is the scheduler a WebUI fork runs for the sampler on Automatic. The `automatic` record's
    `fallbacks` cover samplers that set none.
  - `settings` lists the record's own parameters (see "Settings").
- **`overrides` replace `convergent`, `ignores`, `steps`, `cfg` or `automatic_scheduler` where their scope holds.**
  Two overrides whose scopes overlap may not set the same field, so their order never matters.
- **`steps` is an absolute range,** set only for samplers with a real operating range such as LCM. Don't record
  relative advice ("half as many steps as usual"): per-step cost follows from `model_calls_per_step`.
- **`pairings.toml` holds suggested sampler-scheduler pairings,** each once, with its own scope and sources.
- **`notes` are short, independent sentences,** each with an id, so a client can show, scope or translate one on its
  own. Keep them to what no field expresses: why a value differs, a step count that changes behavior,
  reproducibility across hardware. Text several records repeat word for word goes in `notes.toml`, listed by each
  record's `usage.shared_notes`.
- **Text has no markup.** Translations ([#149](https://github.com/centuryglass/sd-backend-client/issues/149)) overlay each text field by record id and field name, or by note,
  setting, pairing, family or trait id.

## Settings

A setting's `backends` table says how each server exposes it, with a fork's own key taking precedence over `webui`.
A server missing from the table can't change the setting. Each binding gives:

- `name`: the option key or node input, or none when the server runs a fixed value (the binding's or the setting's
  `default`).
- `node`: for ComfyUI, the node class with that input, from the record's `names.comfyui_nodes`. The KSampler exposes
  no sampler or scheduler settings.
- `shared`: true for a WebUI global option several records read, such as `eta_ancestral`.
- `ignored_names`: option keys the server lists for the setting but never reads.
- `default` and `range` where the server's differ from the setting's, and `unsupported_choices` for `enum` values that
  fail.

## Scope

- **Every sampler and scheduler name in the recorded fixtures** (`tests/unit/fixtures/recorded/`) has a record, which
  `tests/unit/test_sampling_data.py` checks.
- **Model families:** `sd15`, `sd2`, `sdxl`, `sd3`, `flux` and `anima`. Add a value to `ModelFamily` when advice needs one.

## Status

| Kind | Records | Stub | Drafted | Verified |
|---|---|---|---|---|
| Samplers | 86 | 0 | 45 | 41 |
| Schedulers | 29 | 0 | 16 | 13 |

`python scripts/sampling_data.py` prints the current counts. Update this table when a session changes them.
