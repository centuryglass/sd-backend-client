# Generation parameter reference data

A sourced reference for every generation parameter the library exposes: prompts, steps, CFG, denoising strength,
mask settings, hires fix, Ultimate SD Upscale, ControlNet unit settings and the rest. It feeds UI text (labels,
tooltips), usage guidance and the guide's parameter pages. It also describes the upscalers WebUI servers offer by
default (see "Upscalers").

Nothing in the public API reads these records yet.

This dataset follows the [ControlNet records' README](../controlnet/README.md) wherever this file is silent: its
[Text tiers](../controlnet/README.md#text-tiers), [Writing rules](../controlnet/README.md#writing-rules),
[Translations](../controlnet/README.md#translations),
[Sources](../controlnet/README.md#sources) and [Research method](../controlnet/README.md#research-method).

## Layout

```
sd_backend_client/reference/data/parameters/
  README.md                # this file
  sources.toml             # every cited source, by id
  parameters/<id>.toml     # one record per parameter concept
  upscalers/<id>.toml      # one record per upscaler architecture
  locales/<locale>/...     # translations of the files above
```

- **One TOML file per record,** named by its `id`.
- **A record covers one backend-neutral concept, not one field.** `cfg_scale` covers `DiffusionParams.cfg_scale`,
  WebUI's `cfg_scale` and ComfyUI's `KSampler.cfg`. `mask_blur` covers `mask_blur`, `mask_blur_x` and `mask_blur_y`,
  and `image_size` covers `width` and `height`.
- **Sources are this dataset's own,** in its `sources.toml`.

## Schema

The pydantic models in [`parameter_records.py`](../../parameter_records.py) are the schema, with each field documented
there, built on the shared parts in [`record_base.py`](../../record_base.py).
[`scripts/parameter_data.py`](../../../../scripts/parameter_data.py) holds the checks that span records and the field
coverage check, and `tests/unit/test_parameter_data.py` runs them in CI. Run `python scripts/parameter_data.py` to
load everything and print a status count.

## Names

- **`names.library`** names each library field by the class that defines it: `DiffusionParams.steps`, not
  `DiffusionRequestBody.steps`. A soft inpainting setting is a key of a dict field, written
  `DiffusionParams.soft_inpainting_params.<key>`.
- **`names.webui`** lists request body keys, dotted for a nested key (`override_settings.sd_model_checkpoint`). It is
  empty where WebUI takes the value as a positional script argument, such as Ultimate SD Upscale's.
- **`names.comfyui`** lists `NodeClass.input` for each node input that carries the value. It is empty where the client
  applies the value before building the workflow, such as mask blur.
- **`backends`** names the servers that honor the parameter. Differences between WebUI forks go in scoped notes.

## Coverage

Every field of the models in `scripts/parameter_data.py`'s `COVERED_MODELS`, and every soft inpainting key, is named
by exactly one record's `names.library` or listed in its `PLUMBING` with a reason. Plumbing is what a user never sets
as a generation choice: file saving, response contents, script passthrough, containers whose contents have records of
their own. A new field lands with a record, at least a `stub`, or a plumbing entry.

## Text

- **Records hold no types, defaults or ranges.** Those come from each field's `Field(...)`, and the guide links to the
  API reference for them.
- **`description` is how to use the parameter well in general.** Advice that holds only for some kinds of generation,
  model families or backends goes in `usage.notes`, each note scoped with `contexts`, `base_models`, `model_kinds` and
  `backends` as in the [sampling records' Scopes](../sampling/README.md#scopes).
- **Records describe what a parameter does for an artist, not API mechanics.** Wire names, `None` handling and which
  client class honors a field belong in the field's docstring.
- **Tutorials back `description` and `usage.notes` only,** never `how_it_works`.
- **Text has no markup,** so a translation has none to preserve.

## Values

A parameter with a small fixed set of choices lists each in `values`, with a `label`, a `summary` past `stub` and an
optional `description`. A value is keyed by what the library field holds: an enum member's name (`ORIGINAL`), or the
literal string (`Half Tile`). For an enum or `Literal` field the check requires exactly its choices. A free-form field
lists only the fixed options every server offers, such as the hires upscaler's latent modes.

## Upscalers

The upscaler parameters take a name from the server's own list. `upscalers/` describes what those names stand for.

- **One record covers one architecture,** with each model or method a server offers as a `variants` entry. The plain
  resizing methods share the `resampling` record.
- **A variant's `names` are the names WebUI servers list for it.** A server can rename an upscaler once it has
  downloaded the file: `SwinIR 4x` becomes `SwinIR_4x`. Both names go in the list.
- **`backends` names the servers whose code offers the architecture.** A server's list can be shorter, depending on its
  settings and version.
- **ComfyUI's upscale models aren't matched to records.** They are files the user installed, and a file name doesn't
  reliably say which architecture is inside.
- **Every upscaler in the recorded WebUI fixtures needs a record past `stub`.** `tests/unit/test_parameter_data.py`
  checks it.

## Related parameters

`related` names parameters whose effects interact, such as denoising strength and steps. Each link is recorded on both
records.

## Status

`stub` records hold names only. `drafted` ones have the three text tiers and list what is unsettled in
`open_questions`. `verified` ones are fully sourced.
