# ControlNet reference data

The package ships a sourced reference for SD 1.5 and SDXL ControlNet control types, preprocessors and models: a
label, a one-sentence summary for tooltips, a description for artists and a note on how each one works, plus usage
advice, settings, file hashes and citations. The same records build the
[ControlNet guide](https://centuryglass.github.io/sd-backend-client/guide/controlnet/).

The `find_*` functions take a name from discovery and return its record, or `None` when no record matches. Nothing
is loaded until the first lookup.

Discovery applies the short text itself: each `ControlNetPreprocessor.description` starts with its record's summary,
and each of its `parameters` takes the matching setting's label as `display_name` and its summary as `description`.

```python
from sd_backend_client import connect_to_backend, find_controlnet_model, find_control_type, find_preprocessor

backend = connect_to_backend('http://127.0.0.1:7860')
for preprocessor in backend.get_controlnet_preprocessors():
    record = find_preprocessor(preprocessor.name, backend.kind)
    tooltip = record.summary if record is not None else ''

model = find_controlnet_model('control_v11p_sd15_canny [d14c016b]')
canny = find_control_type('Canny')
```

Records name each other by id. Follow those ids through `controlnet_reference()`, which holds every record:

```python
from sd_backend_client import controlnet_reference

reference = controlnet_reference()
models_for_canny = [reference.models[model_id] for model_id in canny.choosing.models]
```

A record's `research_status` is `verified` when every claim is sourced, or `drafted` while `open_questions` remain.
The text is English only. A field typed `RecordId` or `TranslatableText` holds a plain `str`.

## Lookups

::: sd_backend_client.find_control_type

::: sd_backend_client.find_preprocessor

::: sd_backend_client.find_controlnet_model

::: sd_backend_client.controlnet_reference

::: sd_backend_client.ControlNetReference

## Records

::: sd_backend_client.ControlTypeRecord
    options:
      inherited_members: true

::: sd_backend_client.PreprocessorRecord
    options:
      inherited_members: true

::: sd_backend_client.ControlNetModelRecord
    options:
      inherited_members: true

::: sd_backend_client.SourceRecord

## Record parts

::: sd_backend_client.BackendNames

::: sd_backend_client.ControlTypeUse

::: sd_backend_client.ControlTypeChoosing

::: sd_backend_client.PreprocessorHardware

::: sd_backend_client.PreprocessorSetting
    options:
      inherited_members: true

::: sd_backend_client.AnnotatorFile

::: sd_backend_client.ModelFile
