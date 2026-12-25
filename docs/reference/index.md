# API reference

The supported public API is the set of names in the package root's `__all__`. Import them from `sd_backend_client`
itself:

```python
from sd_backend_client import connect_to_backend, DiffusionParams, GenerationResult
```

Every other module, including the ComfyUI node graph and workflow builders, the HTTP layer and the wire formats under
`sd_backend_client.api`, stays importable but is internal and may change or move in any release. These pages cover
only the public names.

| Page | Names |
| --- | --- |
| [Clients](clients.md) | `__version__`, `Backend`, `connect_to_backend`, `A1111Webservice`, `ComfyUiWebservice` |
| [Generation parameters](parameters.md) | `DiffusionParams`, `DiffusionRequestBody`, `ResizeMode`, `InpaintFillOption`, `ScriptRequestData`, `ComfyUIDiffusionParams`, `DiffusionUpscalingParams` |
| [ControlNet](controlnet.md) | `ControlNetUnit`, `ControlNetModel`, `ControlNetPreprocessor`, `PreprocessorParams`, `ControlTypeDef`, `PREPROCESSOR_NONE`, `CONTROLNET_MODEL_NONE` and the WebUI unit-level setting keys |
| [ControlNet reference data](controlnet-reference.md) | `find_control_type`, `find_preprocessor`, `find_controlnet_model`, `controlnet_reference`, `ControlNetReference` and the record models |
| [Sampler and scheduler reference data](sampling-reference.md) | `find_sampler`, `find_scheduler`, `resolve_sampler`, `group_samplers`, `group_schedulers`, `sampling_reference`, `SamplingReference` and the record models |
| [Discovery](discovery.md) | `BackendKind`, `BackendOption`, `BackendCapabilities`, `ParameterDef` |
| [Local detection](detection.md) | `detect`, `SearchLocations`, `default_search_locations`, `DetectionResult`, `DetectedInstall`, `DetectedServer`, `Finding`, `FindingCode`, `FindingSeverity`, `InstallOwner` |
| [Running a local install](launch.md) | `ManagedComfyUI`, `ManagedState`, `ModelSource`, `ModelFolderLayout`, `model_sources`, `write_extra_model_paths`, `has_checkpoints` |
| [Generation handles](generation.md) | `GenerationHandle`, `GenerationStatus`, `GenerationProgress`, `GenerationResult`, `ProgressCallback` |
| [Errors](errors.md) | `SDBackendError` and its subclasses |
