# Running a local install

`ManagedComfyUI` runs a ComfyUI install on disk as a child process, such as one `detect` found, and gives back a
connected `ComfyUiWebservice` once it serves. It only ever stops the process it started.

::: sd_backend_client.ManagedComfyUI

::: sd_backend_client.ManagedState

## Models from other installs

`model_sources` lists the models folders of the installs `detect` found, and `write_extra_model_paths` writes them
to a file the caller owns, which `ManagedComfyUI` passes to ComfyUI with `--extra-model-paths-config`. No model file is
copied, moved or linked, and the install's own `extra_model_paths.yaml` is left as it is. `has_checkpoints` checks the
result once the server is ready.

::: sd_backend_client.model_sources

::: sd_backend_client.write_extra_model_paths

::: sd_backend_client.ModelSource

::: sd_backend_client.ModelFolderLayout

::: sd_backend_client.has_checkpoints
