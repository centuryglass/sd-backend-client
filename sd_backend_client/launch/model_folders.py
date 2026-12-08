"""Lets a managed ComfyUI use model folders from other installs, through an extra model paths file the caller owns.

ComfyUI reads extra model folders from YAML files named with `--extra-model-paths-config`, a flag it accepts more than
once, as well as from the install's own `extra_model_paths.yaml`. This module writes a separate file for the
`ManagedComfyUI` `extra_model_paths_configs` argument, so the install's own file and the entries a user added to it
are never touched. The YAML is written as text, with no YAML library.

Every folder is written as an absolute path in a literal block scalar (`|-`), which YAML reads verbatim: Windows
paths, spaces and quote characters need no escaping. ComfyUI expands `~` and environment variables in a section's
`base_path` but not in folder values, so no `base_path` is written.
"""
import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path, PurePath
from typing import Iterable, Sequence

from sd_backend_client.api.shared_data.backend import Backend
from sd_backend_client.api.shared_data.backend_options import BackendKind
from sd_backend_client.discovery.detected_backend import DetectedInstall, DetectionResult, InstallOwner

FILE_HEADER = '# Extra model folders for ComfyUI, written by sd_backend_client. Rewritten on each write.\n'

# Stability Matrix keeps installs in `<library>/Packages/<name>` and shared models in `<library>/Models`.
STABILITY_MATRIX_PACKAGES_FOLDER = 'Packages'
STABILITY_MATRIX_MODELS_FOLDER = 'Models'


class ModelFolderLayout(Enum):
    """How a models folder names its subfolders, which decides the ComfyUI model type each one holds."""
    WEBUI = 'webui'
    """An A1111 or Forge `models/` folder: `Stable-diffusion`, `Lora`, `VAE`, `ControlNet` and so on. Its embeddings
    are read from the `embeddings/` folder beside it, where the WebUI keeps them."""
    COMFYUI = 'comfyui'
    """A ComfyUI `models/` folder, whose subfolders are named after ComfyUI's model types."""
    STABILITY_MATRIX = 'stability_matrix'
    """Stability Matrix's shared `Models/` folder: `StableDiffusion`, `Lora`, `TextEncoders` and so on."""


# Each layout's ComfyUI model types, with the folders holding each one relative to the source folder.
_WEBUI_FOLDERS: dict[str, tuple[str, ...]] = {
    'checkpoints': ('Stable-diffusion',),
    'configs': ('Stable-diffusion',),
    'vae': ('VAE',),
    'loras': ('Lora', 'LyCORIS'),
    'upscale_models': ('ESRGAN', 'RealESRGAN', 'SwinIR', 'DAT'),
    'embeddings': ('../embeddings',),
    'hypernetworks': ('hypernetworks',),
    'controlnet': ('ControlNet',),
    'text_encoders': ('text_encoders',),
}
# The `comfyui` section of ComfyUI's `extra_model_paths.yaml.example`, less the folders outside `models/`.
_COMFYUI_FOLDERS: dict[str, tuple[str, ...]] = {
    'checkpoints': ('checkpoints',),
    'configs': ('configs',),
    'loras': ('loras',),
    'vae': ('vae',),
    'text_encoders': ('text_encoders', 'clip'),
    'diffusion_models': ('unet', 'diffusion_models'),
    'clip_vision': ('clip_vision',),
    'style_models': ('style_models',),
    'embeddings': ('embeddings',),
    'diffusers': ('diffusers',),
    'vae_approx': ('vae_approx',),
    'controlnet': ('controlnet', 't2i_adapter'),
    'gligen': ('gligen',),
    'upscale_models': ('upscale_models',),
    'latent_upscale_models': ('latent_upscale_models',),
    'hypernetworks': ('hypernetworks',),
    'photomaker': ('photomaker',),
    'classifiers': ('classifiers',),
    'model_patches': ('model_patches',),
    'audio_encoders': ('audio_encoders',),
    'background_removal': ('background_removal',),
    'frame_interpolation': ('frame_interpolation',),
    'geometry_estimation': ('geometry_estimation',),
    'optical_flow': ('optical_flow',),
    'detection': ('detection',),
}
# The mapping Stability Matrix itself writes into the `extra_model_paths.yaml` of the ComfyUI packages it installs.
_STABILITY_MATRIX_FOLDERS: dict[str, tuple[str, ...]] = {
    'checkpoints': ('StableDiffusion',),
    'vae': ('VAE',),
    'loras': ('Lora', 'LyCORIS'),
    'upscale_models': ('ESRGAN', 'RealESRGAN', 'SwinIR'),
    'embeddings': ('Embeddings',),
    'hypernetworks': ('Hypernetwork',),
    'controlnet': ('ControlNet', 'T2IAdapter'),
    'clip': ('TextEncoders',),
    'clip_vision': ('ClipVision',),
    'diffusers': ('Diffusers',),
    'gligen': ('GLIGEN',),
    'vae_approx': ('ApproxVAE',),
    'ipadapter': ('IpAdapter', 'IpAdapters15', 'IpAdaptersXl'),
    'prompt_expansion': ('PromptExpansion',),
    'ultralytics': ('Ultralytics',),
    'ultralytics_bbox': ('Ultralytics/bbox',),
    'ultralytics_segm': ('Ultralytics/segm',),
    'sams': ('Sams',),
    'diffusion_models': ('DiffusionModels',),
    'style_models': ('StyleModels',),
    'audio_encoders': ('AudioEncoders',),
    'model_patches': ('ModelPatches',),
    'background_removal': ('BackgroundRemoval',),
}
LAYOUT_FOLDERS: dict[ModelFolderLayout, dict[str, tuple[str, ...]]] = {
    ModelFolderLayout.WEBUI: _WEBUI_FOLDERS,
    ModelFolderLayout.COMFYUI: _COMFYUI_FOLDERS,
    ModelFolderLayout.STABILITY_MATRIX: _STABILITY_MATRIX_FOLDERS,
}


@dataclass(frozen=True)
class ModelSource:
    """A models folder from another install, and the layout of its subfolders.

    Attributes
    ----------
    path: PurePath
        The models folder itself, such as a WebUI's `models/`, not the install holding it. It must be absolute.
    layout: ModelFolderLayout
        How the folder names its subfolders.
    """
    path: PurePath
    layout: ModelFolderLayout


def _join(base: PurePath, relative: str) -> PurePath:
    """Join a `/`-separated relative folder to `base`, where `..` steps up to the parent."""
    for part in relative.split('/'):
        base = base.parent if part == '..' else base / part
    return base


def extra_model_paths_yaml(sources: Iterable[ModelSource]) -> str:
    """Return the text of a ComfyUI extra model paths file holding one section per source.

    Sections are named after their layout and position, such as `webui_1`. Every layout folder is listed, whether or
    not it exists, since ComfyUI skips folders it can't read.

    Raises
    ------
    ValueError
        If a source path is relative, or holds a line break.
    """
    lines = [FILE_HEADER.rstrip('\n')]
    for index, source in enumerate(sources, start=1):
        if not source.path.is_absolute():
            raise ValueError(f'Model folder paths must be absolute, got {str(source.path)!r}')
        if '\n' in str(source.path) or '\r' in str(source.path):
            raise ValueError(f'Model folder paths can\'t hold line breaks, got {str(source.path)!r}')
        lines.append(f'{source.layout.value}_{index}:')
        for model_type, folders in LAYOUT_FOLDERS[source.layout].items():
            lines.append(f'  {model_type}: |-')
            lines.extend(f'    {_join(source.path, folder)}' for folder in folders)
    return '\n'.join(lines) + '\n'


def write_extra_model_paths(path: str | os.PathLike[str], sources: Sequence[ModelSource]) -> None:
    """Write a ComfyUI extra model paths file listing the folders in `sources`, replacing any file at `path`.

    `path` must be somewhere the caller owns, not an install's own `extra_model_paths.yaml`. Pass it to
    `ManagedComfyUI` as one of its `extra_model_paths_configs`. Missing parent folders are created.

    Parameters
    ----------
    path: str | os.PathLike[str]
        The file to write.
    sources: Sequence[ModelSource]
        The models folders to list, such as those `model_sources` returns.

    Raises
    ------
    ValueError
        If a source path is relative, or holds a line break.
    OSError
        If the file can't be written.
    """
    text = extra_model_paths_yaml(sources)
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(text, encoding='utf-8', newline='\n')


def _install_source(install: DetectedInstall) -> ModelSource:
    if install.owner == InstallOwner.STABILITY_MATRIX and install.path.parent.name == STABILITY_MATRIX_PACKAGES_FOLDER:
        return ModelSource(install.path.parent.parent / STABILITY_MATRIX_MODELS_FOLDER,
                           ModelFolderLayout.STABILITY_MATRIX)
    layout = ModelFolderLayout.COMFYUI if install.kind == BackendKind.COMFYUI else ModelFolderLayout.WEBUI
    return ModelSource(install.entry_point.parent / 'models', layout)


def model_sources(result: DetectionResult) -> list[ModelSource]:
    """Return the models folder of each install in `result` whose folder exists, in detection order.

    A Stability Matrix install contributes its library's shared `Models/` folder, which its packages link or point
    to, once per library. Other installs contribute their own `models/` folder. Installs owned by
    `InstallOwner.CALLER` are left out, so pass the managed install to `detect` as `own_install` to keep it from
    listing its own folders twice. A folder reached through several installs is listed once.

    Parameters
    ----------
    result: DetectionResult
        What `detect` found.

    Returns
    -------
    list[ModelSource]
        A source for each existing models folder.
    """
    sources: list[ModelSource] = []
    seen: set[Path] = set()
    for install in result.installs:
        if install.owner == InstallOwner.CALLER:
            continue
        source = _install_source(install)
        folder = Path(source.path)
        if not folder.is_dir():
            continue
        try:
            resolved = folder.resolve()
        except OSError:
            resolved = folder.absolute()
        if resolved not in seen:
            seen.add(resolved)
            sources.append(source)
    return sources


def has_checkpoints(backend: Backend) -> bool:
    """Whether `backend` lists at least one checkpoint, such as after starting a ComfyUI with extra model folders.

    Raises
    ------
    SDBackendError
        If the checkpoint list can't be read.
    """
    return len(backend.list_checkpoints()) > 0
