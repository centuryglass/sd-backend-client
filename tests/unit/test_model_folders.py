"""Extra model paths files for a managed ComfyUI: their text, the sources detection gives, the launch arguments that
pass them, and the checkpoint check, all offline."""
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath

import pytest

from sd_backend_client import BackendKind, ComfyUiWebservice, DetectedInstall, DetectionResult, InstallOwner, \
    ManagedComfyUI, ModelFolderLayout, ModelSource, has_checkpoints, model_sources, write_extra_model_paths
from sd_backend_client.discovery.backend_detector import parse_extra_model_paths
from sd_backend_client.launch.model_folders import LAYOUT_FOLDERS, extra_model_paths_yaml

from .fake_session import FakeSession

CHECKPOINT_FOLDERS = {
    ModelFolderLayout.WEBUI: ['Stable-diffusion'],
    ModelFolderLayout.COMFYUI: ['checkpoints', 'unet', 'diffusion_models'],
    ModelFolderLayout.STABILITY_MATRIX: ['StableDiffusion', 'DiffusionModels'],
}


def _read_back(text: str) -> list[Path]:
    """The checkpoint folders the detector's parser reads from `text`."""
    folders = parse_extra_model_paths(text, Path())
    assert folders is not None
    return folders


def _as_path(path: PurePath) -> Path:
    """`path` as the detector's parser reads it on this platform."""
    return Path(str(path))


@pytest.mark.parametrize('layout', list(ModelFolderLayout))
def test_each_layout_reads_back(layout: ModelFolderLayout):
    """Each layout's checkpoint folders are under the source path, and the detector's parser reads them back."""
    source = ModelSource(PurePosixPath('/sd/models'), layout)
    assert _read_back(extra_model_paths_yaml([source])) == \
        [_as_path(source.path / folder) for folder in CHECKPOINT_FOLDERS[layout]]


@pytest.mark.parametrize('path', [PureWindowsPath(r'C:\Users\Jo Smith\stable-diffusion-webui\models'),
                                  PurePosixPath('/home/jo/My Models/sd-1.5'),
                                  PureWindowsPath(r"D:\it's\models")])
def test_paths_are_written_verbatim(path: PureWindowsPath | PurePosixPath):
    """Windows paths, spaces and quotes survive with no escaping, in the source path's own separators."""
    text = extra_model_paths_yaml([ModelSource(path, ModelFolderLayout.WEBUI)])
    assert _read_back(text) == [_as_path(path / 'Stable-diffusion')]
    assert f'    {path / "Lora"}\n    {path / "LyCORIS"}\n' in text


def test_webui_embeddings_are_beside_the_models_folder():
    """A WebUI keeps its embeddings in the install folder, beside `models/`."""
    text = extra_model_paths_yaml([ModelSource(PureWindowsPath(r'C:\webui\models'), ModelFolderLayout.WEBUI)])
    assert '  embeddings: |-\n    C:\\webui\\embeddings\n' in text


def test_sections_and_shape():
    """Each source is one top-level section of literal blocks, named after its layout and position."""
    sources = [ModelSource(PurePosixPath('/a/models'), ModelFolderLayout.WEBUI),
               ModelSource(PurePosixPath('/b/Models'), ModelFolderLayout.STABILITY_MATRIX)]
    text = extra_model_paths_yaml(sources)
    sections = [line for line in text.splitlines() if line and not line.startswith((' ', '#'))]
    assert sections == ['webui_1:', 'stability_matrix_2:']
    keys = [line.strip() for line in text.splitlines() if line.startswith('  ') and not line.startswith('    ')]
    assert keys == [f'{key}: |-' for layout in (ModelFolderLayout.WEBUI, ModelFolderLayout.STABILITY_MATRIX)
                    for key in LAYOUT_FOLDERS[layout]]
    assert 'base_path' not in text
    assert text.endswith('\n') and '\r' not in text


def test_no_sources_writes_only_the_header():
    """An empty source list gives a file with no sections."""
    assert _read_back(extra_model_paths_yaml([])) == []


@pytest.mark.parametrize('path', [PurePosixPath('models'), PurePosixPath('/sd/line\nbreak')])
def test_invalid_paths_are_refused(path: PurePosixPath):
    """A relative path, or one with a line break, can't be written as an absolute literal block line."""
    with pytest.raises(ValueError):
        extra_model_paths_yaml([ModelSource(path, ModelFolderLayout.COMFYUI)])


def test_write_creates_the_file(tmp_path: Path):
    """The file is written as UTF-8 with `\\n` line breaks, creating missing folders and replacing an old file."""
    config = tmp_path / 'app' / 'paths.yaml'
    write_extra_model_paths(config, [ModelSource(tmp_path / 'ä models', ModelFolderLayout.COMFYUI)])
    write_extra_model_paths(config, [ModelSource(tmp_path / 'models', ModelFolderLayout.COMFYUI)])
    text = config.read_bytes().decode('utf-8')
    assert text == extra_model_paths_yaml([ModelSource(tmp_path / 'models', ModelFolderLayout.COMFYUI)])


# Sources from detection:


def _install(kind: BackendKind, owner: InstallOwner, path: Path) -> DetectedInstall:
    entry_point = path / ('main.py' if kind == BackendKind.COMFYUI else 'launch.py')
    return DetectedInstall(kind=kind, owner=owner, path=path, entry_point=entry_point)


def test_sources_from_detection(tmp_path: Path):
    """Each install gives its models folder, Stability Matrix gives its shared folder once, and the caller's own
    install and missing folders are left out."""
    webui = tmp_path / 'forge'
    comfyui = tmp_path / 'ComfyUI'
    portable = tmp_path / 'ComfyUI_windows_portable'
    library = tmp_path / 'StabilityMatrix' / 'Data'
    own = tmp_path / 'own'
    for folder in (webui / 'models', comfyui / 'models', portable / 'ComfyUI' / 'models', library / 'Models',
                   own / 'models'):
        folder.mkdir(parents=True)
    portable_install = DetectedInstall(kind=BackendKind.COMFYUI, owner=InstallOwner.NONE, path=portable,
                                       entry_point=portable / 'ComfyUI' / 'main.py')
    result = DetectionResult(installs=[
        _install(BackendKind.COMFYUI, InstallOwner.CALLER, own),
        _install(BackendKind.COMFYUI, InstallOwner.STABILITY_MATRIX, library / 'Packages' / 'ComfyUI'),
        _install(BackendKind.WEBUI, InstallOwner.STABILITY_MATRIX, library / 'Packages' / 'Forge'),
        _install(BackendKind.WEBUI, InstallOwner.NONE, webui),
        _install(BackendKind.COMFYUI, InstallOwner.NONE, comfyui),
        portable_install,
        _install(BackendKind.WEBUI, InstallOwner.NONE, tmp_path / 'missing'),
    ])
    assert model_sources(result) == [
        ModelSource(library / 'Models', ModelFolderLayout.STABILITY_MATRIX),
        ModelSource(webui / 'models', ModelFolderLayout.WEBUI),
        ModelSource(comfyui / 'models', ModelFolderLayout.COMFYUI),
        ModelSource(portable / 'ComfyUI' / 'models', ModelFolderLayout.COMFYUI),
    ]


def test_stability_matrix_install_outside_a_library(tmp_path: Path):
    """A Stability Matrix install not in a `Packages/` folder gives its own models folder."""
    install = tmp_path / 'elsewhere' / 'ComfyUI'
    (install / 'models').mkdir(parents=True)
    result = DetectionResult(installs=[_install(BackendKind.COMFYUI, InstallOwner.STABILITY_MATRIX, install)])
    assert model_sources(result) == [ModelSource(install / 'models', ModelFolderLayout.COMFYUI)]


def test_linked_folders_are_listed_once(tmp_path: Path):
    """Two installs whose models folders are the same real folder give one source."""
    first = tmp_path / 'first'
    (first / 'models').mkdir(parents=True)
    second = tmp_path / 'second'
    second.mkdir()
    try:
        (second / 'models').symlink_to(first / 'models', target_is_directory=True)
    except OSError:
        pytest.skip('Creating symlinks needs a privilege this account lacks')
    result = DetectionResult(installs=[_install(BackendKind.WEBUI, InstallOwner.NONE, first),
                                       _install(BackendKind.WEBUI, InstallOwner.NONE, second)])
    assert model_sources(result) == [ModelSource(first / 'models', ModelFolderLayout.WEBUI)]


# Launching with the file:


def test_launch_command_passes_each_config():
    """Each config file is passed with its own flag, before the server arguments, keeping the install's arguments."""
    managed = ManagedComfyUI(['/py', '/sd/main.py', '--extra-model-paths-config', 'theirs.yaml'], '/sd', 8189,
                             extra_model_paths_configs=[Path('/app/a.yaml'), '/app/b c.yaml'])
    assert managed.command == ['/py', '/sd/main.py', '--extra-model-paths-config', 'theirs.yaml',
                               '--extra-model-paths-config', str(Path('/app/a.yaml')),
                               '--extra-model-paths-config', '/app/b c.yaml',
                               '--listen', '127.0.0.1', '--port', '8189']


def test_launch_command_without_configs():
    """With no config files, no flag is added."""
    managed = ManagedComfyUI(['/py', '/sd/main.py'], '/sd', 8189)
    assert '--extra-model-paths-config' not in managed.command


# Checking the result:


@pytest.mark.parametrize('checkpoints, expected', [([], False), (['sd15.safetensors'], True)])
def test_has_checkpoints(checkpoints: list[str], expected: bool):
    """The check reads ComfyUI's checkpoint list."""
    service = ComfyUiWebservice('http://127.0.0.1:8189', live_progress=False)
    session = FakeSession({('GET', '/models/checkpoints'): checkpoints})
    service._session = session  # type: ignore[assignment]  # pylint: disable=protected-access  # offline session
    assert has_checkpoints(service) is expected
    assert len(session.of('GET', '/models/checkpoints')) == 1
