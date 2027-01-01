"""The public ControlNet reference lookups resolve every name the recorded servers use, and match hashes and switches.

`test_controlnet_data.py` checks the data itself; this file checks the API a client calls with names from discovery.
"""
import json
import subprocess
import sys
from dataclasses import FrozenInstanceError

import pytest
from pydantic import ValidationError

from sd_backend_client import BackendKind, ControlNetReference, controlnet_reference, find_control_type, \
    find_controlnet_model, find_preprocessor
from sd_backend_client.reference.controlnet_reference import ReferenceDataError, data_dir, load_records

from .recorded_replay import RECORDED_DIR
from .test_controlnet_data import NOT_PREPROCESSORS, UNCLAIMED_MODEL_FILES, WEBUI_MODEL_NAME, WEIGHT_EXTENSION

# Control type names the WebUI extensions list that aren't control types: "All" shows every preprocessor and model.
NOT_CONTROL_TYPES = {'All'}


def _recordings() -> dict[str, dict]:
    return {path.stem: json.loads(path.read_text(encoding='utf-8'))['responses']
            for path in sorted(RECORDED_DIR.glob('*.json'))}


def _recorded_control_types() -> list[str]:
    return sorted({name for responses in _recordings().values()
                   for name in responses.get('/controlnet/control_types', {}).get('control_types', {})})


def _recorded_preprocessors() -> list[tuple[str, str]]:
    """(backend, name) for every preprocessor the recorded servers list."""
    names = set()
    for label, responses in _recordings().items():
        if '/controlnet/module_list' in responses:
            module_list = responses['/controlnet/module_list']
            modules = module_list.get('module_list') or list(module_list.get('module_detail', {}))
            names.update(('webui' if label == 'a1111' else 'forge', name) for name in modules)
        if '/object_info' in responses:
            names.update(('comfyui', name) for name, node in responses['/object_info'].items()
                         if 'ControlNet Preprocessors' in node['category'])
    return sorted(names)


def _recorded_models() -> list[str]:
    """Every ControlNet model name the recorded servers list, as listed, apart from UNCLAIMED_MODEL_FILES."""
    names = set()
    for responses in _recordings().values():
        names.update(responses.get('/controlnet/model_list', {}).get('model_list', []))
        names.update(responses.get('/models/controlnet', []))
    return sorted(name for name in names - {'None'}
                  if WEIGHT_EXTENSION.sub('', _stem(name)) not in UNCLAIMED_MODEL_FILES)


def _stem(name: str) -> str:
    match = WEBUI_MODEL_NAME.match(name)
    assert match is not None
    return match['stem']


@pytest.mark.parametrize('name', [name for name in _recorded_control_types() if name not in NOT_CONTROL_TYPES])
def test_recorded_control_types_resolve(name):
    """Every control type a recorded WebUI server lists has a record."""
    assert find_control_type(name) is not None


def test_control_type_lookup_ignores_case_and_takes_ids():
    """A control type is found by id, label or backend name, in any case."""
    canny = controlnet_reference().control_types['canny']
    assert find_control_type('canny') is canny
    assert find_control_type('CANNY') is canny
    assert find_control_type('Not a control type') is None


@pytest.mark.parametrize('backend, name', [(backend, name) for backend, name in _recorded_preprocessors()
                                           if name not in NOT_PREPROCESSORS])
def test_recorded_preprocessors_resolve(backend, name):
    """Every preprocessor a recorded server lists has a record, with and without naming the backend."""
    record = find_preprocessor(name, BackendKind.COMFYUI if backend == 'comfyui' else BackendKind.WEBUI)
    assert record is not None
    assert name in getattr(record.names, backend)
    assert find_preprocessor(name) is not None


def test_preprocessor_names_are_case_sensitive_and_backend_scoped():
    """ComfyUI's `Canny` node and WebUI's `canny` module are looked up on their own backends."""
    assert find_preprocessor('canny', BackendKind.WEBUI).id == 'canny'
    assert find_preprocessor('canny', BackendKind.COMFYUI) is None
    assert find_preprocessor('Canny', BackendKind.COMFYUI) is not None
    assert find_preprocessor('no_such_preprocessor') is None


@pytest.mark.parametrize('backend', ['webui', 'forge', 'comfyui', ''])
def test_preprocessor_lookup_rejects_a_backend_string(backend):
    """A backend that isn't a `BackendKind` raises a `ValueError` that says what to pass."""
    with pytest.raises(ValueError, match='must be a BackendKind'):
        find_preprocessor('canny', backend)


@pytest.mark.parametrize('parameters, expected', [
    (None, 'lineart_realistic'),
    ({'coarse': 'disable'}, 'lineart_realistic'),
    ({'coarse': 'enable', 'resolution': 512}, 'lineart_coarse'),
])
def test_shared_comfyui_node_is_split_by_parameters(parameters, expected):
    """`LineArtPreprocessor`'s `coarse` switch picks between two records; without it, the default record wins."""
    assert find_preprocessor('LineArtPreprocessor', BackendKind.COMFYUI, parameters).id == expected


def test_most_specific_parameter_match_wins():
    """With every OpenPose switch given, the record whose `name_parameters` all match is chosen."""
    switches = {'detect_body': 'enable', 'detect_face': 'disable', 'detect_hand': 'enable'}
    assert find_preprocessor('OpenposePreprocessor', BackendKind.COMFYUI, switches).id == 'openpose_hand'
    assert find_preprocessor('OpenposePreprocessor', BackendKind.COMFYUI).id == 'openpose_full'


@pytest.mark.parametrize('name', _recorded_models())
def test_recorded_models_resolve(name):
    """Every model a recorded server lists has a record, apart from UNCLAIMED_MODEL_FILES."""
    assert find_controlnet_model(name) is not None


def test_model_lookup_ignores_folder_extension_and_case():
    """ComfyUI-style folder paths, Windows separators, extensions and case don't affect a match."""
    canny = controlnet_reference().models['control_v11p_sd15_canny']
    for name in ('control_v11p_sd15_canny', 'control_v11p_sd15_canny.pth', 'SD1.5/control_v11p_sd15_canny.pth',
                 'sd15\\Control_V11P_SD15_Canny.PTH', 'control_v11p_sd15_canny [d14c016b]'):
        assert find_controlnet_model(name) is canny, name


def test_webui_hash_finds_a_renamed_file():
    """A name matching no file still resolves through its WebUI hash."""
    assert find_controlnet_model('my renamed canny [d14c016b]').id == 'control_v11p_sd15_canny'


def test_webui_hash_picks_among_shared_file_names():
    """Diffusers' shared file name is ambiguous on its own, and the hash picks the record."""
    shared = 'diffusion_pytorch_model'
    assert find_controlnet_model(f'{shared}.safetensors') is None
    reference = controlnet_reference()
    model_id, webui_hash = next((model_id, model_file.webui_hash)
                                for model_id, model in reference.models.items() for model_file in model.files
                                if model_file.filename == f'{shared}.safetensors' and model_file.webui_hash)
    assert find_controlnet_model(f'{shared} [{webui_hash}]').id == model_id


def test_unrecorded_hash_falls_back_to_the_name():
    """A hash no file records doesn't stop a unique name from matching."""
    assert find_controlnet_model('control_v11p_sd15_canny [00000000]').id == 'control_v11p_sd15_canny'


def test_hash_shared_by_several_records_needs_the_name():
    """ControlNet 1.0's files share one WebUI hash, so the hash alone matches nothing and the name decides."""
    reference = controlnet_reference()
    shared = [model_id for model_id, model in reference.models.items()
              if any(model_file.webui_hash == 'fef5e48e' for model_file in model.files)]
    assert len(shared) > 1
    assert find_controlnet_model('renamed [fef5e48e]') is None
    assert find_controlnet_model('control_sd15_canny [fef5e48e]').id == 'control_sd15_canny'


def test_unknown_model_is_none():
    """A name and hash nothing records returns None."""
    assert find_controlnet_model('my_own_controlnet [12345678]') is None


def test_reference_is_shared_and_read_only():
    """Every call returns one instance, whose mappings and records can't be changed."""
    reference = controlnet_reference()
    assert reference is controlnet_reference()
    with pytest.raises(TypeError):
        reference.models['x'] = reference.models['control_v11p_sd15_canny']  # type: ignore[index]
    with pytest.raises(FrozenInstanceError):
        reference.models = {}  # type: ignore[misc]
    with pytest.raises(ValidationError):
        reference.control_types['canny'].label = 'Changed'  # type: ignore[misc]


def test_records_link_by_id():
    """Ids a record lists name records in the reference."""
    reference = controlnet_reference()
    canny = reference.preprocessors['canny']
    assert all(model_id in reference.models for model_id in canny.models)
    assert all(source_id in reference.sources for source_id in canny.sources)


def test_bundled_data_is_package_data():
    """The records load through importlib.resources, from wherever the package is installed."""
    directory = data_dir()
    for kind in ('control_types', 'preprocessors', 'models'):
        assert any(entry.name.endswith('.toml') for entry in directory.joinpath(kind).iterdir()), kind
    assert directory.joinpath('sources.toml').is_file()


def test_import_loads_nothing():
    """Importing the package doesn't read the reference data; the first lookup does."""
    code = ('import sd_backend_client\n'
            'from sd_backend_client.reference.controlnet_reference import controlnet_reference\n'
            'assert controlnet_reference.cache_info().currsize == 0\n'
            'sd_backend_client.find_control_type("canny")\n'
            'assert controlnet_reference.cache_info().currsize == 1\n')
    subprocess.run([sys.executable, '-c', code], check=True)


def _write_records(root, files: dict[str, str]):
    for kind in ('control_types', 'preprocessors', 'models'):
        (root / kind).mkdir()
    for path, text in files.items():
        (root / path).write_text(text, encoding='utf-8')
    return root


def test_load_errors_list_every_failing_file(tmp_path):
    """A bad file, a misspelled key and a file named for another id are all reported together."""
    _write_records(tmp_path, {
        'sources.toml': 'not toml = = 1',
        'control_types/good.toml': 'id = "good"\nlabel = "Good"\n',
        'control_types/renamed.toml': 'id = "other"\nlabel = "Other"\n',
        'preprocessors/typo.toml': 'id = "typo"\nlabel = "Typo"\ncontrl_types = []\n',
    })
    with pytest.raises(ReferenceDataError) as raised:
        load_records(tmp_path)
    message = str(raised.value)
    for expected in ('sources.toml', 'control_types/renamed.toml', 'preprocessors/typo.toml'):
        assert expected in message
    assert 'good.toml' not in message


def test_load_reads_a_record_directory(tmp_path):
    """A valid directory loads into read-only mappings by id."""
    _write_records(tmp_path, {
        'sources.toml': '[doc]\ntitle = "Doc"\nkind = "official_docs"\naccessed = "2026-12-01"\n',
        'control_types/good.toml': 'id = "good"\nlabel = "Good"\nsources = ["doc"]\n',
    })
    reference = load_records(tmp_path)
    assert isinstance(reference, ControlNetReference)
    assert reference.control_types['good'].sources == ('doc',)
    assert reference.sources['doc'].title == 'Doc'
    assert not reference.models
