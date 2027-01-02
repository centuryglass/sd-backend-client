"""Offline tests for the descriptions ControlNet discovery attaches to control types, preprocessors and models.

The recorded-fixture tests replay `fixtures/recorded/` server responses (see `recorded_replay`) through the public
discovery methods, so every name a real server listed is checked on every recorded backend.
"""
from typing import Any

import pytest

from sd_backend_client.api.a1111_webservice import A1111Webservice
from sd_backend_client.api.comfyui.comfyui_types import NodeInfoResponse
from sd_backend_client.api.comfyui.controlnet_comfyui_utils import get_all_preprocessors as comfy_preprocessors
from sd_backend_client.api.comfyui_webservice import ComfyUiWebservice
from sd_backend_client.api.shared_data.backend_options import BackendKind
from sd_backend_client.api.shared_data.controlnet.controlnet_descriptions import describe_control_type, \
    describe_model, describe_preprocessor, describe_preprocessor_parameters
from sd_backend_client.api.shared_data.controlnet.controlnet_model import ControlNetModel
from sd_backend_client.api.shared_data.parameter_def import ParameterDef
from sd_backend_client.api.webservice import WebService
from sd_backend_client.api.webui.controlnet_webui_constants import CONTROL_MODE_LABEL, CONTROL_MODE_PARAM_KEY, \
    RESIZE_MODE_LABEL, RESIZE_MODE_PARAM_KEY
from sd_backend_client.api.webui.controlnet_webui_utils import get_all_preprocessors as webui_preprocessors
from sd_backend_client.reference.controlnet_reference import controlnet_reference, find_control_type, \
    find_preprocessor, reference_backends

from .recorded_replay import recordings, replay
from .test_controlnet_data import NOT_PREPROCESSORS

ALL_RECORDINGS = recordings('webui') + recordings('comfyui')


def _service(recording: dict[str, Any]) -> WebService:
    service: WebService
    if recording['meta']['backend'] == 'comfyui':
        service = ComfyUiWebservice('http://127.0.0.1:8188')
    else:
        service = A1111Webservice('http://127.0.0.1:7860')
    return replay(service, recording)


def _node(name: str, display_name: str | None = None, description: str | None = None,
          category: str = 'ControlNet Preprocessors/Line Extractors',
          inputs: dict[str, list[Any]] | None = None) -> NodeInfoResponse:
    """A preprocessor node in /object_info form, with an image input followed by `inputs`."""
    required = {'image': ['IMAGE'], **(inputs or {})}
    return NodeInfoResponse.model_validate({
        'input': {'required': required}, 'input_order': {'required': list(required)}, 'output': ['IMAGE'],
        'output_is_list': [False], 'output_name': ['IMAGE'], 'name': name, 'display_name': display_name,
        'description': description, 'python_module': 'custom_nodes.comfyui_controlnet_aux', 'category': category,
        'output_node': False})


# Every name in the recorded fixtures

@pytest.mark.parametrize('recording', ALL_RECORDINGS)
def test_recorded_preprocessors_have_descriptions(recording):
    """Every recorded preprocessor has a description, apart from the helpers in NOT_PREPROCESSORS."""
    preprocessors = _service(recording).get_controlnet_preprocessors()  # type: ignore[attr-defined]
    assert preprocessors
    missing = [preprocessor.name for preprocessor in preprocessors
               if not preprocessor.description and preprocessor.name not in NOT_PREPROCESSORS]
    assert missing == []


@pytest.mark.parametrize('recording', ALL_RECORDINGS)
def test_recorded_control_types_have_descriptions(recording):
    """Every control type discovery returns carries a description, non-empty for all but `All`."""
    control_types = _service(recording).get_controlnet_type_categories()  # type: ignore[attr-defined]
    assert control_types
    assert all('description' in type_def for type_def in control_types.values())
    missing = [name for name, type_def in control_types.items() if name != 'All' and not type_def['description']]
    assert missing == []


@pytest.mark.parametrize('recording', ALL_RECORDINGS)
def test_recorded_models_have_descriptions(recording):
    """Every recorded model has a description, from its record or, for a shared file name, its control type."""
    models = _service(recording).list_controlnet_models()  # type: ignore[attr-defined]
    assert models
    assert [model.full_model_name for model in models if not model.description] == []


# ComfyUI display names and server descriptions

@pytest.mark.parametrize('recording', recordings('comfyui'))
def test_comfyui_display_name_stays_out_of_description(recording):
    """On ComfyUI, the node display name goes in `display_name`, and the description doesn't start with it."""
    by_name = {preprocessor.name: preprocessor
               for preprocessor in _service(recording).get_controlnet_preprocessors()}  # type: ignore[attr-defined]
    canny = by_name['CannyEdgePreprocessor']
    assert canny.display_name == 'Canny Edge'
    for preprocessor in by_name.values():
        assert preprocessor.display_name
        assert not preprocessor.description.startswith(preprocessor.display_name)


def test_comfyui_server_description_follows_the_record_text():
    """A description the server gives the node is appended after a blank line, and stands alone without a record."""
    nodes = {'CannyEdgePreprocessor': _node('CannyEdgePreprocessor', 'Canny Edge Preprocessor', 'Server text.'),
             'MysteryPreprocessor': _node('MysteryPreprocessor', description='Only server text.',
                                          category='ControlNet Preprocessors/Others')}
    by_name = {preprocessor.name: preprocessor for preprocessor in comfy_preprocessors(nodes)}
    canny = by_name['CannyEdgePreprocessor']
    assert canny.display_name == 'Canny Edge '
    assert canny.description == f'{find_preprocessor("canny").summary}\n\nServer text.'  # type: ignore[union-attr]
    assert by_name['MysteryPreprocessor'].description == 'Only server text.'
    assert by_name['MysteryPreprocessor'].display_name == 'Mystery'


def test_webui_preprocessors_have_no_display_name():
    """WebUI module names are already labels, so `display_name` stays empty."""
    canny = webui_preprocessors(['canny'])[0]
    assert canny.display_name == ''
    assert canny.description == find_preprocessor('canny').summary  # type: ignore[union-attr]


# Setting labels and tooltips

def _setting_text(name: str, backend: str, key: str) -> tuple[str, str]:
    """(label, summary) of the setting named `key` on `backend` in the record for the preprocessor `name`."""
    record = find_preprocessor(name, BackendKind.COMFYUI if backend == 'comfyui' else BackendKind.WEBUI)
    assert record is not None
    setting = next(setting for setting in record.parameters if setting.names.get(backend) == key)
    assert setting.summary
    return setting.label, setting.summary


def test_webui_settings_get_record_text():
    """WebUI canny's settings take the record's labels and summaries; the generic unit settings keep their own."""
    by_key = {parameter.key: parameter for parameter in webui_preprocessors(['canny'])[0].parameters}
    for key in ('processor_res', 'threshold_a', 'threshold_b'):
        assert (by_key[key].display_name, by_key[key].description) == _setting_text('canny', 'webui', key)
    assert by_key[CONTROL_MODE_PARAM_KEY].display_name == CONTROL_MODE_LABEL
    assert by_key[CONTROL_MODE_PARAM_KEY].description == ''
    assert by_key[RESIZE_MODE_PARAM_KEY].display_name == RESIZE_MODE_LABEL


def test_comfyui_settings_get_record_text_before_the_server_tooltip():
    """A ComfyUI input takes its setting's label, and its summary followed by the server tooltip after a blank line."""
    nodes = {'CannyEdgePreprocessor': _node('CannyEdgePreprocessor', inputs={
        'low_threshold': ['INT', {'default': 100, 'min': 0, 'max': 255}],
        'high_threshold': ['INT', {'default': 200, 'min': 0, 'max': 255, 'tooltip': 'Server tooltip.'}],
        'unrecorded': ['INT', {'default': 1, 'tooltip': 'Only server text.'}]})}
    by_key = {parameter.key: parameter for parameter in comfy_preprocessors(nodes)[0].parameters}
    assert (by_key['low_threshold'].display_name, by_key['low_threshold'].description) \
        == _setting_text('CannyEdgePreprocessor', 'comfyui', 'low_threshold')
    label, summary = _setting_text('CannyEdgePreprocessor', 'comfyui', 'high_threshold')
    assert by_key['high_threshold'].display_name == label
    assert by_key['high_threshold'].description == f'{summary}\n\nServer tooltip.'
    assert (by_key['unrecorded'].display_name, by_key['unrecorded'].description) == ('', 'Only server text.')


def test_unrecorded_preprocessor_keeps_server_parameter_text():
    """Parameters of a preprocessor with no record come back unchanged."""
    parameters = [ParameterDef(key='threshold_a', default_value=1, display_name='Server Label')]
    assert describe_preprocessor_parameters('zzz_unknown', BackendKind.WEBUI, parameters) == parameters


def test_records_sharing_a_comfyui_node_share_setting_text():
    """Records sharing a ComfyUI node give each shared setting the same text, so the default record suits them all.

    Discovery lists a shared node once and applies its default record's settings (`describe_preprocessor_parameters`).
    """
    by_node: dict[str, list] = {}
    for record in controlnet_reference().preprocessors.values():
        for node_name in record.names.comfyui:
            by_node.setdefault(node_name, []).append(record)
    shared = {node_name: records for node_name, records in by_node.items() if len(records) > 1}
    assert shared
    for node_name, records in shared.items():
        texts: dict[str, set[tuple[str, str]]] = {}
        for record in records:
            for setting in record.parameters:
                if 'comfyui' in setting.names:
                    texts.setdefault(setting.names['comfyui'], set()).add((setting.label, setting.summary))
        assert {key: text for key, text in texts.items() if len(text) > 1} == {}, node_name


@pytest.mark.parametrize('recording', ALL_RECORDINGS)
def test_recorded_settings_get_record_labels(recording):
    """Every recorded preprocessor setting that a record names carries that setting's label and summary."""
    kind = BackendKind(recording['meta']['backend'])
    checked = 0
    for preprocessor in _service(recording).get_controlnet_preprocessors():  # type: ignore[attr-defined]
        record = find_preprocessor(preprocessor.name, kind)
        if record is None:
            continue
        backend = next(key for key in reference_backends(kind) if preprocessor.name in getattr(record.names, key))
        settings = {setting.names[backend]: setting for setting in record.parameters if backend in setting.names}
        for parameter in preprocessor.parameters:
            if parameter.key in settings:
                setting = settings[parameter.key]
                assert parameter.display_name == setting.label
                assert parameter.description.startswith(setting.summary)
                checked += 1
    assert checked


# Record text

@pytest.mark.parametrize('webui_name, comfyui_name', [('canny', 'CannyEdgePreprocessor'),
                                                      ('depth_midas', 'MiDaS-DepthMapPreprocessor')])
def test_preprocessor_description_is_its_record_summary(webui_name, comfyui_name):
    """A preprocessor's WebUI and ComfyUI names both get its record's summary."""
    summary = find_preprocessor(webui_name, BackendKind.WEBUI).summary  # type: ignore[union-attr]
    assert summary
    assert describe_preprocessor(webui_name, BackendKind.WEBUI) == summary
    assert describe_preprocessor(comfyui_name, BackendKind.COMFYUI) == summary


def test_shared_comfyui_node_gets_its_default_record():
    """A node covering several records gets the summary of the one for its default settings."""
    lineart = find_preprocessor('lineart_realistic', BackendKind.WEBUI)
    assert lineart is not None and lineart.summary
    assert describe_preprocessor('LineArtPreprocessor', BackendKind.COMFYUI) == lineart.summary


def test_forge_only_names_are_found():
    """A WebUI name only the Forge family uses is found on the WebUI backend kind."""
    record = find_preprocessor('inpaint_noobai', BackendKind.WEBUI)
    assert record is not None and not record.names.webui
    assert describe_preprocessor('inpaint_noobai', BackendKind.WEBUI) == record.summary


def test_control_type_description_is_its_record_summary():
    """A control type gets its record's summary, and `All`, which has no record, gets ''."""
    assert describe_control_type('Depth') == find_control_type('Depth').summary  # type: ignore[union-attr]
    assert describe_control_type('All') == ''


# Fallbacks

def test_unknown_preprocessor_falls_back_to_its_control_type():
    """An unrecorded name that matches a control type pattern gets that type's text; one matching nothing gets ''."""
    assert describe_preprocessor('depth_newmodel', BackendKind.WEBUI) == describe_control_type('Depth')
    assert describe_preprocessor('zzz_unknown', BackendKind.WEBUI) == ''


def test_unknown_comfyui_node_falls_back_to_its_category():
    """An unrecorded ComfyUI node whose name matches nothing is matched by its category."""
    depth_category = 'ControlNet Preprocessors/Normal and Depth Estimators'
    assert describe_preprocessor('NewNode', BackendKind.COMFYUI, depth_category) == describe_control_type('Depth')
    assert describe_preprocessor('NewNode', BackendKind.COMFYUI, 'ControlNet Preprocessors/Others') == ''


def test_unknown_model_falls_back_to_its_control_type():
    """An unrecorded model name gets the text of the control type its name matches, or ''."""
    assert describe_model('my_custom_depth_v9.safetensors') == describe_control_type('Depth')
    assert ControlNetModel('my_custom_depth_v9.safetensors').description == describe_control_type('Depth')
    assert ControlNetModel('zzz_unknown.safetensors').description == ''
