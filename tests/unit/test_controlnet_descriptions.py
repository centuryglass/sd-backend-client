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
from sd_backend_client.api.shared_data.controlnet.controlnet_descriptions import describe_control_type, \
    describe_model, describe_preprocessor
from sd_backend_client.api.shared_data.controlnet.controlnet_model import ControlNetModel
from sd_backend_client.api.webservice import WebService
from sd_backend_client.api.webui.controlnet_webui_utils import get_all_preprocessors as webui_preprocessors
from sd_backend_client.reference.controlnet_reference import find_control_type, find_preprocessor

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
          category: str = 'ControlNet Preprocessors/Line Extractors') -> NodeInfoResponse:
    """A preprocessor node in /object_info form, with only an image input."""
    return NodeInfoResponse.model_validate({
        'input': {'required': {'image': ['IMAGE']}}, 'input_order': {'required': ['image']}, 'output': ['IMAGE'],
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


# Record text

@pytest.mark.parametrize('webui_name, comfyui_name', [('canny', 'CannyEdgePreprocessor'),
                                                      ('depth_midas', 'MiDaS-DepthMapPreprocessor')])
def test_preprocessor_description_is_its_record_summary(webui_name, comfyui_name):
    """A preprocessor's WebUI and ComfyUI names both get its record's summary."""
    summary = find_preprocessor(webui_name, 'webui').summary  # type: ignore[union-attr]
    assert summary
    assert describe_preprocessor(webui_name, ('webui', 'forge')) == summary
    assert describe_preprocessor(comfyui_name, ('comfyui',)) == summary


def test_shared_comfyui_node_gets_its_default_record():
    """A node covering several records gets the summary of the one for its default settings."""
    lineart = find_preprocessor('lineart_realistic', 'webui')
    assert lineart is not None and lineart.summary
    assert describe_preprocessor('LineArtPreprocessor', ('comfyui',)) == lineart.summary


def test_forge_only_names_are_found():
    """A WebUI name only the Forge family uses is found by searching `forge` after `webui`."""
    record = find_preprocessor('inpaint_noobai', 'forge')
    assert record is not None and find_preprocessor('inpaint_noobai', 'webui') is None
    assert describe_preprocessor('inpaint_noobai', ('webui', 'forge')) == record.summary


def test_control_type_description_is_its_record_summary():
    """A control type gets its record's summary, and `All`, which has no record, gets ''."""
    assert describe_control_type('Depth') == find_control_type('Depth').summary  # type: ignore[union-attr]
    assert describe_control_type('All') == ''


# Fallbacks

def test_unknown_preprocessor_falls_back_to_its_control_type():
    """An unrecorded name that matches a control type pattern gets that type's text; one matching nothing gets ''."""
    assert describe_preprocessor('depth_newmodel', ('webui', 'forge')) == describe_control_type('Depth')
    assert describe_preprocessor('zzz_unknown', ('webui', 'forge')) == ''


def test_unknown_comfyui_node_falls_back_to_its_category():
    """An unrecorded ComfyUI node whose name matches nothing is matched by its category."""
    assert describe_preprocessor('NewNode', ('comfyui',), 'ControlNet Preprocessors/Normal and Depth Estimators') \
        == describe_control_type('Depth')
    assert describe_preprocessor('NewNode', ('comfyui',), 'ControlNet Preprocessors/Others') == ''


def test_unknown_model_falls_back_to_its_control_type():
    """An unrecorded model name gets the text of the control type its name matches, or ''."""
    assert describe_model('my_custom_depth_v9.safetensors') == describe_control_type('Depth')
    assert ControlNetModel('my_custom_depth_v9.safetensors').description == describe_control_type('Depth')
    assert ControlNetModel('zzz_unknown.safetensors').description == ''
