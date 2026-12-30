"""Read-only metadata integration tests against a live ComfyUI backend.

Fast and non-destructive: they query the server for its capabilities, models, and node
graph, exercising the ``get_*`` accessors on :class:`ComfyUiWebservice`. ComfyUI has no
authentication, so there is no login/credentials story to test here.
"""
import pytest

from sd_backend_client.api.comfyui.nodes.controlnet.set_union_controlnet_type_node import (
    SetUnionControlNetTypeNode, UNION_TYPE_NAMES,
)
from sd_backend_client.api.comfyui_webservice import ComfyEndpoints, ComfyModelType
from sd_backend_client.api.shared_data.controlnet.controlnet_preprocessor import PreprocessorParams

pytestmark = pytest.mark.integration


def test_system_stats(comfy_service):
    stats = comfy_service.get_system_stats()
    assert stats.system is not None
    assert stats.devices is not None
    assert isinstance(stats.devices, list) and len(stats.devices) > 0


def test_get_model_types(comfy_service):
    model_types = comfy_service.get_model_types()
    assert isinstance(model_types, list) and len(model_types) > 0
    # The checkpoints folder is always part of a working install.
    assert ComfyModelType.CHECKPOINT.value in model_types


def test_get_sd_checkpoints(comfy_service):
    checkpoints = comfy_service.get_sd_checkpoints()
    assert isinstance(checkpoints, list) and len(checkpoints) > 0, 'no checkpoints installed'
    assert all(isinstance(name, str) for name in checkpoints)


def test_get_vae_models(comfy_service):
    assert isinstance(comfy_service.get_vae_models(), list)


def test_get_lora_models(comfy_service):
    assert isinstance(comfy_service.get_lora_models(), list)


def test_get_controlnet_models(comfy_service):
    assert isinstance(comfy_service.get_controlnet_models(), list)


def test_get_hypernetwork_models(comfy_service):
    assert isinstance(comfy_service.get_hypernetwork_models(), list)


def test_get_upscale_models(comfy_service):
    assert isinstance(comfy_service.get_models(ComfyModelType.UPSCALING), list)


def test_get_embeddings(comfy_service):
    assert isinstance(comfy_service.get_embeddings(), list)


def test_get_extensions(comfy_service):
    extensions = comfy_service.get_extensions()
    assert isinstance(extensions, list)


def test_get_sampler_names(comfy_service):
    samplers = comfy_service.get_sampler_names()
    assert isinstance(samplers, list) and len(samplers) > 0
    # "euler" is a core ComfyUI sampler present on every build.
    assert 'euler' in samplers


def test_get_scheduler_names(comfy_service):
    schedulers = comfy_service.get_scheduler_names()
    assert isinstance(schedulers, list) and len(schedulers) > 0
    assert 'normal' in schedulers or 'karras' in schedulers


def test_is_node_available(comfy_service):
    # KSampler is a core node; a made-up name should not be reported as available.
    assert comfy_service.is_node_available('KSampler') is True
    assert comfy_service.is_node_available('NotARealComfyNode_zzz') is False


def test_union_control_type_names_exist(comfy_service):
    """Every type name the workflow builder can send is an option of the server's `SetUnionControlNetType` node."""
    node_name = SetUnionControlNetTypeNode.CLASS_TYPE
    node_info = comfy_service.get(f'{ComfyEndpoints.OBJECT_INFO}/{node_name}').json()
    assert node_name in node_info, f'the server has no {node_name} node'
    type_input = node_info[node_name]['input']['required']['type']
    # The options are the first element, or under `options` in the second for a node with a V3 schema.
    options = type_input[0] if isinstance(type_input[0], list) else type_input[1]['options']
    assert set(UNION_TYPE_NAMES.values()) <= set(options)


def test_get_queue_info(comfy_service):
    queue = comfy_service.get_queue_info()
    assert queue.queue_running is not None
    assert queue.queue_pending is not None
    assert isinstance(queue.queue_running, list)
    assert isinstance(queue.queue_pending, list)


def test_preprocessor_combo_options_validate(comfy_service):
    """Every discovered preprocessor validates with its defaults, and each combo default is one of its options."""
    preprocessors = comfy_service.get_controlnet_preprocessors()
    if not preprocessors:
        pytest.skip('No ControlNet preprocessor nodes installed (e.g. comfyui_controlnet_aux).')
    combo_count = 0
    for preprocessor in preprocessors:
        PreprocessorParams(typedef=preprocessor, parameter_values={})
        for param in preprocessor.parameters:
            if param.option_list is not None:
                combo_count += 1
                assert param.default_value in param.option_list, f'{preprocessor.name}.{param.key}'
    assert combo_count > 0, 'No preprocessor parameter carries an option list.'
