"""ControlNet generation integration tests for the ComfyUI backend.

Like the A1111 suite, this catches ControlNet *silently* doing nothing: the same seed
and prompt are generated with and without a control unit, and the results must differ.
ComfyUI drives ControlNet through the cache (``CONTROLNET_ARGS_*_COMFYUI``) rather than
a request-body script, so the unit is installed via ``comfy_helpers``. All images are
saved under the output dir for visual fidelity inspection.

Opt-in (real diffusion): run with ``--run-generation`` / ``RUN_SD_GENERATION=1``.
"""
import os

import pytest
from PIL import Image

from sd_backend_client.api.shared_data.controlnet.controlnet_model import ControlNetModel
from sd_backend_client.api.shared_data.controlnet.controlnet_preprocessor import PreprocessorParams
from sd_backend_client.api.shared_data.controlnet.controlnet_unit import ControlNetUnit
from .comfy_helpers import (build_comfy_params, find_canny_model, find_canny_preprocessor,
                            pick_promax_controlnet_model, wait_for_comfy_images)
from .helpers import images_differ, make_edge_image, pick_sdxl_checkpoint, save_output, shrink

pytestmark = [pytest.mark.integration, pytest.mark.controlnet, pytest.mark.generation]

MIN_MEAN_DIFF = 2.0

UNION_SIZE = 1024
UNION_STEPS = 30
UNION_COMPARE_SIZE = 64
"""Images are shrunk to this size to compare layout and color, which the tile map holds, and not fine detail."""
MAX_TYPED_TILE_DIFF = 35.0
"""Largest mean difference from the tile map for a result that follows it. In issue #192's runs, typed results scored
   17 and 21, and untyped ones 54 and 79."""


@pytest.fixture(scope='module')
def canny(comfy_service) -> ControlNetUnit:
    """A (preprocessor, model) Canny pairing, skipping if either isn't installed."""
    preprocessor = find_canny_preprocessor(comfy_service)
    model = find_canny_model(comfy_service)
    if preprocessor is None:
        pytest.skip('No Canny preprocessor node installed (comfyui_controlnet_aux?).')
    if model is None:
        pytest.skip('No Canny ControlNet model installed.')
    return ControlNetUnit(model=ControlNetModel(model),
                          preprocessor=PreprocessorParams(typedef=preprocessor))


def test_controlnet_preprocessor_preview(comfy_service, canny, output_dir):
    """The preprocessor-preview workflow should queue and return a processed map."""
    controlnet_unit = canny
    source = make_edge_image()
    save_output(output_dir, 'comfy_controlnet_input', source)
    assert controlnet_unit.preprocessor is not None
    response = comfy_service.controlnet_preprocessor_preview(source, source, controlnet_unit.preprocessor.typedef)
    images = wait_for_comfy_images(comfy_service, response)
    assert len(images) >= 1
    preview = images[0]
    assert isinstance(preview, Image.Image)
    assert controlnet_unit.preprocessor is not None
    save_output(output_dir, f'comfy_controlnet_preview_{controlnet_unit.preprocessor.typedef.name}', preview)
    extrema = preview.convert('L').getextrema()
    assert extrema[0] != extrema[1], 'preprocessor preview is a flat image — preprocessing did nothing'


def test_controlnet_alters_output(comfy_service, comfy_checkpoint, canny, output_dir, tmp_path):
    """Same seed, with vs. without ControlNet, must produce visibly different images."""
    params = build_comfy_params(comfy_checkpoint)

    controlnet_unit = canny
    control_image = make_edge_image()
    control_path = os.path.join(tmp_path, 'comfy_control.png')
    control_image.save(control_path)
    save_output(output_dir, 'comfy_controlnet_input', control_image)

    params.init_images = [control_image]
    params.sd_model_name = comfy_checkpoint


    params.prompt = 'a photograph of a city street, detailed'
    params.seed = 42

    # Baseline: no ControlNet.
    baseline = wait_for_comfy_images(comfy_service,
                                     comfy_service.txt2img(params))[0]
    save_output(output_dir, 'comfy_controlnet_baseline_no_cn', baseline)

    # Controlled: same seed, Canny unit enabled.
    controlnet_unit.image = control_image
    params.controlnet_units = [controlnet_unit]
    controlled = wait_for_comfy_images(comfy_service,
                                       comfy_service.txt2img(params))[0]

    preprocessor = controlnet_unit.preprocessor.typedef.name
    model = controlnet_unit.model.full_model_name
    save_output(output_dir, f'comfy_controlnet_with_{preprocessor}', controlled)

    mean_diff = images_differ(baseline, controlled)
    assert mean_diff >= MIN_MEAN_DIFF, (
        f'ControlNet ({preprocessor} / {model}) appears to have silently done nothing: '
        f'mean pixel diff {mean_diff:.3f} < {MIN_MEAN_DIFF} vs. the no-ControlNet baseline. '
        f'Compare comfy_controlnet_baseline_no_cn.png and comfy_controlnet_with_{preprocessor}.png '
        f'in {output_dir}.'
    )


def test_union_promax_tile_unit_follows_its_control_image(comfy_service, output_dir):
    """A Union ProMax tile unit reproduces its control image, which it can't do unless it runs as the tile type.

    The prompt describes a different scene, so only the control image can produce the source's layout. The same tile map
    sent with no preprocessor leaves the unit untyped, which is the failure this test detects.
    """
    checkpoint = pick_sdxl_checkpoint(comfy_service.get_sd_checkpoints())
    model = pick_promax_controlnet_model(comfy_service.get_controlnet_models())
    tile = next((p for p in comfy_service.get_controlnet_preprocessors() if p.name == 'TilePreprocessor'), None)
    if checkpoint is None:
        pytest.skip('No checkpoint matching helpers.SDXL_CHECKPOINTS installed.')
    if model is None:
        pytest.skip('No Union ProMax ControlNet model installed.')
    if tile is None:
        pytest.skip('No TilePreprocessor node installed (comfyui_controlnet_aux?).')

    def generate(prompt: str, seed: int, units: list[ControlNetUnit]) -> Image.Image:
        params = build_comfy_params(checkpoint, sampler='dpmpp_2m', prompt=prompt)
        params.width = params.height = UNION_SIZE
        params.steps = UNION_STEPS
        params.cfg_scale = 6.0
        params.seed = seed
        params.controlnet_units = units
        return comfy_service.submit_txt2img(params).wait(timeout=600).images[0]

    source = generate('photo of a woman in a red coat walking a small dog down a sunny city street', 1234, [])
    preprocessor = PreprocessorParams(typedef=tile, parameter_values={'resolution': UNION_SIZE})
    tile_map = comfy_service.submit_preprocessor_preview(source, preprocessor).wait(timeout=240).images[0]

    prompt = 'photo of an old man in a yellow raincoat walking a dog down a rainy street at night'
    typed = generate(prompt, 1, [ControlNetUnit(model=ControlNetModel(model), image=source, control_strength=0.8,
                                                preprocessor=preprocessor)])
    untyped = generate(prompt, 1, [ControlNetUnit(model=ControlNetModel(model), image=tile_map, control_strength=0.8)])
    for name, image in (('source', source), ('tile_map', tile_map), ('typed', typed), ('untyped', untyped)):
        save_output(output_dir, f'comfy_union_tile_{name}', image)

    small_map = shrink(tile_map, UNION_COMPARE_SIZE)
    typed_diff = images_differ(small_map, shrink(typed, UNION_COMPARE_SIZE))
    untyped_diff = images_differ(small_map, shrink(untyped, UNION_COMPARE_SIZE))
    assert typed_diff <= MAX_TYPED_TILE_DIFF, \
        f'the tile unit did not follow its control image (diff {typed_diff:.1f}, untyped {untyped_diff:.1f})'
    assert typed_diff < untyped_diff, \
        f'setting the tile type did not help (typed diff {typed_diff:.1f}, untyped {untyped_diff:.1f})'
