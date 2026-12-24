"""Generation integration tests: real diffusion round-trips.

These actually run the model, so they are slow and require a checkpoint to be loaded
on the server. They are opt-in — run with ``--run-generation`` or
``RUN_SD_GENERATION=1`` (see ``conftest.py``). Everything is kept small (tiny canvas,
a handful of steps) so a round-trip is as cheap as possible.
"""
import pytest

from sd_backend_client.api.shared_data.api_datatypes import DiffusionUpscalingParams
from sd_backend_client.api.shared_data.controlnet.controlnet_model import ControlNetModel
from sd_backend_client.api.shared_data.controlnet.controlnet_preprocessor import (ControlNetPreprocessor,
                                                                                  PreprocessorParams)
from sd_backend_client.api.shared_data.controlnet.controlnet_unit import ControlNetUnit
from sd_backend_client.api.shared_data.diffusion_params import DiffusionParams

from .helpers import (assert_upscale_kept_detail, assert_valid_image, fast_request_body, find_tile_controlnet_pairing,
                      images_differ, make_mask, make_structured_image, make_test_image, pick_upscaler_model,
                      region_mean_diff, save_output, shrink, TEST_SIZE, BASIC_UPSCALE_SOURCE_SIZE, SD_UPSCALE_DENOISE,
                      SD_UPSCALE_SIZE, SD_UPSCALE_STEPS, UPSCALE_SOURCE_PROMPT, UPSCALE_SOURCE_SIZE)

pytestmark = [pytest.mark.integration, pytest.mark.generation]


def _assert_valid_image(image, expected_size: int = TEST_SIZE):
    assert_valid_image(image, expected_size)


def test_txt2img_produces_image(service, output_dir):
    response = service.txt2img(fast_request_body('a red apple on a wooden table'))
    assert len(response['images']) == 1
    _assert_valid_image(response['images'][0])
    save_output(output_dir, 'txt2img', response['images'][0])


def test_txt2img_info_reports_seed(service):
    body = fast_request_body()
    body.seed = 12345
    response = service.txt2img(body)
    info = response['info']
    assert info is not None
    # The echoed generation info should report the seed we requested.
    assert 12345 in info.all_seeds


def test_txt2img_batch_returns_multiple_images(service, output_dir):
    body = fast_request_body()
    body.n_iter = 2
    response = service.txt2img(body)
    assert len(response['images']) == 2
    for index, image in enumerate(response['images']):
        _assert_valid_image(image)
        save_output(output_dir, f'txt2img_batch_{index}', image)


def test_txt2img_hires_fix_guides_the_second_pass(service, output_dir):
    """Hires fix returns the enlarged size, and its second pass follows the negative prompt.

    A second pass run at CFG 1 ignores the negative prompt, so changing only that prompt would change nothing.
    """
    results = []
    for name, negative_prompt in (('warm', 'blue, cold colors'), ('cold', 'red, warm colors')):
        body = fast_request_body()
        body.enable_hr = True
        body.hr_scale = 2.0
        body.denoising_strength = 0.75
        body.hr_negative_prompt = negative_prompt
        result = service.txt2img(body)['images'][0]
        _assert_valid_image(result, TEST_SIZE * 2)
        save_output(output_dir, f'txt2img_hires_{name}', result)
        results.append(result)
    assert images_differ(results[0], results[1]) >= 1.0, 'the hires fix second pass ignored its negative prompt'


def test_img2img_round_trip(service, output_dir):
    body = fast_request_body('turn this into a landscape painting')
    body.denoising_strength = 0.75  # enough to visibly transform the textured source
    source = make_structured_image(TEST_SIZE, TEST_SIZE)
    response = service.img2img(source, request_body=body)
    assert len(response['images']) >= 1
    result = response['images'][0]
    _assert_valid_image(result)
    save_output(output_dir, 'img2img_source', source)
    save_output(output_dir, 'img2img_result', result)
    assert images_differ(source, result.resize(source.size)) >= 10.0, \
        'img2img returned an image nearly identical to its source'


def test_img2img_inpaint_respects_mask(service, output_dir):
    """Inpainting must change the masked region while preserving the rest.

    A1111's mask polarity is the intuitive one (verified empirically): the white mask
    region is inpainted and the black region is preserved (composited back pixel-for-pixel
    with inpainting_mask_invert=0). Uses a textured source and full denoising so the change
    is unmistakable, and asserts region-aware behavior rather than just "an image came back".
    """
    body = fast_request_body('a bright flower')
    body.denoising_strength = 1.0
    body.inpainting_fill = 1  # original
    body.inpaint_full_res = False
    body.inpainting_mask_invert = 0
    body.mask_blur = 0  # crisp region boundary so per-region diffs are clean
    source = make_structured_image(TEST_SIZE, TEST_SIZE)
    mask = make_mask()  # white center (edited) on black (preserved)
    response = service.img2img(source, mask=mask, request_body=body)
    assert len(response['images']) >= 1
    result = response['images'][0].resize(source.size)
    _assert_valid_image(response['images'][0])
    save_output(output_dir, 'inpaint_source', source)
    save_output(output_dir, 'inpaint_mask', mask)
    save_output(output_dir, 'inpaint_result', response['images'][0])

    center_box = (TEST_SIZE // 4, TEST_SIZE // 4, TEST_SIZE * 3 // 4, TEST_SIZE * 3 // 4)
    border_box = (0, 0, TEST_SIZE, TEST_SIZE // 8)
    edited_diff = region_mean_diff(source, result, center_box)
    preserved_diff = region_mean_diff(source, result, border_box)
    assert edited_diff >= 20.0, f'masked region barely changed (diff {edited_diff:.2f}); inpainting may be a no-op'
    assert preserved_diff <= 5.0, (
        f'inpainting did not respect the mask: the preserved region changed (diff {preserved_diff:.2f}). '
        f'Inspect inpaint_source.png / inpaint_mask.png / inpaint_result.png in {output_dir}.'
    )


def test_upscale_basic(service, upscale_source, output_dir):
    # Uses the plain "extra-single-image" upscaler path (no SD upscaling / ControlNet).
    upscaler = _upscaler_model(service)
    source = shrink(upscale_source, BASIC_UPSCALE_SOURCE_SIZE)
    response = service.upscale(source, UPSCALE_SOURCE_SIZE, UPSCALE_SOURCE_SIZE,
                               DiffusionUpscalingParams(upscaling_mode=upscaler))
    assert len(response['images']) == 1
    result = response['images'][0]
    _assert_valid_image(result, expected_size=UPSCALE_SOURCE_SIZE)
    save_output(output_dir, 'upscale_source', source)
    save_output(output_dir, 'upscale_result', result)


def test_upscale_with_ultimate_sd_upscale(service, upscale_source, output_dir):
    """Ultimate SD Upscale: a tiled diffusion pass refines a 4x model upscale, with an optional tile ControlNet unit.

    512x512 -> 2048x2048 so the tiled pass actually spans multiple tiles at the default 512px tile size.
    """
    if not service.get_capabilities().ultimate_upscale:
        pytest.skip('Ultimate SD Upscale is not available on this server.')

    tile_controlnet = None
    pairing = find_tile_controlnet_pairing(service)
    if pairing is not None:
        module, model = pairing
        tile_controlnet = ControlNetUnit(model=ControlNetModel(model),
                                         preprocessor=PreprocessorParams(typedef=ControlNetPreprocessor(name=module)))

    upscale_params = DiffusionUpscalingParams(
        upscaling_mode=_upscaler_model(service),
        use_stable_diffusion_upscaling=True,
        step_count=SD_UPSCALE_STEPS,
        denoising_strength=SD_UPSCALE_DENOISE,
        diffusion_params=DiffusionParams(prompt=UPSCALE_SOURCE_PROMPT),
        tile_controlnet=tile_controlnet,
    )
    source = upscale_source
    response = service.upscale(source, SD_UPSCALE_SIZE, SD_UPSCALE_SIZE, upscale_params)
    assert len(response['images']) == 1
    result = response['images'][0]
    _assert_valid_image(result, expected_size=SD_UPSCALE_SIZE)
    save_output(output_dir, 'upscale_sd_source', source)
    save_output(output_dir, 'upscale_sd_result', result)
    assert_upscale_kept_detail(source, result)


def _upscaler_model(service) -> str:
    """The server's `pick_upscaler_model` choice, skipping the test if it has only resamplers."""
    upscaler = pick_upscaler_model(u.name for u in service.get_upscalers())
    if upscaler is None:
        pytest.skip('No model-based upscaler (ESRGAN, DAT, ...) is installed on this server.')
    return upscaler


def test_interrogate_returns_caption(service):
    if not service.get_capabilities().interrogate:
        pytest.skip('/sdapi/v1/interrogate not exposed by this build')
    source = make_test_image()
    caption = service.interrogate(source)
    assert isinstance(caption, str)
    assert len(caption) > 0


def test_interrupt_is_accepted(service):
    # With no active job this is a no-op, but the endpoint should still respond cleanly.
    result = service.interrupt()
    assert isinstance(result, dict)
