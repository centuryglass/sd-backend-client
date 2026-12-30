"""Live "inpaint only masked" (`inpaint_full_res`) tests on both backends, driven through `submit_inpaint`.

Each test inpaints a 96x96 patch of a 512x512 source at 0.85 denoising with a prompt full of fine detail, once over the
whole image and once with `inpaint_full_res`. The full-res run crops a 160x160 region around the mask and renders it
at 512x512, so the patch gets about 3x the pixels on each side and should come out visibly finer. The assertions check
only what is deterministic: pixels outside the mask are untouched, the patch changed, and the full-res and crop-point
runs differ from the runs they are compared with. Whether the patch is finer is left to the saved PNGs (see
`tests/review.html`), because how much detail a patch shows depends more on what the seed draws than on resolution.
"""
import pytest
from PIL import Image, ImageChops

from sd_backend_client.api.shared_data.diffusion_params import DiffusionParams

from .comfy_helpers import make_comfy_mask
from .helpers import region_mean_diff, save_output
from .inpaint_helpers import inpaint_params

pytestmark = [pytest.mark.integration, pytest.mark.generation]

SIZE = 512
STEPS = 20
MASK_BOX = (272, 128, 368, 224)        # 96x96, off-center so the crop has to shift
PADDING = 32                           # crop is then 160x160, rendered at 512x512
NEAR_POINT = (320, 176)                # inside MASK_BOX, so it selects the client's crop without widening it
FAR_POINT = (40, 470)                  # context far from the mask, to force a larger crop
PROMPT = ('an ornate clockwork mechanism, intricate brass gears, tiny screws, fine engraved filigree, '
          'highly detailed macro photograph')
OUTSIDE_MARGIN = 24                    # the blurred mask edge reaches about 10 px past MASK_BOX


def _params(backend: str, request: pytest.FixtureRequest) -> DiffusionParams:
    """Shared inpainting params for `backend`, with the source and mask attached."""
    return inpaint_params(backend, request, PROMPT, SIZE, STEPS, 11, make_comfy_mask(MASK_BOX, SIZE))


def _service(backend: str, request: pytest.FixtureRequest):
    return request.getfixturevalue('comfy_service' if backend == 'comfyui' else 'service')


def _inpaint(backend: str, request: pytest.FixtureRequest, **overrides) -> tuple[DiffusionParams, Image.Image]:
    params = _params(backend, request)
    for name, value in overrides.items():
        setattr(params, name, value)
    result = _service(backend, request).submit_inpaint(params).wait(timeout=300)
    return params, result.images[0]


def _assert_only_the_patch_changed(source: Image.Image, result: Image.Image) -> None:
    assert result.size == source.size
    left, top, right, bottom = MASK_BOX
    outside = [(0, 0, SIZE, top - OUTSIDE_MARGIN), (0, bottom + OUTSIDE_MARGIN, SIZE, SIZE),
               (0, 0, left - OUTSIDE_MARGIN, SIZE), (right + OUTSIDE_MARGIN, 0, SIZE, SIZE)]
    for box in outside:
        assert region_mean_diff(source, result, box) <= 2.0, \
            f'pixels outside the mask changed in {box}; the result was not pasted back into the source'
    inside = (left + 16, top + 16, right - 16, bottom - 16)
    assert region_mean_diff(source, result, inside) >= 15.0, 'the masked patch barely changed'


@pytest.mark.parametrize('backend', ['webui', 'comfyui'])
def test_inpaint_full_res_adds_detail_to_a_small_patch(backend, request, output_dir):
    """Rendering the crop at full size gives the patch more fine detail than inpainting the whole image."""
    _, whole = _inpaint(backend, request)
    params, cropped = _inpaint(backend, request, inpaint_full_res=True, inpaint_full_res_padding=PADDING)
    source = params.init_images[0]
    for name, image in (('source', source), ('mask', params.mask), ('whole', whole), ('full_res', cropped)):
        save_output(output_dir, f'{backend}_full_res_{name}', image)

    _assert_only_the_patch_changed(source, whole)
    _assert_only_the_patch_changed(source, cropped)
    assert region_mean_diff(whole, cropped, MASK_BOX) >= 10.0, \
        'inpaint_full_res produced the same patch as whole-image inpainting'


@pytest.mark.parametrize('backend', ['webui', 'comfyui'])
def test_inpaint_full_res_crop_points_widen_the_crop(backend, request, output_dir):
    """A far-away crop point enlarges the crop, so the patch gets fewer pixels but the result still pastes back."""
    _, cropped = _inpaint(backend, request, inpaint_full_res=True, inpaint_full_res_padding=PADDING)
    params, with_point = _inpaint(backend, request, inpaint_full_res=True, inpaint_full_res_padding=PADDING,
                                  inpaint_crop_points=[FAR_POINT])
    save_output(output_dir, f'{backend}_full_res_far_point', with_point)

    _assert_only_the_patch_changed(params.init_images[0], with_point)
    assert region_mean_diff(cropped, with_point, MASK_BOX) >= 10.0, 'the crop point did not change the crop'


def test_inverted_mask_with_crop_points_repaints_everything_else(request, output_dir):
    """WebUI: inverting a mask of the patch keeps the patch and repaints the whole image around it.

    A crop made around the painted patch instead would leave most of the image untouched.
    """
    params, result = _inpaint('webui', request, inpaint_full_res=True, inpaint_full_res_padding=PADDING,
                              inpaint_crop_points=[NEAR_POINT], inpainting_mask_invert=1)
    save_output(output_dir, 'webui_full_res_invert_outside', result)

    source = params.init_images[0]
    left, top, right, bottom = MASK_BOX
    inside = (left + OUTSIDE_MARGIN, top + OUTSIDE_MARGIN, right - OUTSIDE_MARGIN, bottom - OUTSIDE_MARGIN)
    assert result.size == source.size
    assert region_mean_diff(source, result, inside) <= 2.0, 'the painted patch changed, though the mask was inverted'
    # Areas clear of a padded crop around the patch:
    for box in ((0, 0, left - 2 * PADDING, SIZE), (0, bottom + 2 * PADDING, SIZE, SIZE)):
        assert region_mean_diff(source, result, box) >= 15.0, f'the area outside the patch barely changed in {box}'


def test_inverted_mask_with_crop_points_matches_painting_the_patch(request, output_dir):
    """WebUI: painting everything but the patch and inverting gives the result of painting the patch itself."""
    options = {'inpaint_full_res': True, 'inpaint_full_res_padding': PADDING, 'inpaint_crop_points': [NEAR_POINT]}
    _, painted = _inpaint('webui', request, **options)
    complement = ImageChops.invert(make_comfy_mask(MASK_BOX, SIZE).convert('L'))
    params, inverted = _inpaint('webui', request, mask=complement, inpainting_mask_invert=1, **options)
    save_output(output_dir, 'webui_full_res_invert_painted', painted)
    save_output(output_dir, 'webui_full_res_invert_patch', inverted)

    _assert_only_the_patch_changed(params.init_images[0], inverted)
    assert region_mean_diff(painted, inverted, MASK_BOX) <= 2.0, \
        'the inverted mask was cropped differently from the same area painted directly'
