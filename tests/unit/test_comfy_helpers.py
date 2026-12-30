"""The integration tests' model pickers return only models that fit the test that uses them."""
import pytest

from ..comfy_helpers import pick_promax_controlnet_model, pick_sd15_controlnet_model
from ..helpers import pick_inpainting_checkpoint, pick_sdxl_checkpoint

SDXL_TILE_MODELS = ['TTPLANET_Controlnet_Tile_realistic_v2_fp16.safetensors',
                    'TTPLANET_Controlnet_Tile_realistic_v2_rank256.safetensors']
SD15_TILE_MODELS = ['control_lora_rank128_v11f1e_sd15_tile_fp16.safetensors', 'control_v11f1e_sd15_tile.pth']
UNRECORDED_TILE_MODEL = 'foo_tile.safetensors'
SDXL_CANNY_MODEL = 'xinsirControlnetCanny_v20.safetensors'
SD15_CANNY_MODEL = 'control_canny-fp16.safetensors'


@pytest.mark.parametrize('names, name_filter, expected', [
    pytest.param([*SDXL_TILE_MODELS, UNRECORDED_TILE_MODEL, *SD15_TILE_MODELS], 'tile', SD15_TILE_MODELS[0],
                 id='sd15-record-first'),
    pytest.param([*SDXL_TILE_MODELS, UNRECORDED_TILE_MODEL], 'tile', UNRECORDED_TILE_MODEL,
                 id='unrecorded-without-sd15'),
    pytest.param(SDXL_TILE_MODELS, 'tile', None, id='only-sdxl'),
    pytest.param([SDXL_CANNY_MODEL, SD15_CANNY_MODEL], 'canny', SD15_CANNY_MODEL, id='canny'),
    pytest.param([SD15_CANNY_MODEL, 'foo.safetensors'], 'tile', None, id='name-filter'),
])
def test_pick_sd15_controlnet_model(names, name_filter, expected):
    """SD1.5 records win over unrecorded names, and models recorded without SD1.5 support are never picked."""
    assert pick_sd15_controlnet_model(names, name_filter) == expected


@pytest.mark.parametrize('names, expected', [
    pytest.param(['union-sdxl-1.0.safetensors', 'union-sdxl-promax.safetensors'], 'union-sdxl-promax.safetensors',
                 id='promax'),
    pytest.param(['union-sdxl-1.0.safetensors', *SDXL_TILE_MODELS], None, id='no-promax'),
])
def test_pick_promax_controlnet_model(names, expected):
    """The base union model has no tile type, so it is never picked."""
    assert pick_promax_controlnet_model(names) == expected


@pytest.mark.parametrize('names, expected', [
    pytest.param(['foo-inpainting.safetensors', 'deliberate_v3.safetensors', 'deliberate_v3-inpainting.safetensors'],
                 'deliberate_v3-inpainting.safetensors', id='known-sd15'),
    pytest.param(['foo-inpainting.safetensors', 'deliberate_v3.safetensors'], None, id='unknown-family'),
])
def test_pick_inpainting_checkpoint(names, expected):
    """Only an inpainting checkpoint of a known SD1.5 model is picked."""
    assert pick_inpainting_checkpoint(names) == expected


@pytest.mark.parametrize('names, expected', [
    pytest.param(['juggernautXL_lightning.safetensors', 'sd_xl_base_1.0.safetensors', 'juggernautXL_v7.safetensors'],
                 'juggernautXL_v7.safetensors', id='preferred'),
    pytest.param(['deliberate_v3.safetensors', 'sd_xl_refiner_1.0.safetensors'], None, id='no-sdxl-base'),
])
def test_pick_sdxl_checkpoint(names, expected):
    """Distilled SDXL models and the refiner are never picked."""
    assert pick_sdxl_checkpoint(names) == expected
