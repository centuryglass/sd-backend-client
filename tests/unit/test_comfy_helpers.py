"""The integration tests' ControlNet model picker returns only models usable with the SD1.5 test checkpoint."""
import pytest

from ..comfy_helpers import pick_sd15_controlnet_model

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
