"""Unit tests for union ControlNet detection and control type inference. No server access."""
import pytest

from sd_backend_client.api.comfyui.nodes.controlnet.set_union_controlnet_type_node import UNION_TYPE_NAMES
from sd_backend_client.api.shared_data.controlnet import controlnet_union
from sd_backend_client.api.shared_data.controlnet.controlnet_union import UnionControlType, \
    infer_union_control_type, supported_union_types
from sd_backend_client.reference.controlnet_reference import controlnet_reference

ALL_TYPES = frozenset(UnionControlType)
BASE_TYPES = ALL_TYPES - {UnionControlType.TILE, UnionControlType.REPAINT}
BASE_MODEL = 'controlnet-union-sdxl-1.0.safetensors'
PROMAX_MODEL = 'diffusion_pytorch_model_promax.safetensors'


@pytest.mark.parametrize('name, expected', [
    (PROMAX_MODEL, ALL_TYPES),
    ('xinsir/' + PROMAX_MODEL, ALL_TYPES),
    ('controlnet-union-sdxl-ProMax.safetensors', ALL_TYPES),
    ('xinsir_union_pro_max_fp16.safetensors', ALL_TYPES),
    (BASE_MODEL, BASE_TYPES),
    ('xinsir-union.safetensors', BASE_TYPES),
    ('controlnet-union-sdxl-1.0/diffusion_pytorch_model.safetensors', BASE_TYPES),
    ('controlnet-union-sdxl-promax\\diffusion_pytorch_model.safetensors', BASE_TYPES),
    ('controlnet [15e6ad5d]', BASE_TYPES),
    ('my_union_sdxl_canny [d14c016b]', frozenset()),
    ('diffusion_pytorch_model.safetensors', frozenset()),
    ('control_v11p_sd15_canny.pth', frozenset()),
    ('FLUX.1-dev-Controlnet-Union-Pro.safetensors', frozenset()),
    ('xlabs-flux-union.safetensors', frozenset()),
    ('Qwen-Image-InstantX-ControlNet-Union.safetensors', frozenset()),
])
def test_supported_union_types(name: str, expected: frozenset[UnionControlType]):
    """The folder decides only that a model is a union model. A known hash overrides a misleading name."""
    assert supported_union_types(name) == expected


def test_every_union_record_lists_its_types():
    """A new `adapter = "union"` record needs an entry, and each entry agrees with its record's control types."""
    records = {record.id: record for record in controlnet_reference().models.values() if record.adapter == 'union'}
    supported = controlnet_union._RECORD_TYPES  # pylint: disable=protected-access
    to_union = controlnet_union._UNION_TYPES  # pylint: disable=protected-access
    assert supported.keys() == records.keys()
    for record_id, record in records.items():
        assert supported[record_id] == {to_union[type_id] for type_id in record.control_types}


def test_every_mapped_control_type_has_a_record():
    """Renaming a control type record must not silently drop its union type."""
    mapped = controlnet_union._UNION_TYPES.keys()  # pylint: disable=protected-access
    assert mapped <= controlnet_reference().control_types.keys()


def test_every_type_has_a_comfyui_name():
    """The workflow builder looks every type up in this table."""
    assert UNION_TYPE_NAMES.keys() == ALL_TYPES


@pytest.mark.parametrize('preprocessor, expected', [
    ('DWPreprocessor', UnionControlType.OPENPOSE),
    ('DepthAnythingV2Preprocessor', UnionControlType.DEPTH),
    ('HEDPreprocessor', UnionControlType.THICK_LINE),
    ('FakeScribblePreprocessor', UnionControlType.THICK_LINE),
    ('Canny', UnionControlType.THIN_LINE),
    ('LineArtPreprocessor', UnionControlType.THIN_LINE),
    ('M-LSDPreprocessor', UnionControlType.THIN_LINE),
    ('BAE-NormalMapPreprocessor', UnionControlType.NORMAL),
    ('SAMPreprocessor', UnionControlType.SEGMENT),
    ('TilePreprocessor', UnionControlType.TILE),
    ('InpaintPreprocessor', UnionControlType.REPAINT),
])
def test_type_comes_from_the_preprocessor_record(preprocessor: str, expected: UnionControlType):
    """One preprocessor per control type resolves to its union type."""
    assert infer_union_control_type(PROMAX_MODEL, preprocessor, 'comfyui') == expected


@pytest.mark.parametrize('preprocessor, expected', [
    ('BrandNewDepthNode', UnionControlType.DEPTH),
    ('BrandNewDepthNormalNode', None),  # matches two types
    ('BrandNewNode', None),
])
def test_unrecorded_preprocessor_is_matched_by_name(preprocessor: str, expected: UnionControlType | None):
    """Name patterns stand in for a missing record, but only when they agree on one type."""
    assert infer_union_control_type(PROMAX_MODEL, preprocessor, 'comfyui') == expected


@pytest.mark.parametrize('preprocessor', ['AnyLineArtPreprocessor_aux', 'ImageInvert', 'ShufflePreprocessor'])
def test_ambiguous_or_unsupported_preprocessor_is_untyped(preprocessor: str):
    """The first two serve both thick and thin line types, and shuffle has no union type."""
    assert infer_union_control_type(PROMAX_MODEL, preprocessor, 'comfyui') is None


def test_base_model_never_gets_a_promax_type():
    """ComfyUI fails the generation when the base model is sent type 6 or 7."""
    assert infer_union_control_type(BASE_MODEL, 'DWPreprocessor', 'comfyui') == UnionControlType.OPENPOSE
    assert infer_union_control_type(BASE_MODEL, 'TilePreprocessor', 'comfyui') is None
    assert infer_union_control_type(BASE_MODEL, 'InpaintPreprocessor', 'comfyui') is None
