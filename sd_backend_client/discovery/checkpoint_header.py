"""Detects a checkpoint's model family from the header of a local safetensors file, without loading weights.

A safetensors file starts with an 8-byte little-endian header length, then a JSON object naming every tensor with its
dtype and shape. The diffusion model's tensor shapes identify its architecture. Files are untrusted input: the header
size is bounded, and anything that doesn't match a known architecture is unknown.

The architecture rules follow ComfyUI's `comfy/model_detection.py` and `comfy/supported_models.py`. They read the
diffusion model and not the text encoders, whose key names vary between checkpoints of one family.
"""
import json
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, TypeAlias

from sd_backend_client.reference.record_base import ModelFamily

SAFETENSORS_EXTENSIONS = ('.safetensors', '.sft')
# The format allows 100 MB. SDXL checkpoint headers are under 1 MB, and the rest is room for embedded metadata.
MAX_HEADER_BYTES = 16 * 1024 * 1024

TensorShapes: TypeAlias = Mapping[str, tuple[int, ...]]

_LENGTH_PREFIX = struct.Struct('<Q')

_UNET_PREFIX = 'model.diffusion_model.'
_INPUT_CONV_KEY = f'{_UNET_PREFIX}input_blocks.0.0.weight'
_LABEL_EMBEDDING_KEY = f'{_UNET_PREFIX}label_emb.0.0.weight'
# The first and tenth middle transformer blocks. Full SDXL has ten; its pruned derivatives (SSD-1B, Segmind Vega,
# KOALA) have fewer.
_MIDDLE_ATTENTION_KEY = f'{_UNET_PREFIX}middle_block.1.transformer_blocks.0.attn2.to_k.weight'
_TENTH_MIDDLE_ATTENTION_KEY = f'{_UNET_PREFIX}middle_block.1.transformer_blocks.9.attn2.to_k.weight'
# Name parts found only in video models built on an image UNet. "temopral" is the spelling those checkpoints use.
_VIDEO_KEY_PARTS = ('.time_stack.', '.time_mix_blocks.', '.temopral_conv.')

_STANDARD_INPUT_CHANNELS = 4
_INPAINTING_INPUT_CHANNELS = 9


class SafetensorsHeaderError(ValueError):
    """A file isn't a safetensors file, or its header is truncated, too large or malformed."""


@dataclass(frozen=True)
class CheckpointArchitecture:
    """The architecture a checkpoint's tensors identify.

    Attributes
    ----------
    family: ModelFamily
        `sd15` covers every SD1.x checkpoint, and `sd2` both SD2.0 and SD2.1. Models that share the SDXL
        architecture, such as Pony and Illustrious, are all `sdxl`.
    inpainting: bool
        Whether the diffusion model takes the mask and masked image as extra input channels.
    """
    family: ModelFamily
    inpainting: bool


def detect_checkpoint_architecture(path: str | os.PathLike[str]) -> Optional[CheckpointArchitecture]:
    """Return the architecture of the checkpoint at `path`, or None when it is unknown.

    A file that is missing, unreadable, malformed or not safetensors is unknown. Pickle checkpoints such as `.ckpt`
    are never opened.
    """
    try:
        shapes = read_tensor_shapes(path)
    except (OSError, SafetensorsHeaderError):
        return None
    return classify_architecture(shapes)


def read_tensor_shapes(path: str | os.PathLike[str]) -> dict[str, tuple[int, ...]]:
    """Read every tensor's name and shape from a safetensors file's header.

    The tensor data isn't read or checked, so a file cut off after its header still gives its shapes.

    Raises
    ------
    SafetensorsHeaderError
        If the file's extension isn't a safetensors one, or its header is truncated, too large or malformed.
    OSError
        If the file can't be read.
    """
    file_path = Path(path)
    if file_path.suffix.lower() not in SAFETENSORS_EXTENSIONS:
        raise SafetensorsHeaderError(f'Not a safetensors file name: {file_path}')
    # Opening a named pipe would block until something writes to it.
    if file_path.exists() and not file_path.is_file():
        raise SafetensorsHeaderError(f'Not a regular file: {file_path}')
    with open(file_path, 'rb') as file:
        prefix = file.read(_LENGTH_PREFIX.size)
        if len(prefix) < _LENGTH_PREFIX.size:
            raise SafetensorsHeaderError(f'File is too short to hold a safetensors header: {file_path}')
        header_size: int = _LENGTH_PREFIX.unpack(prefix)[0]
        if header_size > MAX_HEADER_BYTES:
            raise SafetensorsHeaderError(f'Header size {header_size} is over the {MAX_HEADER_BYTES} byte limit: '
                                         f'{file_path}')
        header_bytes = file.read(header_size)
    if len(header_bytes) < header_size:
        raise SafetensorsHeaderError(f'File ends before its {header_size} byte header does: {file_path}')
    try:
        # Undecodable bytes, bad JSON, duplicate keys and oversized integers all raise ValueError.
        header = json.loads(header_bytes.decode('utf-8'), object_pairs_hook=_unique_keys)
    except (ValueError, RecursionError) as err:
        raise SafetensorsHeaderError(f'Header is not valid JSON: {file_path}') from err
    if not isinstance(header, dict):
        raise SafetensorsHeaderError(f'Header is not a JSON object: {file_path}')
    return {name: _parse_shape(name, entry) for name, entry in header.items() if name != '__metadata__'}


def classify_architecture(shapes: TensorShapes) -> Optional[CheckpointArchitecture]:
    """Return the architecture that a checkpoint's tensor names and shapes identify, or None when none matches.

    Only a checkpoint's own layout is recognized, with the diffusion model under `model.diffusion_model.`. LoRAs,
    ControlNets and diffusers-format models are unknown.
    """
    input_channels = _input_channels(shapes)
    if input_channels not in (_STANDARD_INPUT_CHANNELS, _INPAINTING_INPUT_CHANNELS):
        return None
    if any(part in name for name in shapes for part in _VIDEO_KEY_PARTS):
        return None
    family = _unet_family(shapes)
    if family is None:
        return None
    return CheckpointArchitecture(family=family, inpainting=input_channels == _INPAINTING_INPUT_CHANNELS)


def _input_channels(shapes: TensorShapes) -> Optional[int]:
    """The input channel count of a 320-channel UNet, or None for any other model. The SDXL refiner has 384."""
    match shapes.get(_INPUT_CONV_KEY):
        case (320, input_channels, 3, 3):
            return input_channels
    return None


def _unet_family(shapes: TensorShapes) -> Optional[ModelFamily]:
    """Match the text embedding width in the middle block, and the size of the pooled embedding input if any."""
    attention = shapes.get(_MIDDLE_ATTENTION_KEY)
    label_embedding = shapes.get(_LABEL_EMBEDDING_KEY)
    if label_embedding is None:
        if attention == (1280, 768):
            return 'sd15'
        if attention == (1280, 1024):
            return 'sd2'
    elif label_embedding == (1280, 2816) and attention == (1280, 2048) and _TENTH_MIDDLE_ATTENTION_KEY in shapes:
        return 'sdxl'
    return None


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build a JSON object, rejecting the duplicate keys that the safetensors format disallows."""
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('Duplicate key in JSON object')
    return result


def _parse_shape(name: str, entry: object) -> tuple[int, ...]:
    """Return a header entry's shape, raising `SafetensorsHeaderError` when it isn't a list of sizes."""
    shape = entry.get('shape') if isinstance(entry, dict) else None
    # JSON booleans are ints in Python.
    if not isinstance(shape, list) or not all(isinstance(size, int) and not isinstance(size, bool) and size >= 0
                                              for size in shape):
        raise SafetensorsHeaderError(f'Header entry has no valid shape: {name[:200]!r}')
    return tuple(shape)
