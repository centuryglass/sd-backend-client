"""Tests checkpoint family detection over small synthetic safetensors headers written to a temporary folder.

Shapes are copied from the headers of published checkpoints; no file here holds any weights.
"""
import json
import os
import struct
import tempfile
import unittest
from pathlib import Path
from typing import Optional
from unittest import mock

from sd_backend_client.discovery import checkpoint_header
from sd_backend_client.discovery.checkpoint_header import CheckpointArchitecture, SafetensorsHeaderError, \
    detect_checkpoint_architecture, read_tensor_shapes

Shapes = dict[str, list[int]]

UNET = 'model.diffusion_model.'
INPUT_CONV = f'{UNET}input_blocks.0.0.weight'
LABEL_EMBEDDING = f'{UNET}label_emb.0.0.weight'


def _unet(context_width: int, input_channels: int = 4, label_width: Optional[int] = None,
          middle_depth: int = 1) -> Shapes:
    shapes = {INPUT_CONV: [320, input_channels, 3, 3]}
    for block in range(middle_depth):
        shapes[f'{UNET}middle_block.1.transformer_blocks.{block}.attn2.to_k.weight'] = [1280, context_width]
    if label_width is not None:
        shapes[LABEL_EMBEDDING] = [1280, label_width]
    return shapes


def _sd15(input_channels: int = 4) -> Shapes:
    return _unet(768, input_channels)


def _sd2(input_channels: int = 4) -> Shapes:
    return _unet(1024, input_channels)


def _sdxl(input_channels: int = 4, middle_depth: int = 10) -> Shapes:
    return _unet(2048, input_channels, label_width=2816, middle_depth=middle_depth)


def _header(shapes: Shapes) -> bytes:
    entries: dict[str, object] = {'__metadata__': {'format': 'pt'}}
    entries.update({name: {'dtype': 'F16', 'shape': shape, 'data_offsets': [0, 0]} for name, shape in shapes.items()})
    return json.dumps(entries).encode('utf-8')


class CheckpointHeaderTest(unittest.TestCase):
    """Writes header bytes to a temporary folder and reads them back."""

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()  # pylint: disable=consider-using-with
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def _write(self, header: bytes, length: Optional[int] = None, name: str = 'model.safetensors') -> Path:
        path = self.folder / name
        path.write_bytes(struct.pack('<Q', len(header) if length is None else length) + header)
        return path

    def _detect(self, shapes: Shapes) -> Optional[CheckpointArchitecture]:
        return detect_checkpoint_architecture(self._write(_header(shapes)))

    def _assert_malformed(self, path: Path) -> None:
        with self.assertRaises(SafetensorsHeaderError):
            read_tensor_shapes(path)
        self.assertIsNone(detect_checkpoint_architecture(path))

    def test_known_families(self) -> None:
        """Each supported family is identified, with and without the inpainting input channels."""
        for family, build in (('sd15', _sd15), ('sd2', _sd2), ('sdxl', _sdxl)):
            for channels, inpainting in ((4, False), (9, True)):
                with self.subTest(family=family, inpainting=inpainting):
                    self.assertEqual(self._detect(build(channels)), CheckpointArchitecture(family, inpainting))

    def test_extension_is_case_insensitive_and_accepts_sft(self) -> None:
        """Both safetensors extensions are read, and a string path works."""
        for name in ('model.SafeTensors', 'model.sft'):
            with self.subTest(name=name):
                path = self._write(_header(_sd15()), name=name)
                self.assertEqual(detect_checkpoint_architecture(str(path)), CheckpointArchitecture('sd15', False))

    def test_related_architectures_are_unknown(self) -> None:
        """Models that share part of a known family's signature aren't reported as that family."""
        refiner = _unet(1280, label_width=2560, middle_depth=4)
        refiner[INPUT_CONV] = [384, 4, 3, 3]
        cases = {
            'sdxl refiner': refiner,
            'pruned sdxl without middle attention': _sdxl(middle_depth=0),
            'pruned sdxl with a shallow middle block': _sdxl(middle_depth=6),
            'sdxl without label_emb': _unet(2048, middle_depth=10),
            'sd2 unclip': _unet(1024, label_width=2048),
            'sd2 depth': _sd2(5),
            'sd1 instruct-pix2pix': _sd15(8),
            'stable video diffusion': _unet(1024, input_channels=8, label_width=768),
            'svd-style video layers': _sd2() | {f'{UNET}input_blocks.1.1.time_stack.0.norm1.weight': [320]},
            'mixed video layers': _sd2() | {f'{UNET}input_blocks.1.1.time_mix_blocks.0.norm1.weight': [320]},
            'modelscope video layers': _sd2() | {f'{UNET}input_blocks.1.0.temopral_conv.conv1.0.weight': [320]},
            'flux': {f'{UNET}double_blocks.0.img_attn.norm.key_norm.scale': [128]},
            'controlnet': {name.replace(UNET, 'control_model.'): shape for name, shape in _sd15().items()},
            'diffusers unet': {'conv_in.weight': [320, 4, 3, 3]},
            'text encoder only': {'cond_stage_model.transformer.text_model.final_layer_norm.weight': [768]},
            'no tensors': {},
        }
        for name, shapes in cases.items():
            with self.subTest(name):
                self.assertIsNone(self._detect(shapes))

    def test_unexpected_shapes_are_unknown(self) -> None:
        """A telltale tensor with the wrong rank or size matches nothing."""
        telltales = (INPUT_CONV, LABEL_EMBEDDING, f'{UNET}middle_block.1.transformer_blocks.0.attn2.to_k.weight')
        for tensor in telltales:
            for shape in ([], [320], [1280, 1], [320, 4, 1, 1], [320, 4, 3, 3, 3]):
                with self.subTest(tensor=tensor, shape=shape):
                    self.assertIsNone(self._detect(_sdxl() | {tensor: shape}))

    def test_truncated_files(self) -> None:
        """A file that ends inside the length prefix or the header is malformed."""
        path = self.folder / 'short.safetensors'
        for content in (b'', b'\x10\x00\x00'):
            with self.subTest(content=content):
                path.write_bytes(content)
                self._assert_malformed(path)
        header = _header(_sd15())
        self._assert_malformed(self._write(header[:-10], length=len(header)))

    def test_oversized_header_is_rejected_before_reading_it(self) -> None:
        """The declared length is checked against the limit, up to the largest value the prefix can hold."""
        for length in (checkpoint_header.MAX_HEADER_BYTES + 1, 2 ** 64 - 1):
            with self.subTest(length=length):
                path = self._write(_header(_sd15()), length=length)
                with self.assertRaisesRegex(SafetensorsHeaderError, 'limit'):
                    read_tensor_shapes(path)
                self.assertIsNone(detect_checkpoint_architecture(path))

    def test_malformed_headers(self) -> None:
        """Content that isn't a JSON object of tensor entries is malformed."""
        cases = {
            'empty': b'',
            'not json': b'{"a": ',
            'not utf-8': b'{"\xff": 1}',
            'not an object': b'[]',
            'deeply nested': b'[' * 200_000,
            'huge integer': b'{"a": {"shape": [' + b'9' * 5000 + b']}}',
            'duplicate tensor': b'{"a": {"shape": [1]}, "a": {"shape": [2]}}',
            'entry not an object': b'{"a": 1}',
            'no shape': b'{"a": {}}',
            'shape not a list': b'{"a": {"shape": "320"}}',
            'fractional size': b'{"a": {"shape": [1.5]}}',
            'negative size': b'{"a": {"shape": [-1]}}',
            'boolean size': b'{"a": {"shape": [true]}}',
        }
        for name, header in cases.items():
            with self.subTest(name):
                self._assert_malformed(self._write(header))

    def test_other_extensions_are_never_opened(self) -> None:
        """Pickle checkpoints and other files are refused by name, even when their content is a valid header."""
        for name in ('model.ckpt', 'model.pt', 'model.safetensors.ckpt', 'model'):
            with self.subTest(name=name):
                path = self._write(_header(_sd15()), name=name)
                with mock.patch.object(checkpoint_header, 'open', create=True) as open_file:
                    self._assert_malformed(path)
                open_file.assert_not_called()

    def test_unreadable_paths_are_unknown(self) -> None:
        """A missing file raises from the reader, a folder is malformed, and both are unknown to the detector."""
        missing = self.folder / 'missing.safetensors'
        with self.assertRaises(FileNotFoundError):
            read_tensor_shapes(missing)
        self.assertIsNone(detect_checkpoint_architecture(missing))
        folder = self.folder / 'folder.safetensors'
        folder.mkdir()
        self._assert_malformed(folder)

    @unittest.skipUnless(hasattr(os, 'mkfifo'), 'named pipes need a POSIX system')
    def test_named_pipe_is_not_opened(self) -> None:
        """A named pipe is refused, since opening one would block."""
        pipe = self.folder / 'pipe.safetensors'
        os.mkfifo(pipe)
        self._assert_malformed(pipe)


if __name__ == '__main__':
    unittest.main()
