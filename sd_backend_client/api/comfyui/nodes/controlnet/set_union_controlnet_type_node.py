"""A ComfyUI node used to tell a union ControlNet model which control type to run as."""
from typing import ClassVar

from sd_backend_client.api.comfyui.nodes.comfy_node import ComfyNode, Connection, Output
from sd_backend_client.api.shared_data.controlnet.controlnet_union import UnionControlType

UNION_TYPE_NAMES: dict[UnionControlType, str] = {
    UnionControlType.OPENPOSE: 'openpose',
    UnionControlType.DEPTH: 'depth',
    UnionControlType.THICK_LINE: 'hed/pidi/scribble/ted',
    UnionControlType.THIN_LINE: 'canny/lineart/anime_lineart/mlsd',
    UnionControlType.NORMAL: 'normal',
    UnionControlType.SEGMENT: 'segment',
    UnionControlType.TILE: 'tile',
    UnionControlType.REPAINT: 'repaint',
}
"""The node's `type` option for each union control type."""


class SetUnionControlNetTypeNode(ComfyNode):
    """A ComfyUI node used to tell a union ControlNet model which control type to run as.

    It outputs a typed copy of the model, so units of different types can share one loader.
    """
    CLASS_TYPE: ClassVar[str] = 'SetUnionControlNetType'

    type: str  # a UNION_TYPE_NAMES value
    control_net: Connection = None

    controlnet_out = Output(0)
