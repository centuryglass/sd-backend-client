"""Schema for the ControlNet reference records bundled in `sd_backend_client/reference/data/controlnet/`.

One pydantic model per record kind, frozen so the shared, cached records can't be changed by a caller. Every model
forbids unknown keys, so a misspelled field in a TOML file fails to load instead of vanishing. The text tiers and
sources every dataset shares are in `record_base`; the checks that span records live in
`scripts/controlnet_data.py`.
"""
from typing import Annotated, ClassVar, Literal, Optional, TypeAlias

from pydantic import Field, StringConstraints

# Re-exported: callers and tests import these from here.
from sd_backend_client.reference.record_base import BACKENDS, LABEL_MAX_CHARS, PROSE_MAX_WORDS, \
    SUMMARY_MAX_CHARS, RecordId, ReferenceBackend, ResearchStatus, Scalar, Setting, SourceRecord, StrictModel, \
    TextRecord, TranslatableText

BaseModelId: TypeAlias = Literal['sd15', 'sdxl']
Sha256: TypeAlias = Annotated[str, StringConstraints(pattern=r'^([0-9a-f]{64})?$')]
WebuiHash: TypeAlias = Annotated[str, StringConstraints(pattern=r'^([0-9a-f]{8})?$')]

__all__ = ['BACKENDS', 'LABEL_MAX_CHARS', 'PROSE_MAX_WORDS', 'SUMMARY_MAX_CHARS', 'RecordId', 'ReferenceBackend',
           'ResearchStatus', 'Scalar', 'SourceRecord', 'BaseModelId', 'Sha256', 'WebuiHash', 'BackendNames',
           'ControlTypeUse', 'ControlTypeChoosing', 'ControlTypeRecord', 'AnnotatorFile', 'PreprocessorHardware',
           'PreprocessorSetting', 'PreprocessorRecord', 'ModelFile', 'ControlNetModelRecord']


class BackendNames(StrictModel):
    """Every name each backend uses for a control type or preprocessor.

    Each backend can expose several aliases, so each field is a tuple.
    """
    webui: tuple[str, ...] = ()
    """sd-webui-controlnet (A1111) names. For a preprocessor, the module name, then its UI label where it differs."""
    forge: tuple[str, ...] = ()
    """Names in Forge, reForge and Forge Neo, which share one ControlNet extension."""
    comfyui: tuple[str, ...] = ()
    """ComfyUI node class names. Empty for a control type, since ComfyUI has no control types."""


class ControlTypeUse(StrictModel):
    """One thing an artist does with a control type."""
    kind: Literal['standard', 'creative']
    """`standard` for the use the type was made for, `creative` for other uses artists have found."""
    title: TranslatableText
    """Short name of the use."""
    description: TranslatableText
    """How to do it."""


class ControlTypeChoosing(StrictModel):
    """How to pick a preprocessor and model within a control type, with each list in recommended order."""
    guide: TranslatableText = ''
    """Why the lists run in their order, and what to pick for which job."""
    preprocessors: tuple[RecordId, ...] = ()
    """Preprocessor record ids, those the type's main models were trained on first."""
    models: tuple[RecordId, ...] = ()
    """Model record ids, SD 1.5 before SDXL, current general-purpose models first."""


class ControlTypeRecord(TextRecord):
    """One kind of control, such as Depth or OpenPose: what it keeps from the control image and how to use it."""
    base_models: tuple[BaseModelId, ...] = ()
    """Base model families with at least one model of this type."""
    control_image: TranslatableText = ''
    """What this type's models expect as their control image."""
    names: BackendNames = BackendNames()
    """The type's name on each backend."""
    uses: tuple[ControlTypeUse, ...] = ()
    """What artists do with this type."""
    choosing: ControlTypeChoosing = ControlTypeChoosing()
    """Recommended preprocessors and models, in order."""


class AnnotatorFile(StrictModel):
    """A weights file a preprocessor downloads on first use."""
    TRANSLATION_KEY: ClassVar[Optional[str]] = 'filename'

    filename: str
    """The file's name."""
    size_bytes: Optional[int] = None
    """Size in bytes, or None when unrecorded."""
    sha256: Sha256 = ''
    """Lowercase hex sha256 of the whole file, or '' when unrecorded."""
    source_url: str = ''
    """Where the preprocessor downloads it from."""
    variant: TranslatableText = ''
    """What sets this file apart when a preprocessor has several, or ''."""


class PreprocessorHardware(StrictModel):
    """What a preprocessor needs to run. `vram` and `speed` are qualitative notes, sourced or left empty."""
    device: Optional[Literal['cpu', 'gpu', 'gpu_preferred', 'none']] = None
    """Where it runs. `none` means no neural network, so it runs on the CPU. None when unrecorded."""
    vram: TranslatableText = ''
    """Note on its video memory use, or ''."""
    speed: TranslatableText = ''
    """Note on its speed, or ''."""
    files: tuple[AnnotatorFile, ...] = ()
    """Weights files it downloads on first use."""


class PreprocessorSetting(Setting):
    """One preprocessor setting, with its name on each backend."""
    effect: TranslatableText = ''
    """What changing it does to the control image."""
    when_to_adjust: TranslatableText = ''
    """When an artist would change it from the default."""


class PreprocessorRecord(TextRecord):
    """One preprocessor: what it extracts from an image, and its name and settings on each backend."""
    control_types: tuple[RecordId, ...] = ()
    """Ids of the control types it serves."""
    effect: TranslatableText = ''
    """What it extracts from the input image."""
    output: TranslatableText = ''
    """What its control image looks like."""
    best_input: TranslatableText = ''
    """Input images it handles well."""
    weak_input: TranslatableText = ''
    """Input images it handles poorly."""
    models: tuple[RecordId, ...] = ()
    """Ids of the models that read its output."""
    names: BackendNames = BackendNames()
    """The preprocessor's name on each backend."""
    name_parameters: dict[ReferenceBackend, dict[str, Scalar]] = {}
    """Parameter values that select this record on a backend where its name is shared with another record.

    ComfyUI folds several WebUI preprocessors into one node with a switch: `LineArtPreprocessor` is both
    `lineart_realistic` and, with `coarse = "enable"`, `lineart_coarse`. The record with the switch set carries it
    here; the record matching the node's defaults leaves it empty. `find_preprocessor` matches against it.
    """
    hardware: PreprocessorHardware = PreprocessorHardware()
    """What it needs to run."""
    parameters: tuple[PreprocessorSetting, ...] = ()
    """Its settings."""


class ModelFile(StrictModel):
    """One downloadable copy of a model's weights.

    `webui_hash` is the short hash the WebUI ControlNet extensions append to model names (`name [d14c016b]`): the
    first 8 hex digits of the sha256 of the 64 KiB starting 1 MiB into the file (`modules.sd_models.model_hash`).
    It never matches a prefix of `sha256`, the hash of the whole file.
    """
    TRANSLATION_KEY: ClassVar[Optional[str]] = 'filename'

    filename: str
    """The file's name as published."""
    also_seen_as: tuple[str, ...] = ()
    """Other names the same file is commonly saved under."""
    format: Literal['pth', 'safetensors', 'ckpt', 'bin']
    """The weights file format."""
    precision: Optional[Literal['fp32', 'fp16', 'bf16']] = None
    """Weight precision, or None when unrecorded."""
    size_bytes: Optional[int] = None
    """Size in bytes, or None when unrecorded."""
    sha256: Sha256 = ''
    """Lowercase hex sha256 of the whole file, or '' when unrecorded."""
    webui_hash: WebuiHash = ''
    """The 8-digit short hash WebUI model names end with, or '' when unrecorded."""
    source_url: str = ''
    """Where to download it."""
    variant: TranslatableText = ''
    """What sets this copy apart (pruned, fp16, LoRA-extracted, ...), or ''."""


class ControlNetModelRecord(TextRecord):
    """One trained network. Its pruned, fp16, renamed or LoRA-extracted copies are `files` entries."""
    base_models: tuple[BaseModelId, ...] = Field(min_length=1)
    """Base model families it works with."""
    adapter: Literal['controlnet', 't2i_adapter', 'control_lora', 'controlnet_lllite', 'ip_adapter', 'union',
                     'other']
    """The network architecture."""
    control_types: tuple[RecordId, ...] = ()
    """Ids of the control types it serves."""
    preprocessors: tuple[RecordId, ...] = ()
    """Ids of the preprocessors whose output it reads."""
    trainer: str = ''
    """Who trained it."""
    license: str = ''
    """The Hugging Face model card's `license` metadata, or '' without one."""
    homepage: str = ''
    """The model's home page."""
    strengths: tuple[TranslatableText, ...] = ()
    """What it does better than other models of its type."""
    weaknesses: tuple[TranslatableText, ...] = ()
    """Where it falls short."""
    good_for: tuple[TranslatableText, ...] = ()
    """Jobs it suits."""
    files: tuple[ModelFile, ...] = ()
    """Every known copy of its weights."""
