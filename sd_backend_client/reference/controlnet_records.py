"""Schema for the ControlNet reference records bundled in `data/controlnet/`.

One pydantic model per record kind, frozen so the shared, cached records can't be changed by a caller. Every model
forbids unknown keys, so a misspelled field in a TOML file fails to load instead of vanishing. The text limits here
are the writing rules in `data/controlnet/README.md`, "Text tiers"; the checks that span records live in
`scripts/controlnet_data.py`.
"""
import re
from typing import Annotated, Literal, Optional, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator

LABEL_MAX_CHARS = 32
SUMMARY_MAX_CHARS = 160
# The README promises "~120 words" for the prose fields; the check allows some slack over that target.
PROSE_MAX_WORDS = 150

RecordId: TypeAlias = Annotated[str, StringConstraints(pattern=r'^[a-z0-9]+(_[a-z0-9]+)*$')]
BaseModelId: TypeAlias = Literal['sd15', 'sdxl']
ResearchStatus: TypeAlias = Literal['stub', 'drafted', 'verified']
ReferenceBackend: TypeAlias = Literal['webui', 'forge', 'comfyui']
Scalar: TypeAlias = str | int | float | bool
Sha256: TypeAlias = Annotated[str, StringConstraints(pattern=r'^([0-9a-f]{64})?$')]
WebuiHash: TypeAlias = Annotated[str, StringConstraints(pattern=r'^([0-9a-f]{8})?$')]

# The `BackendNames` keys, in lookup order. `forge` covers Forge, reForge and Forge Neo, which share one ControlNet
# extension.
BACKENDS: tuple[ReferenceBackend, ...] = ('webui', 'forge', 'comfyui')


class _Strict(BaseModel):
    """Base for every record model: frozen, unknown keys fail validation, and field docstrings become descriptions."""
    model_config = ConfigDict(extra='forbid', frozen=True, use_attribute_docstrings=True)


class BackendNames(_Strict):
    """Every name each backend uses for a control type or preprocessor.

    Each backend can expose several aliases, so each field is a tuple.
    """
    webui: tuple[str, ...] = ()
    """sd-webui-controlnet (A1111) names. For a preprocessor, the module name, then its UI label where it differs."""
    forge: tuple[str, ...] = ()
    """Names in Forge, reForge and Forge Neo, which share one ControlNet extension."""
    comfyui: tuple[str, ...] = ()
    """ComfyUI node class names. Empty for a control type, since ComfyUI has no control types."""


class _Record(_Strict):
    """Fields every record kind shares: id, the four text tiers, sources and research status."""
    id: RecordId
    """Stable, backend-neutral snake_case id. Records reference each other by id."""
    label: str = Field(min_length=1, max_length=LABEL_MAX_CHARS)
    """Short title-case name for UI use, with no trailing period."""
    summary: str = Field('', max_length=SUMMARY_MAX_CHARS)
    """One plain sentence, suited to a tooltip. Empty on a `stub` record."""
    description: str = ''
    """One or two paragraphs for artists: what it does and when to use it. Empty on a `stub` record."""
    how_it_works: str = ''
    """One high-level paragraph on the mechanism, for curious readers. Empty on a `stub` record."""
    sources: tuple[str, ...] = ()
    """Ids of the `ControlNetReference.sources` entries that back this record's claims."""
    research_status: ResearchStatus = 'stub'
    """`verified` records are fully sourced; `drafted` ones still have `open_questions`; `stub` ones lack prose."""
    open_questions: tuple[str, ...] = ()
    """Claims not yet settled by a source. Always empty on a `verified` record."""

    @field_validator('label', 'summary')
    @classmethod
    def _single_line(cls, value: str) -> str:
        if '\n' in value:
            raise ValueError('must be a single line')
        if value != value.strip():
            raise ValueError('must not start or end with whitespace')
        return value

    @field_validator('label')
    @classmethod
    def _no_trailing_period(cls, value: str) -> str:
        if value.endswith('.'):
            raise ValueError('a label has no trailing period')
        return value

    @field_validator('description', 'how_it_works')
    @classmethod
    def _word_limit(cls, value: str) -> str:
        if len(value.split()) > PROSE_MAX_WORDS:
            raise ValueError(f'over {PROSE_MAX_WORDS} words')
        return value

    @model_validator(mode='after')
    def _prose_required_past_stub(self) -> '_Record':
        if self.research_status != 'stub':
            missing = [name for name in ('summary', 'description', 'how_it_works') if not getattr(self, name)]
            if missing:
                raise ValueError(f'a {self.research_status} record needs {", ".join(missing)}')
        return self


class ControlTypeUse(_Strict):
    """One thing an artist does with a control type."""
    kind: Literal['standard', 'creative']
    """`standard` for the use the type was made for, `creative` for other uses artists have found."""
    title: str
    """Short name of the use."""
    description: str
    """How to do it."""


class ControlTypeChoosing(_Strict):
    """How to pick a preprocessor and model within a control type, with each list in recommended order."""
    guide: str = ''
    """Why the lists run in their order, and what to pick for which job."""
    preprocessors: tuple[RecordId, ...] = ()
    """Preprocessor record ids, those the type's main models were trained on first."""
    models: tuple[RecordId, ...] = ()
    """Model record ids, SD 1.5 before SDXL, current general-purpose models first."""


class ControlTypeRecord(_Record):
    """One kind of control, such as Depth or OpenPose: what it keeps from the control image and how to use it."""
    base_models: tuple[BaseModelId, ...] = ()
    """Base model families with at least one model of this type."""
    control_image: str = ''
    """What this type's models expect as their control image."""
    names: BackendNames = BackendNames()
    """The type's name on each backend."""
    uses: tuple[ControlTypeUse, ...] = ()
    """What artists do with this type."""
    choosing: ControlTypeChoosing = ControlTypeChoosing()
    """Recommended preprocessors and models, in order."""


class AnnotatorFile(_Strict):
    """A weights file a preprocessor downloads on first use."""
    filename: str
    """The file's name."""
    size_bytes: Optional[int] = None
    """Size in bytes, or None when unrecorded."""
    sha256: Sha256 = ''
    """Lowercase hex sha256 of the whole file, or '' when unrecorded."""
    source_url: str = ''
    """Where the preprocessor downloads it from."""
    variant: str = ''
    """What sets this file apart when a preprocessor has several, or ''."""


class PreprocessorHardware(_Strict):
    """What a preprocessor needs to run. `vram` and `speed` are qualitative notes, sourced or left empty."""
    device: Optional[Literal['cpu', 'gpu', 'gpu_preferred', 'none']] = None
    """Where it runs. `none` means no neural network, so it runs on the CPU. None when unrecorded."""
    vram: str = ''
    """Note on its video memory use, or ''."""
    speed: str = ''
    """Note on its speed, or ''."""
    files: tuple[AnnotatorFile, ...] = ()
    """Weights files it downloads on first use."""


class PreprocessorSetting(_Strict):
    """One preprocessor setting, with its name on each backend."""
    id: RecordId
    """The setting's id within its preprocessor record."""
    label: str = Field(min_length=1, max_length=LABEL_MAX_CHARS)
    """Short title-case name for UI use."""
    summary: str = Field('', max_length=SUMMARY_MAX_CHARS)
    """One plain sentence, suited to a tooltip."""
    names: dict[ReferenceBackend, str] = {}
    """The setting's parameter name on each backend that has it."""
    type: Literal['int', 'float', 'bool', 'enum']
    """The setting's value type."""
    default: Optional[Scalar] = None
    """Default value, or None when unrecorded."""
    range: Optional[Annotated[tuple[float, ...], Field(min_length=2, max_length=2)]] = None
    """Inclusive (minimum, maximum) for a numeric setting, or None."""
    choices: Optional[tuple[Scalar, ...]] = None
    """Allowed values for an `enum` setting, or None."""
    effect: str = ''
    """What changing it does to the control image."""
    when_to_adjust: str = ''
    """When an artist would change it from the default."""


class PreprocessorRecord(_Record):
    """One preprocessor: what it extracts from an image, and its name and settings on each backend."""
    control_types: tuple[RecordId, ...] = ()
    """Ids of the control types it serves."""
    effect: str = ''
    """What it extracts from the input image."""
    output: str = ''
    """What its control image looks like."""
    best_input: str = ''
    """Input images it handles well."""
    weak_input: str = ''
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


class ModelFile(_Strict):
    """One downloadable copy of a model's weights.

    `webui_hash` is the short hash the WebUI ControlNet extensions append to model names (`name [d14c016b]`): the
    first 8 hex digits of the sha256 of the 64 KiB starting 1 MiB into the file (`modules.sd_models.model_hash`).
    It never matches a prefix of `sha256`, the hash of the whole file.
    """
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
    variant: str = ''
    """What sets this copy apart (pruned, fp16, LoRA-extracted, ...), or ''."""


class ControlNetModelRecord(_Record):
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
    strengths: tuple[str, ...] = ()
    """What it does better than other models of its type."""
    weaknesses: tuple[str, ...] = ()
    """Where it falls short."""
    good_for: tuple[str, ...] = ()
    """Jobs it suits."""
    files: tuple[ModelFile, ...] = ()
    """Every known copy of its weights."""


class SourceRecord(_Strict):
    """One cited source. A `local_code` source names a project, its upstream commit and a path inside it."""
    title: str
    """The source's title."""
    url: str = ''
    """Where to read it."""
    kind: Literal['official_docs', 'model_card', 'paper', 'repo_code', 'tutorial', 'local_code']
    """What kind of source it is. A `tutorial` backs usage advice only."""
    accessed: str = Field(pattern=r'^\d{4}-\d{2}-\d{2}$')
    """The date it was read, as YYYY-MM-DD."""
    project: str = ''
    """For `local_code`, the project the code belongs to."""
    commit: str = ''
    """For `local_code`, the upstream commit read."""
    path: str = ''
    """For `local_code`, the file's path inside the project."""

    @model_validator(mode='after')
    def _local_code_fields(self) -> 'SourceRecord':
        if self.kind == 'local_code':
            if not (self.project and self.commit and self.path):
                raise ValueError('a local_code source needs project, commit and path')
            if self.path.startswith(('/', '~')) or re.match(r'^[A-Za-z]:', self.path):
                raise ValueError('path is inside the project, never a local filesystem path')
        return self
