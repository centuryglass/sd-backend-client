"""Schema for the parameter and upscaler reference records bundled in `sd_backend_client/reference/data/parameters/`.

A parameter record describes one backend-neutral concept, such as CFG scale or mask blur, for artists and app users, and
names the library fields and backend inputs that carry it. It holds no types, defaults or ranges: each field's
`Field(...)` is their single source.

An upscaler record describes one architecture behind the names a WebUI server lists as upscalers.

The checks that span records live in `scripts/parameter_data.py`, and the dataset's writing rules in its README.
"""
from typing import Annotated, ClassVar, Literal, Optional, TypeAlias

from pydantic import Field, StringConstraints, field_validator, model_validator

from sd_backend_client.reference.record_base import LABEL_MAX_CHARS, SUMMARY_MAX_CHARS, PROSE_MAX_WORDS, RecordId, \
    Scalar, ServerScope, StrictModel, TextRecord, TranslatableText, UsageNote, check_single_line

Context: TypeAlias = Literal['txt2img', 'img2img', 'inpaint', 'upscale']
"""A kind of generation a parameter applies to, or a note holds for."""

LibraryPath: TypeAlias = Annotated[str, StringConstraints(pattern=r'^[A-Z][A-Za-z0-9]*(\.[a-z_][a-z0-9_]*)+$')]
"""A dotted field path, `ModelClass.field`, or `ModelClass.field.key` for a `ParameterDef` key inside a dict field."""
ComfyInput: TypeAlias = Annotated[str, StringConstraints(pattern=r'^[A-Za-z][A-Za-z0-9_]*\.[a-z_][a-z0-9_]*$')]
"""A ComfyUI node input, `NodeClass.input`."""


class ParameterNames(StrictModel):
    """Where the parameter appears: in the library, in WebUI request bodies, and on ComfyUI nodes."""
    library: tuple[LibraryPath, ...] = Field(min_length=1)
    """Every library field the record covers, named by the class that defines it (`DiffusionParams.cfg_scale`)."""
    webui: tuple[str, ...] = ()
    """WebUI request body keys, dotted for a nested key (`override_settings.sd_model_checkpoint`).

    Empty when WebUI takes the value as a positional script argument, or not at all.
    """
    comfyui: tuple[ComfyInput, ...] = ()
    """ComfyUI node inputs that carry the value. Empty when the client applies it before building the workflow."""


class ParameterNote(UsageNote):
    """One piece of situational advice, with the cases it holds for. `contexts` adds kinds of generation to `Scope`."""
    contexts: tuple[Context, ...] = ()
    """Kinds of generation it holds for."""


class ParameterValue(StrictModel):
    """One value of a small fixed choice, keyed by the value the library sends."""
    TRANSLATION_KEY: ClassVar[Optional[str]] = 'value'

    value: Scalar
    """The value as the library field holds it: an enum member's name, or the literal string."""
    label: TranslatableText = Field(min_length=1, max_length=LABEL_MAX_CHARS)
    """Short title-case name for UI use, with no trailing period."""
    summary: TranslatableText = Field('', max_length=SUMMARY_MAX_CHARS)
    """One plain sentence, suited to a tooltip. Empty on a `stub` record."""
    description: TranslatableText = ''
    """Optional: when to pick this value, in a paragraph."""

    @field_validator('label', 'summary')
    @classmethod
    def _single_line(cls, value: str) -> str:
        return check_single_line(value)

    @field_validator('description')
    @classmethod
    def _word_limit(cls, value: str) -> str:
        if len(value.split()) > PROSE_MAX_WORDS:
            raise ValueError(f'over {PROSE_MAX_WORDS} words')
        return value


class ParameterUsage(StrictModel):
    """Usage guidance beyond `description`."""
    notes: tuple[ParameterNote, ...] = ()
    """Advice that holds only in some contexts, model families or backends."""


class ParameterRecord(TextRecord):
    """One generation parameter: what it does, how to use it and how it works, with where each backend takes it."""
    names: ParameterNames
    """The library fields and backend inputs the record covers."""
    applies_to: tuple[Context, ...] = Field(min_length=1)
    """Kinds of generation the parameter affects."""
    backends: tuple[ServerScope, ...] = Field(min_length=1)
    """Servers that honor it. `webui` stands for every WebUI fork."""
    related: tuple[RecordId, ...] = ()
    """Ids of parameter records whose effect interacts with this one. Each link is recorded on both records."""
    values: tuple[ParameterValue, ...] = ()
    """Each value of a small fixed choice, in the order a UI lists them. Empty for other parameters."""
    usage: ParameterUsage = ParameterUsage()
    """Situational advice."""

    @model_validator(mode='after')
    def _unique_keys(self) -> 'ParameterRecord':
        for field_name, keys in (('values', [str(value.value) for value in self.values]),
                                 ('usage.notes', [note.id for note in self.usage.notes]),
                                 ('related', list(self.related)),
                                 ('names.library', list(self.names.library))):
            duplicates = sorted({str(key) for key in keys if keys.count(key) > 1})
            if duplicates:
                raise ValueError(f'{field_name} repeats {", ".join(duplicates)}')
        if self.id in self.related:
            raise ValueError('related names the record itself')
        if self.research_status != 'stub':
            missing = [str(value.value) for value in self.values if not value.summary]
            if missing:
                raise ValueError(f'a {self.research_status} record needs a summary on values {", ".join(missing)}')
        return self


class UpscalerVariant(StrictModel):
    """One trained model or method of an upscaler family, which a server lists as its own choice."""
    TRANSLATION_KEY: ClassVar[Optional[str]] = 'id'

    id: RecordId
    """The variant's id within its record."""
    label: TranslatableText = Field(min_length=1, max_length=LABEL_MAX_CHARS)
    """Short title-case name for UI use, with no trailing period."""
    summary: TranslatableText = Field(min_length=1, max_length=SUMMARY_MAX_CHARS)
    """One plain sentence on what sets the variant apart, suited to a tooltip."""
    names: tuple[str, ...] = Field(min_length=1)
    """Every name a WebUI server lists it under: the built-in one first, then the names its downloaded file gets."""
    scale: Optional[int] = Field(None, ge=1)
    """How many times larger the model's own output is, 1 for one that only cleans up, or None for any size.

    The `scale` a server reports can differ: WebUI gives 4 for every variant with no better value.
    """

    @field_validator('label', 'summary')
    @classmethod
    def _single_line(cls, value: str) -> str:
        return check_single_line(value)


class UpscalerRecord(TextRecord):
    """One upscaler architecture: what it is good for and how it works, with each variant WebUI servers offer."""
    backends: tuple[ServerScope, ...] = Field(min_length=1)
    """Servers whose own code offers it. `webui` stands for every WebUI fork."""
    variants: tuple[UpscalerVariant, ...] = Field(min_length=1)
    """Each choice of this architecture the servers offer."""
    usage: ParameterUsage = ParameterUsage()
    """Situational advice."""

    @model_validator(mode='after')
    def _unique_keys(self) -> 'UpscalerRecord':
        for field_name, keys in (('variants', [variant.id for variant in self.variants]),
                                 ('variants.names', [name for variant in self.variants for name in variant.names]),
                                 ('usage.notes', [note.id for note in self.usage.notes])):
            duplicates = sorted({key for key in keys if keys.count(key) > 1})
            if duplicates:
                raise ValueError(f'{field_name} repeats {", ".join(duplicates)}')
        return self
