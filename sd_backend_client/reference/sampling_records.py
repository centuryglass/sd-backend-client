"""Schema for the sampler and scheduler reference records bundled in `sd_backend_client/reference/data/sampling/`.

The schema is provisional: it validates records while they are researched, and #205 reviews it against the finished
data before any of it joins the public API. The text tiers and sources are shared with the ControlNet records
(`record_base`); the fields here add the classification and usage guidance a client's simplified and advanced
sampler choosers are built from. The checks that span records live in `scripts/sampling_data.py`, and the
dataset's writing rules in its README.
"""
from typing import Callable, ClassVar, Literal, Optional, TypeAlias

from pydantic import Field, field_validator, model_validator

from sd_backend_client.reference.record_base import LABEL_MAX_CHARS, SUMMARY_MAX_CHARS, RecordId, \
    ReferenceBackend, Setting, StrictModel, TextRecord, check_single_line

# The longest `UsageNote.text` or `Pairing.note`.
NOTE_MAX_CHARS = 240

Tier: TypeAlias = Literal['recommended', 'standard', 'legacy', 'experimental']
ModelFamily: TypeAlias = Literal['sd15', 'sd2', 'sdxl', 'sd3', 'flux']
ModelRequirement: TypeAlias = Literal['distilled', 'flow']
UsageContext: TypeAlias = Literal['txt2img', 'img2img', 'inpaint', 'upscale']
IgnoredParameter: TypeAlias = Literal['steps', 'cfg_scale', 'scheduler']
SamplerCategory: TypeAlias = Literal['first_order', 'multistep', 'single_step', 'stochastic', 'adaptive',
                                     'distilled', 'experimental']
SchedulerCategory: TypeAlias = Literal['basic', 'noise_shaped', 'model_tuned', 'automatic', 'experimental']
VariantKind: TypeAlias = Literal['ancestral', 'sde', 'cfg_pp', 'gpu_noise', 'rectified_flow', 'backend_port',
                                 'distilled', 'other']
TagTarget: TypeAlias = Literal['sampler', 'scheduler']


class SamplingNames(StrictModel):
    """Every name each backend uses for a sampler or scheduler. Each backend can expose several, so each is a tuple."""
    webui: tuple[str, ...] = ()
    """A1111 names: the `name` `/sdapi/v1/samplers` or `/sdapi/v1/schedulers` lists, then `aliases` and `label`."""
    forge: tuple[str, ...] = ()
    """Names in Forge, reForge and Forge Neo, in the same form as `webui`."""
    comfyui: tuple[str, ...] = ()
    """The KSampler node's `sampler_name` or `scheduler` option."""


class UsageNote(StrictModel):
    """One piece of usage guidance the structured `usage` fields can't express, with the cases it applies to.

    Each scope narrows where the note holds; an empty scope means every case.
    """
    id: RecordId
    """The note's id within its record. Translations key on it."""
    text: str = Field(min_length=1, max_length=NOTE_MAX_CHARS)
    """One or two plain sentences."""
    base_models: tuple[ModelFamily, ...] = ()
    """Model families the note holds for."""
    backends: tuple[ReferenceBackend, ...] = ()
    """Backends the note holds for."""
    contexts: tuple[UsageContext, ...] = ()
    """Kinds of job the note holds for."""

    @field_validator('text')
    @classmethod
    def _single_line(cls, value: str) -> str:
        return check_single_line(value)


class Pairing(StrictModel):
    """A suggested sampler-scheduler pairing, recorded on both records."""
    id: RecordId
    """The other record's id."""
    note: str = Field('', max_length=NOTE_MAX_CHARS)
    """Why or when the pairing suits, or ''."""


class IntRange(StrictModel):
    """An inclusive integer range. Either end may be open, but not both."""
    min: Optional[int] = Field(None, ge=1)
    """Lowest suggested value, or None."""
    max: Optional[int] = Field(None, ge=1)
    """Highest suggested value, or None."""

    @model_validator(mode='after')
    def _ordered(self) -> 'IntRange':
        _check_range(self.min, self.max)
        return self


class FloatRange(StrictModel):
    """An inclusive range of floats. Either end may be open, but not both."""
    min: Optional[float] = Field(None, ge=0.0)
    """Lowest suggested value, or None."""
    max: Optional[float] = Field(None, ge=0.0)
    """Highest suggested value, or None."""

    @model_validator(mode='after')
    def _ordered(self) -> 'FloatRange':
        _check_range(self.min, self.max)
        return self


def _check_range(low: Optional[float], high: Optional[float]) -> None:
    if low is None and high is None:
        raise ValueError('a range needs min, max or both')
    if low is not None and high is not None and low > high:
        raise ValueError('min is above max')


class SamplerSetting(Setting):
    """One sampler-specific parameter, such as eta: a WebUI setting or a ComfyUI node input."""


class Origin(StrictModel):
    """Where an algorithm first appeared: the paper or pull request that introduced it."""
    source: str
    """Id of the `sources.toml` entry for the paper or pull request."""
    year: int = Field(ge=1950, le=2100)
    """The year it appeared."""


class SamplerUsage(StrictModel):
    """What to do differently with a sampler, structured so a client can warn, disable a control or offer a value."""
    requires: Optional[ModelRequirement] = None
    """A model kind the sampler needs to work: `distilled` (LCM, TCD, Lightning, Turbo, Hyper) or `flow`
    (rectified-flow models such as SD3 and Flux). None when any model works."""
    ignores: tuple[IgnoredParameter, ...] = ()
    """`DiffusionParams` fields the sampler ignores, so a client can disable their controls."""
    steps: Optional[IntRange] = None
    """The step range the sampler needs, set only for samplers with a real operating range, such as LCM.
    Per-step cost follows from `SamplerRecord.model_calls_per_step` instead."""
    cfg: Optional[FloatRange] = None
    """The CFG scale range the sampler needs, such as the low values distilled and CFG++ samplers want."""
    suggested_schedulers: tuple[Pairing, ...] = ()
    """Schedulers that suit it, best first. Each scheduler lists this sampler back."""
    settings: tuple[SamplerSetting, ...] = ()
    """Its sampler-specific parameters."""
    notes: tuple[UsageNote, ...] = ()
    """Guidance the fields above can't express."""


class SchedulerUsage(StrictModel):
    """What to do differently with a scheduler."""
    requires: Optional[ModelRequirement] = None
    """A model kind the scheduler needs, as `SamplerUsage.requires`. None when any model works."""
    suggested_samplers: tuple[Pairing, ...] = ()
    """Samplers it suits, best first. Each sampler lists this scheduler back."""
    notes: tuple[UsageNote, ...] = ()
    """Guidance the fields above can't express."""


class _SamplingRecord(TextRecord):
    """Fields samplers and schedulers share: names, classification, origin and links.

    `how_it_works` is optional at every research status, unlike in the ControlNet records.
    """
    REQUIRED_PROSE: ClassVar[tuple[str, ...]] = ('summary', 'description')

    names: SamplingNames = SamplingNames()
    """The record's name on each backend."""
    tier: Optional[Tier] = None
    """Where it sorts in an advanced-mode list. Required past `stub`."""
    tier_sources: tuple[str, ...] = ()
    """Ids of the sources backing a tier other than `standard`: a citation or a committed comparison grid."""
    tags: tuple[RecordId, ...] = ()
    """Hand-assigned ids from `tags.toml`. Tags marked `derived` are worked out from traits and never listed here."""
    base_models: tuple[ModelFamily, ...] = ()
    """Model families the tier and advice were judged on. Empty until researched."""
    similar_to: tuple[RecordId, ...] = ()
    """Records of the same kind that produce close to the same results. Needs a source, as a tier does."""
    origin: Optional[Origin] = None
    """Where it first appeared, or None when unrecorded."""

    def _missing_past_stub(self) -> list[str]:
        """Classification fields a `drafted` or `verified` record must set but this one doesn't."""
        return [name for name in ('tier',) if getattr(self, name) is None]

    @model_validator(mode='after')
    def _classified_past_stub(self) -> '_SamplingRecord':
        if self.research_status != 'stub':
            missing = self._missing_past_stub()
            if missing:
                raise ValueError(f'a {self.research_status} record needs {", ".join(missing)}')
        return self


class SamplerRecord(_SamplingRecord):
    """One sampler: what it is good for, how it behaves, and what to do differently with it.

    Each distinct algorithm is a record, and each variant of one (ancestral, SDE, CFG++, a backend's own port) is a
    record of its own linked to its base through `variant_of`, since a variant changes the base's traits.
    """
    family: Optional[RecordId] = None
    """The base algorithm's record id, shared by every variant of it. Required past `stub`."""
    variant_of: Optional[RecordId] = None
    """The record this one varies, or None for a base algorithm."""
    variant_kinds: tuple[VariantKind, ...] = ()
    """How it differs from `variant_of`. Several kinds combine, as in an ancestral CFG++ variant."""
    category: Optional[SamplerCategory] = None
    """The group it sits in on an advanced-mode list. Required past `stub`."""
    convergent: Optional[bool] = None
    """Whether the image settles as steps increase. Ancestral and SDE samplers add fresh noise every step and don't.
    Required past `stub`."""
    model_calls_per_step: Optional[int] = Field(None, ge=1)
    """Model evaluations per step: 1 for most samplers, 2 for Heun, DPM2 and similar. Required past `stub`."""
    usage: SamplerUsage = SamplerUsage()
    """What to do differently with it."""

    def _missing_past_stub(self) -> list[str]:
        return super()._missing_past_stub() + [
            name for name in ('family', 'category', 'convergent', 'model_calls_per_step')
            if getattr(self, name) is None]

    @model_validator(mode='after')
    def _variant_fields_together(self) -> 'SamplerRecord':
        if (self.variant_of is None) != (not self.variant_kinds):
            raise ValueError('variant_of and variant_kinds are set together')
        return self


class SchedulerRecord(_SamplingRecord):
    """One scheduler: how it spaces the noise levels a sampler steps through, and what it suits."""
    category: Optional[SchedulerCategory] = None
    """The group it sits in on an advanced-mode list. Required past `stub`."""
    usage: SchedulerUsage = SchedulerUsage()
    """What to do differently with it."""

    def _missing_past_stub(self) -> list[str]:
        return super()._missing_past_stub() + (['category'] if self.category is None else [])


class TagRecord(StrictModel):
    """One tag from the fixed vocabulary in `tags.toml`, keyed there by its id."""
    label: str = Field(min_length=1, max_length=LABEL_MAX_CHARS)
    """Short title-case name for UI use."""
    summary: str = Field(min_length=1, max_length=SUMMARY_MAX_CHARS)
    """One plain sentence saying what the tag means, suited to a tooltip."""
    applies_to: tuple[TagTarget, ...] = Field(min_length=1)
    """The record kinds that can carry it."""
    derived: bool = False
    """True when it is worked out from a record's traits by `DERIVED_TAG_RULES`, so no record lists it by hand."""

    @field_validator('label', 'summary')
    @classmethod
    def _single_line(cls, value: str) -> str:
        return check_single_line(value)


SamplingRecord: TypeAlias = SamplerRecord | SchedulerRecord

DERIVED_TAG_RULES: dict[str, Callable[[SamplingRecord], bool]] = {
    'stochastic': lambda record: isinstance(record, SamplerRecord) and record.convergent is False,
    'slower_steps': lambda record: isinstance(record, SamplerRecord) and (record.model_calls_per_step or 1) > 1,
    'needs_distilled_model': lambda record: record.usage.requires == 'distilled',
    'needs_flow_model': lambda record: record.usage.requires == 'flow',
    'ignores_steps': lambda record: isinstance(record, SamplerRecord) and 'steps' in record.usage.ignores,
}
"""Tag id -> whether a record's traits give it that tag. Each key is a `derived` tag in `tags.toml`."""


def derived_tags(record: SamplingRecord) -> tuple[str, ...]:
    """The derived tags a record's traits give it, in `DERIVED_TAG_RULES` order."""
    return tuple(tag for tag, rule in DERIVED_TAG_RULES.items() if rule(record))
