"""Schema for the sampler and scheduler reference records bundled in `sd_backend_client/reference/data/sampling/`.

The text tiers and sources are shared with the ControlNet records (`record_base`); the fields here add the
classification and usage guidance a client's simplified and advanced sampler choosers are built from. Facts that vary
by backend or by model are structured values under a `Scope`, so a client can act on them; `usage.notes` holds only
what no field expresses. The checks that span records live in `scripts/sampling_data.py`, and the dataset's writing
rules in its README.
"""
from typing import Annotated, Callable, ClassVar, Literal, Optional, TypeAlias

from pydantic import Field, field_validator, model_validator

from sd_backend_client.reference.record_base import LABEL_MAX_CHARS, SUMMARY_MAX_CHARS, RecordId, Scalar, \
    StrictModel, TextRecord, check_single_line

# The longest `UsageNote.text` or `Pairing.note`.
NOTE_MAX_CHARS = 240

Tier: TypeAlias = Literal['recommended', 'standard', 'legacy', 'experimental']
ModelFamily: TypeAlias = Literal['sd15', 'sd2', 'sdxl', 'sd3', 'flux', 'anima']
ModelKind: TypeAlias = Literal['distilled', 'flow']
IgnoredParameter: TypeAlias = Literal['steps', 'cfg_scale', 'scheduler']
SamplerCategory: TypeAlias = Literal['first_order', 'single_step', 'multistep', 'adaptive', 'dispatcher']
SchedulerCategory: TypeAlias = Literal['basic', 'noise_shaped', 'model_tuned', 'automatic']
TagTarget: TypeAlias = Literal['sampler', 'scheduler']

SamplingBackend: TypeAlias = Literal['a1111', 'forge', 'reforge', 'forge_neo', 'comfyui']
"""One server these records tell apart. The four WebUI forks serve one API but differ in what their samplers do."""
BackendScope: TypeAlias = SamplingBackend | Literal['webui']
"""A backend in a scope or a setting binding. `webui` stands for every fork in `WEBUI_FORKS`."""

SAMPLING_BACKENDS: tuple[SamplingBackend, ...] = ('a1111', 'forge', 'reforge', 'forge_neo', 'comfyui')
WEBUI_FORKS: tuple[SamplingBackend, ...] = ('a1111', 'forge', 'reforge', 'forge_neo')


def expand_backends(backends: tuple[BackendScope, ...]) -> frozenset[SamplingBackend]:
    """The backends a scope's `backends` covers, with `webui` expanded to every fork. Empty means all."""
    if not backends:
        return frozenset(SAMPLING_BACKENDS)
    expanded: set[SamplingBackend] = set()
    for backend in backends:
        if backend == 'webui':
            expanded.update(WEBUI_FORKS)
        else:
            expanded.add(backend)
    return frozenset(expanded)


class SamplingNames(StrictModel):
    """Every name each backend lists for a record. Each backend can expose several, so each is a tuple.

    WebUI forks list the `name` from `/sdapi/v1/samplers` or `/sdapi/v1/schedulers`, then its `aliases` and scheduler
    `label`.
    """
    a1111: tuple[str, ...] = ()
    """Names in A1111."""
    forge: tuple[str, ...] = ()
    """Names in Forge."""
    reforge: tuple[str, ...] = ()
    """Names in reForge."""
    forge_neo: tuple[str, ...] = ()
    """Names in Forge Neo."""
    comfyui: tuple[str, ...] = ()
    """The KSampler node's `sampler_name` or `scheduler` option."""
    comfyui_nodes: tuple[str, ...] = ()
    """ComfyUI node classes that run the record outside the KSampler, such as `SamplerSASolver`. Not lookup names."""

    def on(self, backend: SamplingBackend) -> tuple[str, ...]:
        """The names `backend` lists."""
        names: tuple[str, ...] = getattr(self, backend)
        return names

    def backends(self) -> tuple[SamplingBackend, ...]:
        """The backends that list the record, in `SAMPLING_BACKENDS` order."""
        return tuple(backend for backend in SAMPLING_BACKENDS if self.on(backend))


class Scope(StrictModel):
    """The cases a scoped entry holds for.

    Each field narrows the scope, and an empty field means every case. Fields combine with AND, and the values within
    one field with OR.
    """
    backends: tuple[BackendScope, ...] = ()
    """Backends it holds on."""
    base_models: tuple[ModelFamily, ...] = ()
    """Model families it holds for."""
    model_kinds: tuple[ModelKind, ...] = ()
    """Kinds of loaded model it holds for, such as `distilled` for a Turbo checkpoint or an LCM LoRA."""

    def overlaps(self, other: 'Scope') -> bool:
        """Whether some case falls in both scopes."""
        if not expand_backends(self.backends) & expand_backends(other.backends):
            return False
        for name in ('base_models', 'model_kinds'):
            mine, theirs = getattr(self, name), getattr(other, name)
            if mine and theirs and not set(mine) & set(theirs):
                return False
        return True


class UsageNote(Scope):
    """One piece of usage guidance no structured field expresses, with the cases it holds for."""
    id: RecordId
    """The note's id within its record, or within `notes.toml` for a shared note. Translations key on it."""
    text: str = Field(min_length=1, max_length=NOTE_MAX_CHARS)
    """One or two plain sentences."""

    @field_validator('text')
    @classmethod
    def _single_line(cls, value: str) -> str:
        return check_single_line(value)


class SharedNote(Scope):
    """A note several records repeat word for word, kept once in `notes.toml` and keyed there by its id."""
    text: str = Field(min_length=1, max_length=NOTE_MAX_CHARS)
    """One or two plain sentences."""

    @field_validator('text')
    @classmethod
    def _single_line(cls, value: str) -> str:
        return check_single_line(value)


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


SettingRange: TypeAlias = Annotated[tuple[float, ...], Field(min_length=2, max_length=2)]


class SettingBinding(StrictModel):
    """How one backend exposes a setting.

    A backend missing from `SamplingSetting.backends` has no way to change the setting. Fields left unset take the
    setting's own values.
    """
    name: str = ''
    """The option key or node input that sets it, or '' when the backend runs a fixed value (`default`)."""
    node: str = ''
    """ComfyUI only: the node class `name` is an input of, one of the record's `names.comfyui_nodes`. The KSampler
    exposes no sampler or scheduler settings."""
    shared: bool = False
    """True for a WebUI global option that several samplers or schedulers read, such as `eta_ancestral`."""
    ignored_names: tuple[str, ...] = ()
    """Option keys the backend lists for this setting but never passes on, so changing them has no effect."""
    default: Optional[Scalar] = None
    """This backend's default, or the fixed value it runs when `name` is ''. None means the setting's default."""
    range: Optional[SettingRange] = None
    """This backend's inclusive (minimum, maximum), or None for the setting's range."""
    unsupported_choices: tuple[Scalar, ...] = ()
    """`enum` choices the backend lists that fail with an error."""

    @model_validator(mode='after')
    def _node_needs_name(self) -> 'SettingBinding':
        if self.node and not self.name:
            raise ValueError('a binding with a node needs the input name')
        return self


class SamplingSetting(StrictModel):
    """One sampler or scheduler parameter, such as eta or Beta's alpha, with how each backend exposes it."""
    id: RecordId
    """The setting's id within its record. Translations and `Equivalent.settings` key on it."""
    label: str = Field(min_length=1, max_length=LABEL_MAX_CHARS)
    """Short title-case name for UI use."""
    summary: str = Field('', max_length=SUMMARY_MAX_CHARS)
    """One plain sentence, suited to a tooltip."""
    type: Literal['int', 'float', 'bool', 'enum']
    """The setting's value type."""
    default: Optional[Scalar] = None
    """Default value, or None when unrecorded."""
    range: Optional[SettingRange] = None
    """Inclusive (minimum, maximum) for a numeric setting, or None."""
    choices: Optional[tuple[Scalar, ...]] = None
    """Allowed values for an `enum` setting, or None."""
    backends: dict[BackendScope, SettingBinding] = {}
    """How each backend exposes it. A fork's own key takes precedence over `webui`."""

    @field_validator('label', 'summary')
    @classmethod
    def _single_line(cls, value: str) -> str:
        return check_single_line(value)

    def binding(self, backend: SamplingBackend) -> Optional[SettingBinding]:
        """The binding for `backend`, or None when it can't change the setting."""
        if backend in self.backends:
            return self.backends[backend]
        return self.backends.get('webui') if backend in WEBUI_FORKS else None


class Origin(StrictModel):
    """Where an algorithm first appeared: the paper or pull request that introduced it."""
    source: str
    """Id of the `sources.toml` entry for the paper or pull request."""
    year: int = Field(ge=1950, le=2100)
    """The year it appeared."""


class _Usage(StrictModel):
    """Usage fields samplers and schedulers share."""
    requires: Optional[ModelKind] = None
    """A model kind it needs to work at all, or None when any model works."""
    made_for: Optional[ModelKind] = None
    """A model kind it was named or tuned for, though it runs on others. None when it was made for none."""
    settings: tuple[SamplingSetting, ...] = ()
    """Its own parameters."""
    notes: tuple[UsageNote, ...] = ()
    """Guidance no structured field expresses."""
    shared_notes: tuple[RecordId, ...] = ()
    """Ids of `notes.toml` notes that also apply to it."""


class SamplerUsage(_Usage):
    """What to do differently with a sampler, structured so a client can warn, disable a control or offer a value.

    Each field holds wherever the record's `overrides` don't replace it.
    """
    ignores: tuple[IgnoredParameter, ...] = ()
    """`DiffusionParams` fields the sampler ignores, so a client can disable their controls."""
    steps: Optional[IntRange] = None
    """The step range the sampler needs, set only for a real operating range, such as LCM's. Per-step cost follows
    from `SamplerRecord.model_calls_per_step`."""
    cfg: Optional[FloatRange] = None
    """The CFG scale range the sampler needs, such as the low values distilled and CFG++ samplers want."""
    automatic_scheduler: Optional[RecordId] = None
    """The scheduler a WebUI fork runs for this sampler when the scheduler is Automatic. None means the `automatic`
    record's `fallbacks`."""


class SchedulerUsage(_Usage):
    """What to do differently with a scheduler."""


class Override(Scope):
    """Structured sampler values that replace the record's own in the cases the scope covers.

    Two overrides on one record whose scopes overlap may not set the same field, so their order never matters.
    """
    convergent: Optional[bool] = None
    """Replaces `SamplerRecord.convergent`."""
    ignores: Optional[tuple[IgnoredParameter, ...]] = None
    """Replaces `SamplerUsage.ignores`."""
    steps: Optional[IntRange] = None
    """Replaces `SamplerUsage.steps`."""
    cfg: Optional[FloatRange] = None
    """Replaces `SamplerUsage.cfg`."""
    automatic_scheduler: Optional[RecordId] = None
    """Replaces `SamplerUsage.automatic_scheduler`."""

    OVERRIDABLE: ClassVar[tuple[str, ...]] = ('convergent', 'ignores', 'steps', 'cfg', 'automatic_scheduler')

    def set_fields(self) -> tuple[str, ...]:
        """The fields this override replaces."""
        return tuple(name for name in self.OVERRIDABLE if getattr(self, name) is not None)

    @model_validator(mode='after')
    def _sets_something(self) -> 'Override':
        if not self.set_fields():
            raise ValueError('an override sets at least one field')
        return self


class Equivalent(Scope):
    """Another sampler, run with some settings or a scheduler, that gives the same results as this one."""
    sampler: RecordId
    """The other sampler's record id."""
    settings: dict[RecordId, Scalar] = {}
    """Setting id on `sampler` -> the value that makes it match."""
    scheduler: Optional[RecordId] = None
    """The scheduler it needs to match, for a sampler with a built-in schedule. None when any scheduler matches."""


class AutomaticFallback(Scope):
    """What the WebUI's Automatic scheduler runs for a sampler that sets no `automatic_scheduler`."""
    scheduler: RecordId
    """The scheduler's record id."""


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

    Each distinct algorithm is a record, and so is each variant of one (ancestral, SDE, CFG++, a backend's own port).
    A variant shares its family and lists the traits that set it apart, and no two records in a family list the same
    set of traits.
    """
    family: Optional[RecordId] = None
    """An id from `families.toml`, shared by every variant of one algorithm. Required past `stub`."""
    variant_traits: tuple[RecordId, ...] = ()
    """Ids from `variants.toml`: how it differs from its family's plain form. Empty for the plain form."""
    convergent: Optional[bool] = None
    """Whether the image settles as steps increase. Ancestral and SDE samplers add fresh noise every step and don't.
    Required past `stub`."""
    model_calls_per_step: Optional[int] = Field(None, ge=1)
    """Model evaluations on a typical step: 1 for most samplers, 2 for Heun, DPM2 and similar. For a sampler that
    ignores the step count, the calls per attempted step. Required past `stub`."""
    average_model_calls_per_step: Optional[float] = Field(None, gt=0)
    """Average calls per step over a run at default settings, set only where some steps cost more or less than
    `model_calls_per_step`."""
    usage: SamplerUsage = SamplerUsage()
    """What to do differently with it."""
    overrides: tuple[Override, ...] = ()
    """Values that differ by backend or model, replacing `convergent` or `usage` fields where their scope holds."""
    equivalents: tuple[Equivalent, ...] = ()
    """Other samplers that give the same results with some settings, in the cases each scope covers."""

    def _missing_past_stub(self) -> list[str]:
        return super()._missing_past_stub() + [
            name for name in ('family', 'convergent', 'model_calls_per_step') if getattr(self, name) is None]

    @field_validator('variant_traits')
    @classmethod
    def _unique_traits(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(value)) != len(value):
            raise ValueError('variant_traits repeats a trait')
        return value

    def average_cost(self) -> Optional[float]:
        """Model calls per step averaged over a run, or None when unrecorded."""
        if self.average_model_calls_per_step is not None:
            return self.average_model_calls_per_step
        return None if self.model_calls_per_step is None else float(self.model_calls_per_step)


class SchedulerRecord(_SamplingRecord):
    """One scheduler: how it spaces the noise levels a sampler steps through, and what it suits."""
    category: Optional[SchedulerCategory] = None
    """The group it sits in on an advanced-mode list. Required past `stub`."""
    usage: SchedulerUsage = SchedulerUsage()
    """What to do differently with it."""
    fallbacks: tuple[AutomaticFallback, ...] = ()
    """For the `automatic` category only: what it runs for a sampler with no `automatic_scheduler`. Scopes may not
    overlap."""

    def _missing_past_stub(self) -> list[str]:
        return super()._missing_past_stub() + (['category'] if self.category is None else [])

    @model_validator(mode='after')
    def _fallbacks_on_automatic(self) -> 'SchedulerRecord':
        if self.fallbacks and self.category != 'automatic':
            raise ValueError('only an automatic scheduler has fallbacks')
        return self


class FamilyRecord(StrictModel):
    """One sampler family from `families.toml`, keyed there by id: the group its records share on a list."""
    label: str = Field(min_length=1, max_length=LABEL_MAX_CHARS)
    """Short title-case name for a group header."""
    category: SamplerCategory
    """How its solver works: one model call per step, several, a multistep history, adaptive steps, or a sampler
    that runs another one chosen by a setting."""

    @field_validator('label')
    @classmethod
    def _single_line(cls, value: str) -> str:
        return check_single_line(value)


class VariantTrait(StrictModel):
    """One way a sampler differs from its family's plain form, from `variants.toml`, keyed there by id."""
    label: str = Field(min_length=1, max_length=LABEL_MAX_CHARS)
    """Short title-case name, suited to a toggle."""
    summary: str = Field(min_length=1, max_length=SUMMARY_MAX_CHARS)
    """One plain sentence saying what the trait changes."""

    @field_validator('label', 'summary')
    @classmethod
    def _single_line(cls, value: str) -> str:
        return check_single_line(value)


class Pairing(Scope):
    """A suggested sampler-scheduler pairing from `pairings.toml`, keyed there by id, recorded once."""
    sampler: RecordId
    """The sampler's record id."""
    scheduler: RecordId
    """The scheduler's record id."""
    note: str = Field('', max_length=NOTE_MAX_CHARS)
    """Why or when the pairing suits, or ''. Translations key on the pairing's id."""
    sources: tuple[str, ...] = Field(min_length=1)
    """Ids of the sources recommending it."""

    @field_validator('note')
    @classmethod
    def _single_line(cls, value: str) -> str:
        return check_single_line(value)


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
    'slower_steps': lambda record: isinstance(record, SamplerRecord) and (record.average_cost() or 1) > 1,
    'needs_distilled_model': lambda record: record.usage.requires == 'distilled',
    'for_distilled_models': lambda record: record.usage.made_for == 'distilled',
    'needs_flow_model': lambda record: record.usage.requires == 'flow',
    'ignores_steps': lambda record: isinstance(record, SamplerRecord) and 'steps' in record.usage.ignores,
}
"""Tag id -> whether a record's own traits give it that tag. Overrides don't count. Each key is a `derived` tag in
`tags.toml`."""


def derived_tags(record: SamplingRecord) -> tuple[str, ...]:
    """The derived tags a record's traits give it, in `DERIVED_TAG_RULES` order."""
    return tuple(tag for tag, rule in DERIVED_TAG_RULES.items() if rule(record))
