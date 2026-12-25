"""Schema parts and loading helpers that every bundled reference dataset shares.

A dataset (`data/controlnet/`, `data/sampling/`, `data/parameters/`) is a folder of TOML records, one file per
record, plus a `sources.toml` of cited sources. This module holds the text tiers every record carries, the source
model, the scoped usage notes, and the loader that validates one folder of records; each dataset's own module adds
its record kinds. The text limits are the writing rules in `data/controlnet/README.md`, "Text tiers".
"""
import re
import tomllib
from dataclasses import dataclass
from importlib.resources.abc import Traversable
from typing import Annotated, ClassVar, Literal, Mapping, Optional, TypeAlias, TypeVar

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError, field_validator, \
    model_validator

LABEL_MAX_CHARS = 32
SUMMARY_MAX_CHARS = 160
# The README promises "~120 words" for the prose fields; the check allows some slack over that target.
PROSE_MAX_WORDS = 150

RecordId: TypeAlias = Annotated[str, StringConstraints(pattern=r'^[a-z0-9]+(_[a-z0-9]+)*$')]
ResearchStatus: TypeAlias = Literal['stub', 'drafted', 'verified']
ReferenceBackend: TypeAlias = Literal['webui', 'forge', 'comfyui']
Scalar: TypeAlias = str | int | float | bool

# Characters the writing rules exclude from every text field: em and en dashes.
FORBIDDEN_CHARACTERS = ('—', '–')

# The backend keys of a record's `names` table, in lookup order. `forge` covers Forge, reForge and Forge Neo.
BACKENDS: tuple[ReferenceBackend, ...] = ('webui', 'forge', 'comfyui')

_ModelT = TypeVar('_ModelT', bound=BaseModel)


@dataclass(frozen=True)
class Translatable:
    """Annotation marker: the field holds prose that a locale overlay may replace (`locale_overlay`)."""


TranslatableText: TypeAlias = Annotated[str, Translatable()]
"""Text shown to a user, which locale overlays can translate. Ids, names, file names and URLs stay plain `str`."""

# The longest `UsageNote.text`, or a dataset's other note text.
NOTE_MAX_CHARS = 240

ModelFamily: TypeAlias = Literal['sd15', 'sd2', 'sdxl', 'sd3', 'flux', 'anima']
ModelKind: TypeAlias = Literal['distilled', 'flow']
Server: TypeAlias = Literal['a1111', 'forge', 'reforge', 'forge_neo', 'comfyui']
"""One server the records tell apart. The four WebUI forks serve one API but differ in what some settings do."""
ServerScope: TypeAlias = Server | Literal['webui']
"""A backend in a scope or a setting binding. `webui` stands for every fork in `WEBUI_FORKS`."""

SERVERS: tuple[Server, ...] = ('a1111', 'forge', 'reforge', 'forge_neo', 'comfyui')
WEBUI_FORKS: tuple[Server, ...] = ('a1111', 'forge', 'reforge', 'forge_neo')


def expand_backends(backends: tuple[ServerScope, ...]) -> frozenset[Server]:
    """The backends a scope's `backends` covers, with `webui` expanded to every fork. Empty means all."""
    if not backends:
        return frozenset(SERVERS)
    expanded: set[Server] = set()
    for backend in backends:
        if backend == 'webui':
            expanded.update(WEBUI_FORKS)
        else:
            expanded.add(backend)
    return frozenset(expanded)


class StrictModel(BaseModel):
    """Base for every record model: frozen, unknown keys fail validation, and field docstrings become descriptions.

    Fields may start with `model_` (`model_kinds`): pydantic below 2.10 warns on any such name unless the protected
    namespaces are narrowed, and package imports must emit no warnings.
    """
    model_config = ConfigDict(extra='forbid', frozen=True, use_attribute_docstrings=True,
                              protected_namespaces=('model_validate', 'model_dump'))

    TRANSLATION_KEY: ClassVar[Optional[str]] = None
    """For a model held in a list, the field that names an entry in a locale overlay. None when it has no key."""


def check_single_line(value: str) -> str:
    """Return `value`, raising ValueError if it spans lines or has surrounding whitespace."""
    if '\n' in value:
        raise ValueError('must be a single line')
    if value != value.strip():
        raise ValueError('must not start or end with whitespace')
    return value


class TextRecord(StrictModel):
    """Fields every record kind shares: id, the four text tiers, sources and research status."""
    REQUIRED_PROSE: ClassVar[tuple[str, ...]] = ('summary', 'description', 'how_it_works')
    """Text fields a `drafted` or `verified` record must fill. A record kind may require fewer."""

    id: RecordId
    """Stable, backend-neutral snake_case id. Records reference each other by id."""
    label: TranslatableText = Field(min_length=1, max_length=LABEL_MAX_CHARS)
    """Short title-case name for UI use, with no trailing period."""
    summary: TranslatableText = Field('', max_length=SUMMARY_MAX_CHARS)
    """One plain sentence, suited to a tooltip. Empty on a `stub` record."""
    description: TranslatableText = ''
    """One or two paragraphs for artists: what it does and when to use it. Empty on a `stub` record."""
    how_it_works: TranslatableText = ''
    """One high-level paragraph on the mechanism, for curious readers. Empty on a `stub` record."""
    sources: tuple[str, ...] = ()
    """Ids of the dataset's `sources.toml` entries that back this record's claims."""
    research_status: ResearchStatus = 'stub'
    """`verified` records are fully sourced; `drafted` ones still have `open_questions`; `stub` ones lack prose."""
    open_questions: tuple[str, ...] = ()
    """Claims not yet settled by a source. Always empty on a `verified` record."""

    @field_validator('label', 'summary')
    @classmethod
    def _single_line(cls, value: str) -> str:
        return check_single_line(value)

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
    def _prose_required_past_stub(self) -> 'TextRecord':
        if self.research_status != 'stub':
            missing = [name for name in self.REQUIRED_PROSE if not getattr(self, name)]
            if missing:
                raise ValueError(f'a {self.research_status} record needs {", ".join(missing)}')
        return self


class Scope(StrictModel):
    """The cases a scoped entry holds for.

    Each field narrows the scope, and an empty field means every case. Fields combine with AND, and the values within
    one field with OR.
    """
    backends: tuple[ServerScope, ...] = ()
    """Backends it holds on."""
    base_models: tuple[ModelFamily, ...] = ()
    """Model families it holds for."""
    model_kinds: tuple[ModelKind, ...] = ()
    """Kinds of loaded model it holds for, such as `distilled` for a Turbo checkpoint or an LCM LoRA."""

    def holds(self, server: Server, base_model: ModelFamily, model_kinds: tuple[ModelKind, ...]) -> bool:
        """Whether one case falls in the scope: a server, the loaded model's family and every kind it is."""
        return (server in expand_backends(self.backends)
                and (not self.base_models or base_model in self.base_models)
                and (not self.model_kinds or not set(model_kinds).isdisjoint(self.model_kinds)))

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
    TRANSLATION_KEY: ClassVar[Optional[str]] = 'id'

    id: RecordId
    """The note's id within its record, or within its dataset's `notes.toml` for a shared note.

    Translations key on it.
    """
    text: TranslatableText = Field(min_length=1, max_length=NOTE_MAX_CHARS)
    """One or two plain sentences."""

    @field_validator('text')
    @classmethod
    def _single_line(cls, value: str) -> str:
        return check_single_line(value)


class Setting(StrictModel):
    """One tool-specific parameter, with its name on each backend that has it."""
    TRANSLATION_KEY: ClassVar[Optional[str]] = 'id'

    id: RecordId
    """The setting's id within its record."""
    label: TranslatableText = Field(min_length=1, max_length=LABEL_MAX_CHARS)
    """Short title-case name for UI use."""
    summary: TranslatableText = Field('', max_length=SUMMARY_MAX_CHARS)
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


class SourceRecord(StrictModel):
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


def verified_status_errors(owner: str, record: TextRecord, sources: Mapping[str, SourceRecord]) -> list[str]:
    """A `verified` record's problems: open questions left, or no non-tutorial source. `owner` prefixes each."""
    if record.research_status != 'verified':
        return []
    errors: list[str] = []
    if record.open_questions:
        errors.append(f'{owner}: verified, but has open_questions')
    if not any(sources[ref].kind != 'tutorial' for ref in record.sources if ref in sources):
        errors.append(f'{owner}: verified, but has no non-tutorial source')
    return errors


def forbidden_character_errors(owner: str, entry: BaseModel) -> list[str]:
    """One error per `FORBIDDEN_CHARACTERS` entry found anywhere in `entry`'s text. `owner` prefixes each."""
    text = entry.model_dump_json()
    return [f'{owner}: contains {character!r}; use ASCII hyphens'
            for character in FORBIDDEN_CHARACTERS if character in text]


class ReferenceDataError(RuntimeError):
    """One or more reference data files failed to parse or validate. The message lists every failure."""


def load_toml(entry: Traversable) -> dict:
    """Parse one TOML file."""
    return tomllib.loads(entry.read_text(encoding='utf-8'))


def load_record_dir(directory: Traversable, model: type[_ModelT], errors: list[str]) -> dict[str, _ModelT]:
    """Every record in one kind's directory, by id, appending each failure to `errors`.

    A file's name must be its record's `id`.
    """
    records: dict[str, _ModelT] = {}
    entries = sorted((entry for entry in directory.iterdir() if entry.name.endswith('.toml')),
                     key=lambda entry: entry.name)
    for entry in entries:
        relative = f'{directory.name}/{entry.name}'
        try:
            record = model.model_validate(load_toml(entry))
        except (OSError, tomllib.TOMLDecodeError, ValidationError) as err:
            errors.append(f'{relative}: {err}')
            continue
        record_id = getattr(record, 'id')
        if record_id != entry.name.removesuffix('.toml'):
            errors.append(f'{relative}: id "{record_id}" does not match the file name')
            continue
        records[record_id] = record
    return records


def load_keyed_file(entry: Traversable, model: type[_ModelT], errors: list[str]) -> dict[str, _ModelT]:
    """Every top-level table in one TOML file, validated as `model` and keyed by table name.

    Used for files that hold many small records, such as `sources.toml`. Failures are appended to `errors`.
    """
    records: dict[str, _ModelT] = {}
    try:
        tables = load_toml(entry)
    except (OSError, tomllib.TOMLDecodeError) as err:
        errors.append(f'{entry.name}: {err}')
        return records
    for key, table in tables.items():
        try:
            records[key] = model.model_validate(table)
        except ValidationError as err:
            errors.append(f'{entry.name} [{key}]: {err}')
    return records
