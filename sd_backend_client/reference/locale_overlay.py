"""Translated text for the reference records, read from per-locale overlay files.

An overlay file mirrors one English data file and holds only translations, each with a hash of the English it was
made from. A translation whose hash no longer matches is stale and isn't used, so a caller sees current text or
English, never a translation of something the record has stopped saying. `data/controlnet/README.md`, "Translations"
documents the file layout.

Every dataset shares this module. It finds the text through the `TranslatableText` fields and `TRANSLATION_KEY`s the
record models declare, so a new field or record kind needs no change here.
"""
import dataclasses
import hashlib
import re
import tomllib
from importlib.resources.abc import Traversable
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Iterator, Mapping, Optional, TypeAlias, TypeVar

from pydantic import Field, ValidationError

from sd_backend_client.reference.record_base import ReferenceDataError, StrictModel, TextRecord, Translatable, \
    load_toml

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

_ReferenceT = TypeVar('_ReferenceT', bound='DataclassInstance')
_StrictModelT = TypeVar('_StrictModelT', bound=StrictModel)

LOCALES_DIR = 'locales'
"""The folder in each dataset that holds one folder of overlays per locale."""

SOURCE_HASH_LENGTH = 12

TextPath: TypeAlias = tuple[str, ...]
"""Where a text sits in its record: field names, and an entry's key inside a list (`('parameters', 'low', 'label')`).
"""

_LOCALE = re.compile(r'(?P<language>[a-z]{2,3})(?:[_-](?P<region>[a-z]{2}|[0-9]{3}))?', re.IGNORECASE)


class TranslatedText(StrictModel):
    """One overlay entry: a translation and the English it was made from."""
    text: str = Field(min_length=1)
    """The translation."""
    source_hash: str = Field(pattern=rf'^[0-9a-f]{{{SOURCE_HASH_LENGTH}}}$')
    """`source_hash` of the English text it translates."""


def source_hash(english: str) -> str:
    """The hash an overlay entry stores for its English text. Only trailing whitespace is ignored.

    Changing this makes every existing translation stale.
    """
    normalized = '\n'.join(line.rstrip() for line in english.rstrip().split('\n'))
    return hashlib.sha256(normalized.encode('utf-8')).hexdigest()[:SOURCE_HASH_LENGTH]


def normalize_locale(locale: str) -> str:
    """The overlay folder name for a locale: `zh_CN` for `zh_CN`, `zh-CN` or `zh-cn`.

    Raises
    ------
    ValueError
        If `locale` isn't a language code with an optional region.
    """
    match = _LOCALE.fullmatch(locale)
    if match is None:
        raise ValueError(f'"{locale}" is not a locale: use a language code with an optional region, such as "de" or '
                         '"zh_CN"')
    language = match['language'].lower()
    return language if match['region'] is None else f'{language}_{match["region"].upper()}'


def locale_fallbacks(locale: str) -> tuple[str, ...]:
    """The locales whose overlays apply to `locale`, first choice first: itself, then its language alone."""
    normalized = normalize_locale(locale)
    language = normalized.partition('_')[0]
    return (normalized,) if normalized == language else (normalized, language)


def _keyed_entries(value: Any) -> dict[str, StrictModel]:
    """The entries of a record's list field that an overlay can address, by key.

    Entries sharing a key are left out, since a translation couldn't say which one it belongs to.
    """
    entries: dict[str, StrictModel] = {}
    repeated: set[str] = set()
    for entry in value if isinstance(value, tuple) else ():
        if isinstance(entry, StrictModel) and entry.TRANSLATION_KEY is not None:
            key = str(getattr(entry, entry.TRANSLATION_KEY))
            if key in entries:
                repeated.add(key)
            entries[key] = entry
    return {key: entry for key, entry in entries.items() if key not in repeated}


def translatable_texts(record: StrictModel) -> dict[TextPath, str]:
    """Every English text in `record` that an overlay can address, by path. Unset text is included as ''."""
    return dict(_walk_texts(record, ()))


def _walk_texts(record: StrictModel, path: TextPath) -> Iterator[tuple[TextPath, str]]:
    for name, info in type(record).model_fields.items():
        value = getattr(record, name)
        if any(isinstance(marker, Translatable) for marker in info.metadata):
            yield (*path, name), value
        elif isinstance(value, StrictModel):
            yield from _walk_texts(value, (*path, name))
        else:
            for key, entry in _keyed_entries(value).items():
                yield from _walk_texts(entry, (*path, name, key))


def replace_texts(record: _StrictModelT, texts: Mapping[TextPath, str]) -> _StrictModelT:
    """A copy of `record` with the text at each path replaced. Paths are `translatable_texts` keys.

    The copy isn't validated: the length limits on English text don't fit every script.
    """
    by_field: dict[str, dict[TextPath, str]] = {}
    for path, text in texts.items():
        by_field.setdefault(path[0], {})[path[1:]] = text
    update: dict[str, Any] = {}
    for name, inner in by_field.items():
        value = getattr(record, name)
        if () in inner:
            update[name] = inner[()]
        elif isinstance(value, StrictModel):
            update[name] = replace_texts(value, inner)
        else:
            by_entry: dict[str, dict[TextPath, str]] = {}
            for path, text in inner.items():
                by_entry.setdefault(path[0], {})[path[1:]] = text
            replaced = {id(entry): replace_texts(entry, by_entry[key])
                        for key, entry in _keyed_entries(value).items() if key in by_entry}
            update[name] = tuple(replaced.get(id(entry), entry) for entry in value)
    return record.model_copy(update=update)


def _read_entries(table: Mapping[str, Any], english: Mapping[TextPath, str], owner: str,
                  errors: list[str]) -> dict[TextPath, TranslatedText]:
    """The entries of one record's overlay table, appending an error for each that names no translatable text."""
    parents = {path[:length] for path in english for length in range(1, len(path))}
    entries: dict[TextPath, TranslatedText] = {}

    def read(value: Any, path: TextPath) -> None:
        where = f'{owner} [{".".join(path)}]'
        if path in english:
            try:
                entries[path] = TranslatedText.model_validate(value)
            except ValidationError as err:
                errors.append(f'{where}: {err}')
        elif path not in parents:
            errors.append(f'{where}: the English record has no translatable text here')
        elif not isinstance(value, dict):
            errors.append(f'{where}: must be a table')
        else:
            for key, inner in value.items():
                read(inner, (*path, key))

    for key, value in table.items():
        read(value, (key,))
    return entries


def _toml_table(entry: Traversable, owner: str, errors: list[str]) -> dict[str, Any]:
    try:
        return load_toml(entry)
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as err:
        errors.append(f'{owner}: {err}')
        return {}


def _record_tables(directory: Traversable, kinds: Mapping[str, Mapping[str, StrictModel]], owner: str,
                   errors: list[str]) -> Iterator[tuple[str, str, str, Any]]:
    """Each record's table in one locale's folder, as (kind, record id, the name errors use, table).

    A kind of `TextRecord`s has a folder with one file per record. Any other kind has one file, keyed by record id.
    """
    folders = {kind for kind, records in kinds.items()
               if any(isinstance(record, TextRecord) for record in records.values())}
    for entry in sorted(directory.iterdir(), key=lambda item: item.name):
        name = f'{owner}/{entry.name}'
        kind = entry.name.removesuffix('.toml')
        if entry.name in folders and entry.is_dir():
            for file in sorted(entry.iterdir(), key=lambda item: item.name):
                if file.name.endswith('.toml'):
                    file_name = f'{name}/{file.name}'
                    yield kind, file.name.removesuffix('.toml'), file_name, _toml_table(file, file_name, errors)
                else:
                    errors.append(f'{name}/{file.name}: not a .toml file')
        elif entry.name.endswith('.toml') and kind in kinds and kind not in folders:
            for record_id, table in _toml_table(entry, name, errors).items():
                yield kind, record_id, f'{name} [{record_id}]', table
        else:
            errors.append(f'{name}: matches no file or folder of English records')


def load_overlay(reference: 'DataclassInstance', directory: Traversable,
                 locale: str) -> dict[tuple[str, str], dict[TextPath, TranslatedText]]:
    """One locale's overlay entries, stale ones included, by (record kind, record id). Empty without overlays.

    Parameters
    ----------
    reference : dataclass
        The dataset's English records: a dataclass whose fields map ids to records, each field named for its data
        file or folder.
    directory : Traversable
        The dataset's folder, which holds `locales/`.
    locale : str
        The locale to read. Its fallbacks aren't.

    Raises
    ------
    ReferenceDataError
        If a file doesn't parse, or an entry names a record, field or list entry the English data doesn't have. The
        message lists every failure.
    """
    folder = directory / LOCALES_DIR / normalize_locale(locale)
    if not folder.is_dir():
        return {}
    kinds = _kinds(reference)
    errors: list[str] = []
    overlay: dict[tuple[str, str], dict[TextPath, TranslatedText]] = {}
    for kind, record_id, owner, table in _record_tables(folder, kinds, f'{LOCALES_DIR}/{folder.name}', errors):
        record = kinds[kind].get(record_id)
        if record is None:
            errors.append(f'{owner}: no English record "{record_id}"')
        elif not isinstance(table, dict):
            errors.append(f'{owner}: must be a table')
        else:
            overlay[kind, record_id] = _read_entries(table, translatable_texts(record), owner, errors)
    if errors:
        raise ReferenceDataError('\n'.join(errors))
    return overlay


def _kinds(reference: 'DataclassInstance') -> dict[str, Mapping[str, StrictModel]]:
    return {field.name: getattr(reference, field.name) for field in dataclasses.fields(reference)}


def localize(reference: _ReferenceT, directory: Traversable, locale: str) -> _ReferenceT:
    """A copy of a dataset with its text translated, or `reference` itself when no translation applies.

    Each text falls back on its own: the locale's current translation, then its language's, then English.

    Parameters
    ----------
    reference : dataclass
        The dataset's English records, as in `load_overlay`.
    directory : Traversable
        The dataset's folder, which holds `locales/`.
    locale : str
        The locale to translate to, in any form `normalize_locale` accepts.

    Raises
    ------
    ReferenceDataError
        If an overlay file is invalid, as in `load_overlay`.
    ValueError
        If `locale` isn't a locale.
    """
    overlays = [load_overlay(reference, directory, name) for name in locale_fallbacks(locale)]
    changed: dict[str, Mapping[str, StrictModel]] = {}
    for kind, records in _kinds(reference).items():
        localized = {record_id: _localize_record(record, [overlay.get((kind, record_id), {}) for overlay in overlays])
                     for record_id, record in records.items()}
        if any(localized[record_id] is not record for record_id, record in records.items()):
            changed[kind] = MappingProxyType(localized)
    return dataclasses.replace(reference, **changed) if changed else reference


def _localize_record(record: StrictModel, choices: list[dict[TextPath, TranslatedText]]) -> StrictModel:
    """`record` with each text taken from the first of `choices` whose translation of it is current."""
    if not any(choices):
        return record
    texts: dict[TextPath, str] = {}
    for path, english in translatable_texts(record).items():
        current = source_hash(english)
        translated: Optional[str] = next((choice[path].text for choice in choices
                                          if path in choice and choice[path].source_hash == current), None)
        if translated is not None:
            texts[path] = translated
    return replace_texts(record, texts) if texts else record
