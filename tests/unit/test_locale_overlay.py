"""Locale overlays replace the reference records' text field by field, and fall back to English everywhere else.

No translation ships yet, so these tests write small overlays into a temporary folder and apply them to the bundled
English records. They also hold every record model to declaring which of its text can be translated.
"""
import types
from pathlib import Path
from typing import Annotated, Any, Iterator, Union, get_args, get_origin

import pytest
from pydantic import BaseModel

from sd_backend_client.reference import controlnet_reference, parameter_reference, sampling_reference
from sd_backend_client.reference.controlnet_records import ControlNetModelRecord, ControlTypeRecord, \
    PreprocessorRecord
from sd_backend_client.reference.locale_overlay import LOCALES_DIR, load_overlay, locale_fallbacks, localize, \
    normalize_locale, source_hash, translatable_texts
from sd_backend_client.reference.parameter_records import ParameterRecord
from sd_backend_client.reference.record_base import ReferenceDataError, SourceRecord, TextRecord, Translatable
from sd_backend_client.reference.sampling_records import SamplerFamily, SamplerRecord, SamplingCategory, \
    SamplingPairing, SamplingTag, SchedulerRecord, SharedNote, VariantTrait

DATASETS = {
    'controlnet': (controlnet_reference.controlnet_reference, controlnet_reference.data_dir,
                   controlnet_reference.localized_reference),
    'sampling': (sampling_reference.sampling_reference, sampling_reference.data_dir,
                 sampling_reference.localized_reference),
    'parameters': (parameter_reference.parameter_reference, parameter_reference.data_dir,
                   parameter_reference.localized_reference),
}

RECORD_MODELS = (ControlTypeRecord, PreprocessorRecord, ControlNetModelRecord, SamplerRecord, SchedulerRecord,
                 SamplerFamily, VariantTrait, SamplingPairing, SamplingTag, SharedNote, SamplingCategory,
                 ParameterRecord, SourceRecord)

# Every free-form `str` field that isn't prose for a user: names, files, links, values and research notes. A
# pattern-constrained string, such as a record id, needs no entry.
UNTRANSLATED = {
    'TextRecord.sources', 'TextRecord.open_questions',
    'SourceRecord.title', 'SourceRecord.url', 'SourceRecord.project', 'SourceRecord.commit', 'SourceRecord.path',
    'Setting.names', 'Setting.default', 'Setting.choices',
    'BackendNames.webui', 'BackendNames.forge', 'BackendNames.comfyui',
    'AnnotatorFile.filename', 'AnnotatorFile.source_url',
    'PreprocessorRecord.name_parameters',
    'ModelFile.filename', 'ModelFile.also_seen_as', 'ModelFile.source_url',
    'ControlNetModelRecord.trainer', 'ControlNetModelRecord.license', 'ControlNetModelRecord.homepage',
    'SamplingNames.a1111', 'SamplingNames.forge', 'SamplingNames.reforge', 'SamplingNames.forge_neo',
    'SamplingNames.comfyui', 'SamplingNames.comfyui_nodes',
    'SettingBinding.name', 'SettingBinding.node', 'SettingBinding.ignored_names', 'SettingBinding.default',
    'SettingBinding.unsupported_choices',
    'SamplingSetting.default', 'SamplingSetting.choices',
    'SamplingOrigin.source', 'SamplerEquivalent.settings', '_SamplingRecord.tier_sources', 'SamplingPairing.sources',
    'ParameterNames.webui', 'ParameterValue.value',
}

# Translatable text no overlay can address until #222 gives its list entries a key.
UNADDRESSABLE = {'ControlNetModelRecord.strengths', 'ControlNetModelRecord.weaknesses',
                 'ControlNetModelRecord.good_for', 'ControlTypeUse.title', 'ControlTypeUse.description'}


def _strings(annotation: Any, metadata: tuple[Any, ...] = ()) -> Iterator[tuple[Any, ...]]:
    """The metadata of each `str` inside a type annotation."""
    if annotation is str:
        yield metadata
    elif get_origin(annotation) is Annotated:
        yield from _strings(annotation.__origin__, annotation.__metadata__)
    elif get_origin(annotation) in (tuple, dict, Union, types.UnionType):
        for argument in get_args(annotation):
            yield from _strings(argument)


def _models(annotation: Any) -> Iterator[type[BaseModel]]:
    """The record models inside a type annotation."""
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        yield annotation
    for argument in get_args(annotation):
        yield from _models(argument)


def _string_fields(model: type[BaseModel], addressable: bool = True) -> Iterator[tuple[str, tuple[Any, ...], bool]]:
    """Each `str` in a model and the models it holds: the `Class.field` defining it, its metadata, and whether an
    overlay path reaches it."""
    for name, info in model.model_fields.items():
        owner = [base for base in model.__mro__ if name in getattr(base, 'model_fields', {})][-1]
        nested = info.annotation is not str
        for metadata in _strings(info.annotation, tuple(info.metadata)):
            yield f'{owner.__name__}.{name}', metadata, addressable and not nested
        for inner in _models(info.annotation):
            in_list = get_origin(info.annotation) is tuple
            reached = inner is info.annotation or (in_list and getattr(inner, 'TRANSLATION_KEY') is not None)
            yield from _string_fields(inner, addressable and reached)


def _is_translatable(metadata: tuple[Any, ...]) -> bool:
    return any(isinstance(marker, Translatable) for marker in metadata)


def _write(root: Path, file: str, *entries: tuple[str, str, str]) -> None:
    """Write an overlay file of (table path, translation, English) entries under `root/locales/`."""
    path = root / LOCALES_DIR / file
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(f'[{table}]\ntext = "{text}"\nsource_hash = "{source_hash(english)}"\n'
                            for table, text, english in entries), encoding='utf-8')


@pytest.fixture(scope='module', name='controlnet')
def fixture_controlnet():
    """The bundled English ControlNet records."""
    return controlnet_reference.controlnet_reference()


@pytest.fixture(scope='module', name='sampling')
def fixture_sampling():
    """The bundled English sampling records."""
    return sampling_reference.sampling_reference()


def test_every_string_field_is_classified():
    """A new `str` field on a record model is marked `TranslatableText` or listed in `UNTRANSLATED`."""
    plain = {name for model in RECORD_MODELS for name, metadata, _ in _string_fields(model)
             if not _is_translatable(metadata) and not any(getattr(item, 'pattern', None) for item in metadata)}
    assert plain == UNTRANSLATED


def test_every_translatable_field_is_addressable():
    """Overlays can reach every translatable field but those waiting on #222."""
    unreachable = {name for model in RECORD_MODELS for name, metadata, addressable in _string_fields(model)
                   if _is_translatable(metadata) and not addressable}
    assert unreachable == UNADDRESSABLE


def test_record_models_cover_every_dataset():
    """`RECORD_MODELS` lists the model of every record the datasets hold."""
    held = {type(record) for load, _, _ in DATASETS.values() for records in vars(load()).values()
            for record in records.values()}
    assert held == set(RECORD_MODELS)


def test_repeated_list_keys_are_known(controlnet, sampling):
    """Entries sharing a key can't be translated, so a new repeat fails here."""
    repeated = set()

    def check(record: BaseModel, owner: str) -> None:
        for name in type(record).model_fields:
            value = getattr(record, name)
            entries = value if isinstance(value, tuple) else (value,)
            keys = [str(getattr(entry, entry.TRANSLATION_KEY)) for entry in entries
                    if getattr(entry, 'TRANSLATION_KEY', None)]
            repeated.update(f'{owner}.{name}.{key}' for key in keys if keys.count(key) > 1)
            for entry in entries:
                if isinstance(entry, BaseModel):
                    check(entry, f'{owner}.{name}')

    for reference in (controlnet, sampling, parameter_reference.parameter_reference()):
        for records in vars(reference).values():
            for record_id, record in records.items():
                check(record, record_id)
    assert repeated == {'seg_ufade20k.hardware.files.upernet_global_small.pth'}


@pytest.mark.parametrize('dataset', DATASETS)
def test_bundled_overlays_load(dataset):
    """Every shipped overlay is in a folder a lookup can find, and names only text the records have."""
    load, data_dir, _ = DATASETS[dataset]
    locales = data_dir() / LOCALES_DIR
    for folder in locales.iterdir() if locales.is_dir() else ():
        assert folder.name == normalize_locale(folder.name)
        load_overlay(load(), data_dir(), folder.name)


@pytest.mark.parametrize('dataset', DATASETS)
def test_locale_without_overlays_is_english(dataset):
    """A locale nobody has translated returns the English records, and spellings of a locale share one copy."""
    load, _, localized = DATASETS[dataset]
    assert localized('tlh') == load()
    assert localized('tlh-KX') is localized('tlh_KX')


def test_empty_locale_is_english(tmp_path, controlnet):
    """A locale folder with nothing in it changes nothing."""
    (tmp_path / LOCALES_DIR / 'zh_CN').mkdir(parents=True)
    assert localize(controlnet, tmp_path, 'zh_CN') is controlnet


def test_translates_nested_and_keyed_text(tmp_path, controlnet):
    """Text is replaced at the top of a record, in a nested table and in a keyed list entry, and nowhere else."""
    control_type = controlnet.control_types['canny']
    preprocessor = controlnet.preprocessors['canny']
    setting = preprocessor.parameters[1]
    _write(tmp_path, 'zh_CN/control_types/canny.toml', ('summary', '摘要', control_type.summary),
           ('choosing.guide', '指南', control_type.choosing.guide))
    _write(tmp_path, 'zh_CN/preprocessors/canny.toml', (f'parameters.{setting.id}.label', '标签', setting.label))

    localized = localize(controlnet, tmp_path, 'zh-CN')

    result = localized.control_types['canny']
    assert (result.summary, result.choosing.guide) == ('摘要', '指南')
    assert result.model_copy(update={'summary': control_type.summary, 'choosing': control_type.choosing}) \
        == control_type
    parameters = localized.preprocessors['canny'].parameters
    assert parameters[1].label == '标签'
    assert [entry.id for entry in parameters] == [entry.id for entry in preprocessor.parameters]
    assert parameters[0] is preprocessor.parameters[0]
    assert localized.control_types['depth'] is controlnet.control_types['depth']
    assert localized.models is controlnet.models
    assert controlnet.control_types['canny'].summary != '摘要'


def test_translates_file_entries_by_file_name(tmp_path, controlnet):
    """A quoted file name, dots included, addresses a model's `files` entry."""
    record = next(record for record in controlnet.models.values() if any(file.variant for file in record.files))
    file = next(file for file in record.files if file.variant)
    _write(tmp_path, f'zh_CN/models/{record.id}.toml', (f'files."{file.filename}".variant', '变体', file.variant))
    localized = localize(controlnet, tmp_path, 'zh_CN').models[record.id]
    assert [entry.variant for entry in localized.files] == [
        '变体' if entry is file else entry.variant for entry in record.files]


def test_entries_sharing_a_key_stay_english(tmp_path, controlnet):
    """A translation that could belong to either of two list entries fails instead of landing on one of them."""
    name = 'upernet_global_small.pth'
    file = controlnet.preprocessors['seg_ufade20k'].hardware.files[0]
    assert file.filename == name
    _write(tmp_path, 'zh_CN/preprocessors/seg_ufade20k.toml', (f'hardware.files."{name}".variant', '1', file.variant))
    with pytest.raises(ReferenceDataError, match='no translatable text'):
        localize(controlnet, tmp_path, 'zh_CN')


def test_translates_keyed_files(tmp_path, sampling):
    """A file of many small records has one overlay file, keyed by record id."""
    tag_id, tag = next(iter(sampling.tags.items()))
    note_id, note = next(iter(sampling.notes.items()))
    _write(tmp_path, 'zh_CN/tags.toml', (f'{tag_id}.label', '标签', tag.label))
    _write(tmp_path, 'zh_CN/notes.toml', (f'{note_id}.text', '注释', note.text))
    localized = localize(sampling, tmp_path, 'zh_CN')
    assert localized.tags[tag_id].label == '标签'
    assert localized.tags[tag_id].summary == tag.summary
    assert localized.notes[note_id].text == '注释'


def test_falls_back_field_by_field(tmp_path, controlnet):
    """Each field takes the exact locale's current text, then the language's, then English."""
    record = controlnet.control_types['canny']
    _write(tmp_path, 'zh_CN/control_types/canny.toml', ('label', 'zh_CN label', record.label),
           ('summary', 'stale', 'Older English.'), ('description', 'stale', 'Older English.'))
    _write(tmp_path, 'zh/control_types/canny.toml', ('label', 'zh label', record.label),
           ('summary', 'zh summary', record.summary))
    localized = localize(controlnet, tmp_path, 'zh_CN').control_types['canny']
    assert localized.label == 'zh_CN label'
    assert localized.summary == 'zh summary'
    assert localized.description == record.description
    assert localized.how_it_works == record.how_it_works
    assert localize(controlnet, tmp_path, 'zh').control_types['canny'].label == 'zh label'


@pytest.mark.parametrize('file, table, message', [
    ('control_types/no_such_type.toml', 'summary', 'no English record "no_such_type"'),
    ('control_types/canny.toml', 'sumary', r'\[sumary\]: the English record has no translatable text'),
    ('control_types/canny.toml', 'id', r'\[id\]: the English record has no translatable text'),
    ('preprocessors/canny.toml', 'parameters.no_such_setting.label', 'no translatable text'),
    ('control_type/canny.toml', 'summary', 'control_type: matches no file or folder'),
    ('control_types.toml', 'canny.summary', 'control_types.toml: matches no file or folder'),
    ('sources.toml', 'controlnet_paper.title', 'sources.toml'),
])
def test_orphan_overlay_fails(tmp_path, controlnet, file, table, message):
    """An overlay entry for a record, field or list entry the English doesn't have fails the load."""
    _write(tmp_path, f'zh_CN/{file}', (table, 'text', 'English'))
    with pytest.raises(ReferenceDataError, match=message):
        localize(controlnet, tmp_path, 'zh_CN')


@pytest.mark.parametrize('content, message', [
    ('summary = "text"', r'\[summary\]'),
    ('[summary]\ntext = "text"', 'source_hash'),
    ('[summary]\ntext = ""\nsource_hash = "0123456789ab"', 'text'),
    ('choosing = "text"', r'\[choosing\]: must be a table'),
    ('summary = ', 'canny.toml'),
])
def test_malformed_overlay_fails(tmp_path, controlnet, content, message):
    """An entry without its text or hash, or a file that isn't TOML, fails the load."""
    _write(tmp_path, 'zh_CN/control_types/canny.toml')
    (tmp_path / LOCALES_DIR / 'zh_CN/control_types/canny.toml').write_text(content, encoding='utf-8')
    with pytest.raises(ReferenceDataError, match=message):
        localize(controlnet, tmp_path, 'zh_CN')


def test_every_failure_is_listed(tmp_path, controlnet):
    """One load reports every bad entry, including stray files and records that aren't tables."""
    _write(tmp_path, 'zh_CN/control_types/canny.toml', ('one', 'text', ''), ('two', 'text', ''))
    (tmp_path / LOCALES_DIR / 'zh_CN/control_types/notes.txt').write_text('', encoding='utf-8')
    (tmp_path / LOCALES_DIR / 'zh_CN/sources.toml').write_text(
        f'{next(iter(controlnet.sources))} = 1', encoding='utf-8')
    with pytest.raises(ReferenceDataError) as error:
        localize(controlnet, tmp_path, 'zh_CN')
    for expected in ('[one]', '[two]', 'notes.txt: not a .toml file', 'must be a table'):
        assert expected in str(error.value)


def test_source_hash_changes_with_any_visible_edit():
    """Trailing whitespace is ignored. Every other edit makes a translation stale."""
    english = 'First line.\nSecond line.'
    # Pinned: a new algorithm or length would make every shipped translation stale.
    assert source_hash('Canny') == 'f4df1610b479'
    assert source_hash('First line. \nSecond line.\n') == source_hash(english)
    edits = ('First line. Second line.', 'first line.\nSecond line.', 'First line.\n\nSecond line.',
             'First  line.\nSecond line.', ' First line.\nSecond line.')
    assert len({source_hash(text) for text in (english, *edits)}) == len(edits) + 1


def test_locale_forms():
    """Hyphens and any letter case map to one folder name, and the language alone is the only fallback."""
    assert {normalize_locale(form) for form in ('zh_CN', 'zh-CN', 'zh-cn', 'ZH_cn')} == {'zh_CN'}
    assert locale_fallbacks('es-419') == ('es_419', 'es')
    assert locale_fallbacks('de') == ('de',)
    for invalid in ('', 'chinese', 'zh_', '../zh', 'zh_CN\n'):
        with pytest.raises(ValueError, match='not a locale'):
            normalize_locale(invalid)


def test_text_paths_include_unset_text(controlnet):
    """An overlay may outlive its English text: the path stays valid, and the entry is stale."""
    texts = translatable_texts(controlnet.preprocessors['canny'])
    assert texts[('hardware', 'speed')] == controlnet.preprocessors['canny'].hardware.speed
    assert all(isinstance(text, str) for text in texts.values())


def test_text_tiers_are_translatable():
    """The tiers every record carries are marked."""
    marked = {name for name, metadata, _ in _string_fields(TextRecord) if _is_translatable(metadata)}
    assert marked == {'TextRecord.label', 'TextRecord.summary', 'TextRecord.description', 'TextRecord.how_it_works'}
