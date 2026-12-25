"""The bundled parameter reference data loads, links up and covers every generation parameter and default upscaler.

The schema is `sd_backend_client/reference/parameter_records.py` and the checks, field coverage included, are in
`scripts/parameter_data.py`; this file runs them, and checks that they catch what they are meant to. It also checks the
upscaler records against `fixtures/recorded/`, so a new recording with an unknown upscaler fails here.
"""
import dataclasses
import json
from typing import Optional

import pytest
from pydantic import ValidationError

from sd_backend_client.api.shared_data.api_datatypes import DiffusionUpscalingParams
from sd_backend_client.reference.parameter_records import ParameterRecord, UpscalerRecord
from sd_backend_client.reference.record_base import ReferenceDataError, expand_backends
from sd_backend_client.reference.parameter_reference import ParameterReference, load_records, parameter_reference

from .recorded_replay import RECORDED_DIR
from .script_import import load_script

parameter_data = load_script('parameter_data')

STUB = {'id': 'x', 'label': 'X', 'applies_to': ['txt2img'], 'backends': ['webui'],
        'names': {'library': ['DiffusionParams.steps']}}
UPSCALER = {'id': 'x', 'label': 'X', 'backends': ['webui'],
            'variants': [{'id': 'a', 'label': 'A', 'summary': 'S.', 'names': ['A 4x']}]}
# Names a WebUI server lists that are not an upscaler: the no-op entry.
NOT_UPSCALERS = {'None'}


@pytest.fixture(scope='module', name='data')
def fixture_data():
    """Every record, loaded once."""
    return load_records()


def _with(data: ParameterReference, **records: ParameterRecord) -> ParameterReference:
    """`data` with some records replaced or added."""
    return dataclasses.replace(data, parameters={**data.parameters, **records})


def test_every_file_loads(data):
    """Every file parses into its model, and the cached loader returns the same data."""
    assert data.parameters
    assert parameter_reference().parameters.keys() == data.parameters.keys()


@pytest.mark.parametrize('check', ['coverage_errors', 'value_errors', 'reference_errors', 'status_errors',
                                   'text_errors', 'upscaler_name_errors'])
def test_cross_record_checks_pass(data, check):
    """Each check in `scripts/parameter_data.py` finds nothing."""
    assert getattr(parameter_data, check)(data) == []


def test_new_field_without_a_record_is_reported(data):
    """A field added to a covered model fails coverage until a record names it or it is listed as plumbing."""

    class GrownUpscalingParams(DiffusionUpscalingParams):
        """`DiffusionUpscalingParams` with a new field."""
        sharpness: Optional[float] = None

    models = (*parameter_data.COVERED_MODELS, GrownUpscalingParams)
    assert parameter_data.coverage_errors(data, models) == [
        'GrownUpscalingParams.sharpness: no record names it, and it is not listed as plumbing']
    plumbing = {**parameter_data.PLUMBING, 'GrownUpscalingParams.sharpness': 'test'}
    assert parameter_data.coverage_errors(data, models, plumbing) == []


def test_coverage_reports_unknown_duplicate_and_plumbing_names(data):
    """A record naming a missing field, a field two records name, and a named plumbing field are each reported."""
    record = ParameterRecord.model_validate({
        **STUB, 'id': 'extra',
        'names': {'library': ['DiffusionParams.steps', 'DiffusionParams.nope', 'DiffusionParams.mask']}})
    assert parameter_data.coverage_errors(_with(data, extra=record)) == [
        'parameters/extra: names.library names unknown field "DiffusionParams.nope"',
        'DiffusionParams.steps: named by several records: steps, extra',
        'DiffusionParams.mask: listed as plumbing, but named by extra']


def test_soft_inpainting_keys_are_covered():
    """Each backend's soft inpainting settings are covered as keys of `soft_inpainting_params`."""
    paths = parameter_data.covered_paths()
    assert 'DiffusionParams.soft_inpainting_params.schedule_bias' in paths
    assert 'DiffusionParams.soft_inpainting_params.strength' in paths


def test_values_must_match_a_fixed_choice_field(data):
    """`values` on a record naming an enum or Literal field must list exactly its choices."""
    record = data.parameters['redraw_mode']
    trimmed = record.model_copy(update={'values': record.values[:2]})
    assert parameter_data.value_errors(_with(data, redraw_mode=trimmed)) == [
        "parameters/redraw_mode: values ['Linear', 'Chess'] do not match DiffusionUpscalingParams.redraw_mode's "
        "choices ['Linear', 'Chess', 'None']"]


def test_enum_values_use_member_names(data):
    """An enum field's values are keyed by member name."""
    assert [value.value for value in data.parameters['inpainting_fill'].values] == [
        'FILL', 'ORIGINAL', 'LATENT_NOISE', 'LATENT_NOTHING']


def test_related_links_must_resolve_and_be_mutual(data):
    """A `related` id that doesn't exist, or a link the other record doesn't return, is reported."""
    unlinked = {record_id: record.model_copy(update={'related': ()}) for record_id, record in data.parameters.items()}
    unlinked['steps'] = data.parameters['steps'].model_copy(update={'related': ('cfg_scale', 'nope')})
    assert parameter_data.reference_errors(_with(data, **unlinked)) == [
        'parameters/steps: related names "cfg_scale", which does not name it back',
        'parameters/steps: related names unknown id "nope"']


@pytest.mark.parametrize('bad, message', [
    ({'values': [{'value': 'a', 'label': 'A'}, {'value': 'a', 'label': 'B'}]}, 'values repeats a'),
    ({'usage': {'notes': [{'id': 'n', 'text': 'T.'}, {'id': 'n', 'text': 'U.'}]}}, 'usage.notes repeats n'),
    ({'related': ['x']}, 'related names the record itself'),
    ({'names': {'library': ['steps']}}, 'String should match pattern'),
    ({'names': {'library': ['DiffusionParams.steps'], 'comfyui': ['KSampler']}}, 'String should match pattern'),
    ({'applies_to': []}, 'at least 1 item'),
    ({'values': [{'value': 'a', 'label': 'A', 'description': 'word ' * 151}]}, 'over 150 words'),
    ({'values': [{'value': 'a', 'label': 'A', 'summary': 'Two\nlines.'}]}, 'single line'),
    ({'research_status': 'drafted', 'summary': 'S.', 'description': 'D.', 'how_it_works': 'H.',
      'values': [{'value': 'a', 'label': 'A'}]}, 'needs a summary on values a'),
])
def test_invalid_records_are_rejected(bad, message):
    """Duplicate keys, a self link, malformed names, no context, and unsummarized values past `stub` fail."""
    with pytest.raises(ValidationError, match=message):
        ParameterRecord.model_validate({**STUB, **bad})


def test_notes_take_a_context_scope():
    """A note can be scoped to kinds of generation, alongside the shared scope fields."""
    record = ParameterRecord.model_validate({**STUB, 'usage': {'notes': [
        {'id': 'n', 'text': 'Text.', 'contexts': ['inpaint'], 'base_models': ['sdxl'], 'backends': ['webui']}]}})
    assert record.usage.notes[0].contexts == ('inpaint',)


def test_values_need_a_summary_only_past_stub():
    """A `stub` record's values may leave `summary` empty; a `drafted` one's values with summaries pass."""
    stub = ParameterRecord.model_validate({**STUB, 'values': [{'value': 'a', 'label': 'A'}]})
    assert stub.values[0].summary == ''
    drafted = ParameterRecord.model_validate({
        **STUB, 'research_status': 'drafted', 'summary': 'S.', 'description': 'D.', 'how_it_works': 'H.',
        'values': [{'value': 'a', 'label': 'A', 'summary': 'S.', 'description': 'When to pick it.'}]})
    assert drafted.values[0].description == 'When to pick it.'


def test_invalid_record_files_are_reported(tmp_path):
    """A record file that fails validation or doesn't match its file name stops the load, naming the file."""
    (tmp_path / 'parameters').mkdir()
    (tmp_path / 'upscalers').mkdir()
    (tmp_path / 'sources.toml').write_text('', encoding='utf-8')
    (tmp_path / 'parameters' / 'steps.toml').write_text('id = "other"\nlabel = "Steps"\n', encoding='utf-8')
    with pytest.raises(ReferenceDataError, match='parameters/steps.toml'):
        load_records(tmp_path)


def test_recorded_upscalers_have_records(data):
    """Every upscaler a recorded WebUI server lists belongs to a researched record that names that server.

    ComfyUI lists the user's own model files, which no record claims.
    """
    recorded = set()
    for path in sorted(RECORDED_DIR.glob('*.json')):
        responses = json.loads(path.read_text(encoding='utf-8'))['responses']
        recorded.update((path.stem, entry['name']) for entry in responses.get('/sdapi/v1/upscalers', ()))
    known = {(backend, name) for record in data.upscalers.values() if record.research_status != 'stub'
             for backend in expand_backends(record.backends) for variant in record.variants for name in variant.names}
    assert {fork for fork, _ in recorded} == {'a1111', 'forge', 'reforge', 'forge_neo'}
    assert sorted((fork, name) for fork, name in recorded - known if name not in NOT_UPSCALERS) == []


def test_upscaler_name_in_two_records_is_reported(data):
    """A name that two upscaler records claim is reported."""
    extra = UpscalerRecord.model_validate({**UPSCALER, 'variants': [{**UPSCALER['variants'][0], 'names': ['LDSR']}]})
    changed = dataclasses.replace(data, upscalers={**data.upscalers, 'x': extra})
    assert parameter_data.upscaler_name_errors(changed) == [
        'upscaler name "LDSR": claimed by several records: ldsr, x']


def test_upscaler_sources_are_checked(data):
    """An upscaler record citing an unknown source is reported, like a parameter record."""
    changed = data.upscalers['ldsr'].model_copy(update={'sources': ('nope',)})
    assert parameter_data.reference_errors(dataclasses.replace(data, upscalers={'ldsr': changed})) == [
        'upscalers/ldsr: sources names unknown id "nope"']


@pytest.mark.parametrize('bad, message', [
    ({'variants': []}, 'at least 1 item'),
    ({'variants': UPSCALER['variants'] * 2}, 'variants repeats a'),
    ({'variants': [*UPSCALER['variants'], {**UPSCALER['variants'][0], 'id': 'b'}]}, 'variants.names repeats A 4x'),
    ({'variants': [{**UPSCALER['variants'][0], 'summary': 'Two\nlines.'}]}, 'single line'),
    ({'usage': {'notes': [{'id': 'n', 'text': 'T.'}, {'id': 'n', 'text': 'U.'}]}}, 'usage.notes repeats n'),
])
def test_invalid_upscaler_records_are_rejected(bad, message):
    """No variants, repeated variant ids, names or notes, and multi-line text fail validation."""
    with pytest.raises(ValidationError, match=message):
        UpscalerRecord.model_validate({**UPSCALER, **bad})
