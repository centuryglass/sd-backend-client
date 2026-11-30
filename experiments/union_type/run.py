"""Issue #192 experiment: does passing a control type to a union ControlNet change its output on ComfyUI?

Throwaway tooling for the experiment branch, not for merging. The library has no union type support, so this script
inserts a `SetUnionControlNetType` node into each built workflow (`TypedComfyService._queue_prompt`).

Phases, each cached so a rerun with tweaked generation settings redoes only the generation:

1. Source: one image from `--source-prompt`, plus a repaint mask.
2. Control maps: one preprocessor run per union type on the source.
3. A/B: for each model, type and seed, an untyped run and a typed run with the same control map, plus one no-ControlNet
   baseline per seed. Fidelity metric: run the type's preprocessor on each output and take the mean absolute
   difference from the control map (0-255, lower follows the control more closely).
4. Probes (#192 steps 4 and 5): a type node in front of non-union models, and the base union model asked for ProMax-only
   types. Each records the error, if any, as the caller sees it through `GenerationHandle.wait`.

Results go to `experiments/union_type/output/runs/<label>-<hash>/run.json`; `output/runs.js` lists every run for
`viewer.html`. Run names hash every generation setting, so rerunning the same settings resumes and changed settings
start a new run.

Run from the repo root:  python experiments/union_type/run.py --help
"""
import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from typing import Any, Optional

from PIL import Image, ImageChops, ImageDraw, ImageFilter

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, REPO_ROOT)

# pylint: disable=wrong-import-position
from sd_backend_client.api.comfyui.comfyui_diffusion_params import ComfyUIDiffusionParams
from sd_backend_client.api.comfyui_webservice import ComfyUiWebservice
from sd_backend_client.api.shared_data.controlnet.controlnet_preprocessor import PreprocessorParams
from sd_backend_client.api.shared_data.controlnet.controlnet_unit import ControlNetUnit

HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(HERE, 'output')

BASE_MODEL = 'union-sdxl-1.0.safetensors'
PROMAX_MODEL = 'union-sdxl-promax.safetensors'

# id, SetUnionControlNetType option, short name, preprocessor node, preprocessor overrides (resolution added later).
UNION_TYPES: list[tuple[int, str, str, str, dict[str, Any]]] = [
    (0, 'openpose', 'openpose', 'DWPreprocessor', {'scale_stick_for_xinsr_cn': 'enable'}),
    (1, 'depth', 'depth', 'DepthAnythingV2Preprocessor', {}),
    (2, 'hed/pidi/scribble/ted', 'softedge', 'HEDPreprocessor', {}),
    (3, 'canny/lineart/anime_lineart/mlsd', 'canny', 'CannyEdgePreprocessor', {}),
    (4, 'normal', 'normal', 'BAE-NormalMapPreprocessor', {}),
    (5, 'segment', 'segment', 'UniFormer-SemSegPreprocessor', {}),
    (6, 'tile', 'tile', 'TilePreprocessor', {}),
    (7, 'repaint', 'repaint', 'InpaintPreprocessor', {'black_pixel_for_xinsir_cn': True}),
]
TYPE_BY_ID = {entry[0]: entry for entry in UNION_TYPES}
REPAINT_ID = 7
MODEL_TYPES = {'base': (BASE_MODEL, [0, 1, 2, 3, 4, 5]), 'promax': (PROMAX_MODEL, [0, 1, 2, 3, 4, 5, 6, 7])}


class TypedComfyService(ComfyUiWebservice):
    """A ComfyUI client that inserts a `SetUnionControlNetType` node after every ControlNet loader when `union_type`
    is set."""

    union_type: Optional[str] = None

    def _queue_prompt(self, prompt: dict[str, Any]):  # type: ignore[override]
        if self.union_type is not None:
            prompt = insert_union_type(prompt, self.union_type)
        return super()._queue_prompt(prompt)


def insert_union_type(workflow: dict[str, Any], union_type: str) -> dict[str, Any]:
    """Returns a copy of `workflow` with a type node between each `ControlNetLoader` and the nodes reading it."""
    workflow = json.loads(json.dumps(workflow))
    loaders = [key for key, node in workflow.items() if node['class_type'] == 'ControlNetLoader']
    next_key = max(int(key) for key in workflow) + 1
    for loader in loaders:
        type_key = str(next_key)
        next_key += 1
        for node in workflow.values():
            for name, value in node['inputs'].items():
                if isinstance(value, list) and len(value) == 2 and value[0] == loader:
                    node['inputs'][name] = [type_key, 0]
        workflow[type_key] = {'class_type': 'SetUnionControlNetType',
                              'inputs': {'control_net': [loader, 0], 'type': union_type}}
    return workflow


def short_hash(data: Any) -> str:
    """Stable 8-character hash of JSON-serializable data."""
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:8]


def mean_diff(a: Image.Image, b: Image.Image) -> float:
    """Mean absolute RGB difference, 0-255, after resizing `b` to `a`'s size."""
    a = a.convert('RGB')
    b = b.convert('RGB').resize(a.size, Image.Resampling.BILINEAR)
    hist = ImageChops.difference(a, b).convert('L').histogram()
    return sum(i * n for i, n in enumerate(hist)) / max(1, sum(hist))


def save_diff_image(a: Image.Image, b: Image.Image, path: str, gain: float = 4.0) -> None:
    """Saves |a - b| amplified by `gain`, so small changes are visible."""
    diff = ImageChops.difference(a.convert('RGB'), b.convert('RGB').resize(a.size))
    diff.point(lambda v: min(255, int(v * gain))).save(path)


def make_mask(size: int, box_fraction: float) -> Image.Image:
    """White (repainted) centered box covering `box_fraction` of each side, on black."""
    mask = Image.new('RGB', (size, size), 'black')
    inset = int(size * (1 - box_fraction) / 2)
    ImageDraw.Draw(mask).rectangle((inset, inset, size - inset, size - inset), fill='white')
    return mask


class Experiment:
    """Holds the service, settings and the result record of one run."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.service = TypedComfyService(args.url)
        self.preprocessors = {p.name: p for p in self.service.get_controlnet_preprocessors()}
        models = self.service.get_controlnet_models()
        for model, _ in MODEL_TYPES.values():
            if model not in models:
                sys.exit(f'ControlNet model {model} is not on the server. Available: {models}')
        self.type_ids = [int(t) for t in args.types.split(',')] if args.types else list(TYPE_BY_ID)

        source_settings = {'checkpoint': args.checkpoint, 'prompt': args.source_prompt,
                           'negative': args.negative_prompt, 'seed': args.source_seed, 'size': args.size,
                           'steps': args.steps, 'cfg': args.cfg, 'sampler': args.sampler,
                           'scheduler': args.scheduler, 'mask_box': args.mask_box, 'v': 1}
        self.source_dir = os.path.join(OUTPUT_DIR, 'sources', short_hash(source_settings))
        os.makedirs(self.source_dir, exist_ok=True)
        run_settings = {'source': source_settings, 'prompt': args.prompt, 'seeds': args.seeds,
                        'strength': args.strength, 'start': args.start, 'end': args.end,
                        'models': args.models, 'types': self.type_ids, 'metrics': not args.no_metrics,
                        'probes': not args.no_probes, 'sd15': args.sd15_checkpoint}
        self.run_name = f'{args.label}-{short_hash(run_settings)}'
        self.run_dir = os.path.join(OUTPUT_DIR, 'runs', self.run_name)
        os.makedirs(self.run_dir, exist_ok=True)
        self.record: dict[str, Any] = {
            'name': self.run_name, 'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'settings': run_settings,
            'source_dir': os.path.relpath(self.source_dir, OUTPUT_DIR), 'types': [], 'baselines': {},
            'probes': [], 'timing': {}}
        self.source: Optional[Image.Image] = None
        self.mask: Optional[Image.Image] = None
        self.maps: dict[int, Image.Image] = {}

    # Helpers:

    def rel(self, path: str) -> str:
        """`path` relative to the output folder, as the viewer loads it."""
        return os.path.relpath(path, OUTPUT_DIR).replace(os.sep, '/')

    def params(self, prompt: str, seed: int, checkpoint: Optional[str] = None,
               size: Optional[int] = None) -> ComfyUIDiffusionParams:
        """Generation parameters from the command-line settings."""
        a = self.args
        size = size or a.size
        return ComfyUIDiffusionParams(sd_model_name=checkpoint or a.checkpoint, prompt=prompt,
                                      negative_prompt=a.negative_prompt, steps=a.steps, cfg_scale=a.cfg,
                                      sampler=a.sampler, scheduler=a.scheduler, width=size, height=size, seed=seed)

    def preprocessor(self, type_id: int, resolution: Optional[int] = None) -> PreprocessorParams:
        """The preprocessor for a union type, at the experiment's resolution."""
        _, _, _, node_name, overrides = TYPE_BY_ID[type_id]
        if node_name not in self.preprocessors:
            sys.exit(f'Preprocessor {node_name} is not installed on the server.')
        typedef = self.preprocessors[node_name]
        values = dict(overrides)
        if any(param.key == 'resolution' for param in typedef.parameters):
            values['resolution'] = resolution or self.args.size
        return PreprocessorParams(typedef=typedef, parameter_values=values)

    def run_job(self, kind: str, params: ComfyUIDiffusionParams, union_type: Optional[str]) -> Image.Image:
        """Runs one generation with the given type node setting, and returns the first image."""
        self.service.union_type = union_type
        try:
            submit = {'txt2img': self.service.submit_txt2img, 'inpaint': self.service.submit_inpaint}[kind]
            started = time.monotonic()
            result = submit(params).wait(timeout=self.args.timeout)
            self.record['timing'].setdefault(kind, []).append(round(time.monotonic() - started, 1))
            return result.images[0]
        finally:
            self.service.union_type = None

    def cached(self, path: str, make) -> Image.Image:
        """Loads `path` if it exists and `--force` is off, else makes, saves and returns the image."""
        if os.path.exists(path) and not self.args.force:
            return Image.open(path).convert('RGB')
        image = make().convert('RGB')
        image.save(path)
        return image

    def preprocess(self, image: Image.Image, type_id: int, mask: Optional[Image.Image] = None) -> Image.Image:
        """Runs a type's preprocessor on `image`."""
        handle = self.service.submit_preprocessor_preview(image, self.preprocessor(type_id), mask)
        return handle.wait(timeout=self.args.timeout).images[0]

    def save_record(self) -> None:
        """Writes run.json and rebuilds runs.js."""
        with open(os.path.join(self.run_dir, 'run.json'), 'w', encoding='utf-8') as file:
            json.dump(self.record, file, indent=1)
        runs = []
        runs_root = os.path.join(OUTPUT_DIR, 'runs')
        for name in sorted(os.listdir(runs_root)):
            path = os.path.join(runs_root, name, 'run.json')
            if os.path.exists(path):
                with open(path, encoding='utf-8') as file:
                    runs.append(json.load(file))
        with open(os.path.join(OUTPUT_DIR, 'runs.js'), 'w', encoding='utf-8') as file:
            file.write('window.UNION_RUNS = ' + json.dumps(runs) + ';\n')

    # Phases:

    def make_sources(self) -> None:
        """Phase 1 and 2: the source image, repaint mask and one control map per type."""
        a = self.args
        print(f'Source: {self.source_dir}')
        self.source = self.cached(os.path.join(self.source_dir, 'source.png'),
                                  lambda: self.run_job('txt2img', self.params(a.source_prompt, a.source_seed), None))
        self.mask = self.cached(os.path.join(self.source_dir, 'mask.png'), lambda: make_mask(a.size, a.mask_box))
        for type_id in self.type_ids:
            name = TYPE_BY_ID[type_id][2]
            print(f'  control map {type_id} {name}')
            mask = self.mask if type_id == REPAINT_ID else None
            self.maps[type_id] = self.cached(os.path.join(self.source_dir, f'map_{type_id}_{name}.png'),
                                             lambda t=type_id, m=mask: self.preprocess(self.source, t, m))
        self.record['source'] = self.rel(os.path.join(self.source_dir, 'source.png'))
        self.record['mask'] = self.rel(os.path.join(self.source_dir, 'mask.png'))

    def unit(self, model: str, type_id: int) -> ControlNetUnit:
        """A unit that uses the precomputed control map with no preprocessor."""
        return ControlNetUnit(model=model, image=self.maps[type_id], control_strength=self.args.strength,
                              control_start=self.args.start, control_end=self.args.end)

    def job_params(self, seed: int, type_id: Optional[int], units: list[ControlNetUnit]) -> tuple[str, Any]:
        """Job kind and parameters; the repaint type and its baseline inpaint the source through the mask."""
        params = self.params(self.args.prompt, seed)
        params.controlnet_units = units
        if type_id == REPAINT_ID:
            params.init_images = [self.source]
            params.mask = self.mask
            params.denoising_strength = 1.0
            params.mask_blur = 8
            return 'inpaint', params
        return 'txt2img', params

    def fidelity(self, image: Image.Image, type_id: int, path: str) -> Optional[float]:
        """Mean difference between the output's own control map and the source's, or None for repaint or with
        metrics off."""
        if self.args.no_metrics or type_id == REPAINT_ID:
            return None
        detected = self.cached(path, lambda: self.preprocess(image, type_id))
        return round(mean_diff(self.maps[type_id], detected), 2)

    def run_ab(self) -> None:
        """Phase 3: typed vs untyped for every model, type and seed."""
        seeds = self.args.seeds
        baselines: dict[str, dict[str, str]] = {}
        for seed in seeds:
            for kind_key, type_for_kind in (('txt2img', None), ('inpaint', REPAINT_ID)):
                if type_for_kind == REPAINT_ID and REPAINT_ID not in self.type_ids:
                    continue
                path = os.path.join(self.run_dir, f'baseline_{kind_key}_s{seed}.png')
                kind, params = self.job_params(seed, type_for_kind, [])
                print(f'baseline {kind_key} seed {seed}')
                self.cached(path, lambda k=kind, p=params: self.run_job(k, p, None))
                baselines.setdefault(str(seed), {})[kind_key] = self.rel(path)
        self.record['baselines'] = baselines

        for type_id in self.type_ids:
            _, comfy_type, name, node_name, _ = TYPE_BY_ID[type_id]
            entry: dict[str, Any] = {'id': type_id, 'name': name, 'comfy_type': comfy_type,
                                     'preprocessor': node_name,
                                     'map': self.rel(os.path.join(self.source_dir, f'map_{type_id}_{name}.png')),
                                     'models': {}}
            self.record['types'].append(entry)
            for model_key in self.args.models:
                model, supported = MODEL_TYPES[model_key]
                if type_id not in supported:
                    continue
                model_entry: dict[str, Any] = {'seeds': {}}
                entry['models'][model_key] = model_entry
                for seed in seeds:
                    kind, params = self.job_params(seed, type_id, [self.unit(model, type_id)])
                    baseline_key = 'inpaint' if type_id == REPAINT_ID else 'txt2img'
                    baseline_path = os.path.join(self.run_dir, f'baseline_{baseline_key}_s{seed}.png')
                    seed_entry: dict[str, Any] = {}
                    images = {}
                    for variant, union_type in (('untyped', None), ('typed', comfy_type)):
                        stem = f'{model_key}_{type_id}_{name}_s{seed}_{variant}'
                        path = os.path.join(self.run_dir, stem + '.png')
                        print(f'{model_key} type {type_id} {name} seed {seed} {variant}')
                        try:
                            images[variant] = self.cached(path, lambda p=params, u=union_type: self.run_job(kind, p, u))
                        except Exception as err:  # pylint: disable=broad-exception-caught
                            seed_entry[variant] = {'error': f'{type(err).__name__}: {err}'}
                            print(f'  FAILED: {err}')
                            continue
                        seed_entry[variant] = {
                            'image': self.rel(path),
                            'fidelity': self.fidelity(images[variant], type_id,
                                                      os.path.join(self.run_dir, stem + '_detected.png')),
                            'detected': None if self.args.no_metrics or type_id == REPAINT_ID
                            else self.rel(os.path.join(self.run_dir, stem + '_detected.png'))}
                    if 'typed' in images and 'untyped' in images:
                        diff_path = os.path.join(self.run_dir, f'{model_key}_{type_id}_{name}_s{seed}_diff.png')
                        save_diff_image(images['untyped'], images['typed'], diff_path)
                        seed_entry['diff'] = self.rel(diff_path)
                        seed_entry['typed_vs_untyped'] = round(mean_diff(images['untyped'], images['typed']), 2)
                    baseline = Image.open(baseline_path).convert('RGB')
                    seed_entry['baseline_fidelity'] = self.fidelity(
                        baseline, type_id, os.path.join(self.run_dir, f'baseline_{baseline_key}_s{seed}_detected_'
                                                                      f'{type_id}.png'))
                    model_entry['seeds'][str(seed)] = seed_entry
                    self.save_record()

    def probe(self, name: str, description: str, model: str, type_id: int, comfy_type: str,
              checkpoint: Optional[str] = None, size: Optional[int] = None) -> None:
        """Runs one model untyped and typed, recording each result or error."""
        size = size or self.args.size
        control = self.maps[type_id].resize((size, size), Image.Resampling.LANCZOS)
        if type_id == 6:
            control = control.filter(ImageFilter.GaussianBlur(1))
        entry: dict[str, Any] = {'name': name, 'description': description, 'model': model,
                                 'checkpoint': checkpoint or self.args.checkpoint, 'type_sent': comfy_type,
                                 'results': {}}
        self.record['probes'].append(entry)
        seed = self.args.seeds[0]
        params = self.params(self.args.prompt, seed, checkpoint, size)
        params.controlnet_units = [ControlNetUnit(model=model, image=control, control_strength=self.args.strength)]
        images = {}
        for variant, union_type in (('untyped', None), ('typed', comfy_type)):
            path = os.path.join(self.run_dir, f'probe_{name}_{variant}.png')
            print(f'probe {name} {variant}')
            try:
                images[variant] = self.cached(path, lambda u=union_type: self.run_job('txt2img', params, u))
                entry['results'][variant] = {'image': self.rel(path)}
            except Exception as err:  # pylint: disable=broad-exception-caught
                cause = err.__cause__
                entry['results'][variant] = {
                    'error_type': f'{type(err).__module__}.{type(err).__name__}', 'error': str(err),
                    'cause': None if cause is None else f'{type(cause).__name__}: {cause}',
                    'traceback': traceback.format_exc(limit=3)}
                print(f'  error: {type(err).__name__}: {err}')
        if len(images) == 2:
            entry['typed_vs_untyped'] = round(mean_diff(images['untyped'], images['typed']), 2)
        self.save_record()

    def run_probes(self) -> None:
        """Phase 4: #192 steps 4 and 5."""
        models = self.service.get_controlnet_models()
        canny = 3
        if canny not in self.maps:
            print('Probes need the canny map (type 3); skipping.')
            return
        if 'xinsirControlnetCanny_v20.safetensors' in models:
            self.probe('plain_sdxl_canny', 'Non-union SDXL ControlNet (cldm, no union layers) given a type node',
                       'xinsirControlnetCanny_v20.safetensors', canny, TYPE_BY_ID[canny][1])
        sd15 = self.args.sd15_checkpoint
        if 't2iadapter_canny-fp16.safetensors' in models:
            self.probe('t2i_adapter_canny', 'SD1.5 T2I adapter given a type node', 't2iadapter_canny-fp16.safetensors',
                       canny, TYPE_BY_ID[canny][1], sd15, 512)
        if 'control_lora_rank128_v11f1e_sd15_tile_fp16.safetensors' in models and 6 in self.maps:
            self.probe('control_lora_tile', 'SD1.5 Control-LoRA given a type node',
                       'control_lora_rank128_v11f1e_sd15_tile_fp16.safetensors', 6, 'tile', sd15, 512)
        for type_id in (6, 7):
            if type_id in self.maps or canny in self.maps:
                self.probe(f'base_type_{type_id}', f'Base union model asked for ProMax-only type {type_id}',
                           BASE_MODEL, canny, TYPE_BY_ID[type_id][1])


def parse_args() -> argparse.Namespace:
    """Command-line settings. Every generation setting is part of the run name's hash."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--url', default=os.environ.get('COMFYUI_API_URL', 'http://127.0.0.1:8188'))
    parser.add_argument('--label', default='run', help='run name prefix (a settings hash is appended)')
    parser.add_argument('--checkpoint', default='juggernautXL_v7.safetensors')
    parser.add_argument('--sd15-checkpoint', default='realisticVision_v60.safetensors',
                        help='checkpoint for the SD1.5 T2I-adapter and Control-LoRA probes')
    parser.add_argument('--source-prompt', default='photo of a woman in a red coat walking a small dog down a '
                        'cobblestone street, shop fronts, street lamps, potted plants, overcast afternoon, full body')
    parser.add_argument('--prompt', default='photo of an old man in a yellow raincoat walking a dog down a rainy '
                        'street at night, neon shop signs, reflections on wet cobblestones, full body')
    parser.add_argument('--negative-prompt', default='blurry, lowres, deformed, bad anatomy, watermark, text')
    parser.add_argument('--source-seed', type=int, default=1234)
    parser.add_argument('--seeds', type=int, nargs='+', default=[1, 2])
    parser.add_argument('--size', type=int, default=1024)
    parser.add_argument('--steps', type=int, default=30)
    parser.add_argument('--cfg', type=float, default=6.0)
    parser.add_argument('--sampler', default='dpmpp_2m')
    parser.add_argument('--scheduler', default='karras')
    parser.add_argument('--strength', type=float, default=0.8, help='ControlNet strength')
    parser.add_argument('--start', type=float, default=0.0, help='ControlNet start percent')
    parser.add_argument('--end', type=float, default=1.0, help='ControlNet end percent')
    parser.add_argument('--mask-box', type=float, default=0.5, help='repaint mask box size, as a fraction of a side')
    parser.add_argument('--models', nargs='+', choices=list(MODEL_TYPES), default=list(MODEL_TYPES))
    parser.add_argument('--types', default='', help='comma-separated union type ids (default: all)')
    parser.add_argument('--no-metrics', action='store_true', help='skip the preprocess-the-output fidelity metric')
    parser.add_argument('--no-probes', action='store_true', help='skip the #192 step 4/5 probes')
    parser.add_argument('--force', action='store_true', help='regenerate cached images')
    parser.add_argument('--timeout', type=float, default=600)
    return parser.parse_args()


def main() -> None:
    """Runs every phase and prints where the results went."""
    experiment = Experiment(parse_args())
    print(f'Run: {experiment.run_name}')
    experiment.make_sources()
    experiment.run_ab()
    if not experiment.args.no_probes:
        experiment.run_probes()
    experiment.record['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    experiment.save_record()
    print(f'Done. Open {os.path.join(HERE, "viewer.html")} (run {experiment.run_name}).')


if __name__ == '__main__':
    main()
