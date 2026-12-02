"""Imports a module from the repository's `scripts/` folder, which isn't on the import path."""
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / 'scripts'


def load_script(name: str) -> ModuleType:
    """Import `scripts/<name>.py` as the module `name`."""
    spec = importlib.util.spec_from_file_location(name, SCRIPTS_DIR / f'{name}.py')
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module
