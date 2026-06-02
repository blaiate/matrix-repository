from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[1] / "Iterative Methods" / "SOR_didatic.py"
SPEC = spec_from_file_location("sor_didatic_impl", MODULE_PATH)
MODULE = module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

sor_didactic = MODULE.sor_didactic
