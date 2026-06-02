from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[1] / "Iterative Methods" / "Gauss_Seidel_Iteration.py"
SPEC = spec_from_file_location("gauss_seidel_impl", MODULE_PATH)
MODULE = module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

gauss_seidel = MODULE.gauss_seidel
