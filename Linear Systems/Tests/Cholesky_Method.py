from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[1] / "DIrect Methods" / "Cholesky_Method.py"
SPEC = spec_from_file_location("cholesky_method_impl", MODULE_PATH)
MODULE = module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

cholesky_solve = MODULE.cholesky_solve
