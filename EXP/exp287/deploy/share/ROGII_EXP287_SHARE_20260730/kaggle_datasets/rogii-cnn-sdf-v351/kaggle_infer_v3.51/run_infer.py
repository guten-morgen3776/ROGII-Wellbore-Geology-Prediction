"""One-shot Kaggle inference. Usage: python run_infer.py"""
from pathlib import Path
import importlib.util

BUNDLE = Path(__file__).resolve().parent
setup_file = BUNDLE / "code" / "setup_path.py"
spec = importlib.util.spec_from_file_location("rogii_setup", setup_file)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod.run_inference(BUNDLE)
