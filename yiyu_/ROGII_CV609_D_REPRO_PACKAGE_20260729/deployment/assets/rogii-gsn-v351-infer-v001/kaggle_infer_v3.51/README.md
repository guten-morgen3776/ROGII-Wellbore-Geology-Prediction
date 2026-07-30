# ROGII GeoSteerNet inference bundle (v3.51)

## Kaggle notebook（推荐，无需手写路径）

```python
import importlib.util
from pathlib import Path

# 自动搜索 /kaggle/input 下任意层级的 setup_path.py
setup_file = next(Path("/kaggle/input").rglob("setup_path.py"))
spec = importlib.util.spec_from_file_location("rogii_setup", setup_file)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

bundle, code_root = mod.discover_and_install()
print(mod.load_manifest(bundle))

from src.infer import run_inference
run_inference(model_dir=bundle / "weights")
```

或一行跑完：

```python
!python /kaggle/input/datasets/aiwody/v2-0-baseline/kaggle_infer_v2.0/run_infer.py
```

## 目录说明

- `code/` — 含 `config/`、`src/`、`setup_path.py`（**sys.path 应指向 code/，不是 code/src/**）
- `weights/` — 5 个 fold checkpoint（`best`）
- `run_infer.py` —  bundle 根目录一键推理
- `manifest.json` — 版本与 checksum

## 注意

- 竞赛数据自动从 `/kaggle/input/competitions/rogii-wellbore-geology-prediction` 读取
- `history_tvt_input_mode=legacy_cross`
