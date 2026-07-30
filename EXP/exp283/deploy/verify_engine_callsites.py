#!/usr/bin/env python3
"""exp283 — ★エンジン(infer_exp283.py)の**呼び出し側**が、実際の関数シグネチャに
束縛できるかを静的に検査する。

背景(2026-07-28 の実害): `verify_cross_m2.py` は add_cross_m2 を3引数で直接呼んで
「学習側と bit 一致」を確認していたが、**エンジンからの呼び出しが引数を1つ落としていた**のを
検出できず、Kaggle 実行の7分後に TypeError で落ちた。
関数の正しさと呼び出しの正しさは別物なので、両方を検査する。

  python3 verify_engine_callsites.py
"""
from __future__ import annotations

import ast
import inspect
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_cross_features as bcf   # noqa: E402
import m2_arm                        # noqa: E402

# エンジン内での別名 → 実モジュール
MODULES = {"bcf": bcf, "m2_arm": m2_arm}

src = (HERE / "infer_exp283.py").read_text(encoding="utf-8")
tree = ast.parse(src)

# エンジン自身が定義する関数(ローカル呼び出しの検査用)
local_funcs = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}

fails, checked = [], 0
for node in ast.walk(tree):
    if not isinstance(node, ast.Call):
        continue
    fn = node.func
    sig = name = None
    if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) and fn.value.id in MODULES:
        mod = MODULES[fn.value.id]
        name = f"{fn.value.id}.{fn.attr}"
        target = getattr(mod, fn.attr, None)
        if target is None:
            fails.append((node.lineno, name, "モジュールに存在しない"))
            continue
        sig = inspect.signature(target)
    elif isinstance(fn, ast.Name) and fn.id in local_funcs:
        name = fn.id
        fd = local_funcs[fn.id]
        # ast の引数定義から Signature を組み立てる
        params = []
        pos = [a.arg for a in fd.args.posonlyargs + fd.args.args]
        ndef = len(fd.args.defaults)
        for i, a in enumerate(pos):
            d = inspect.Parameter.empty if i < len(pos) - ndef else None
            params.append(inspect.Parameter(a, inspect.Parameter.POSITIONAL_OR_KEYWORD, default=d))
        for a, dv in zip(fd.args.kwonlyargs, fd.args.kw_defaults):
            params.append(inspect.Parameter(a.arg, inspect.Parameter.KEYWORD_ONLY,
                                            default=inspect.Parameter.empty if dv is None else None))
        if fd.args.vararg or fd.args.kwarg:
            continue   # *args/**kwargs は検査しない
        sig = inspect.Signature(params)
    if sig is None:
        continue
    if any(isinstance(a, ast.Starred) for a in node.args) or any(k.arg is None for k in node.keywords):
        continue   # 展開呼び出しは静的に検査できない
    checked += 1
    try:
        sig.bind(*[None] * len(node.args), **{k.arg: None for k in node.keywords})
    except TypeError as e:
        fails.append((node.lineno, name, str(e)))

print(f"[callsites] 検査した呼び出し: {checked} 件")
for ln, nm, msg in fails:
    print(f"  ★NG infer_exp283.py:{ln}  {nm}()  -> {msg}")
print("★verify_engine_callsites:", "PASS" if not fails else f"FAIL ({len(fails)})")
raise SystemExit(0 if not fails else 2)
