"""exp260: Kaggle にアップロードする「ソース+メタ」データセットを組み立てる。

★cut_wells(577MB) は上げない。prefix-cut は `prep_cuts.build_cut_set` が完全に決定的
  (np.random 無し / linspace / k=ks[0])なので Kaggle 側で再生成できる。
  上げるのは再生成の**照合用チェックサム** cut_info.npz(11KB)だけ。

出力: EXP/exp260/gpu/kaggle_src/  (このフォルダごと Kaggle データセットにする)
      + kaggle_src.zip
"""
import hashlib
import os
import shutil
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
EXP260 = os.path.abspath(os.path.join(HERE, ".."))
ROOT = os.path.abspath(os.path.join(EXP260, "..", ".."))
OUT = os.path.join(HERE, "kaggle_src")

FILES = [
    # (src, 説明)
    (os.path.join(HERE, "pf_gpu_features.py"), "GPU PF エンジン(exp219 派生 + with_spread)"),
    (os.path.join(ROOT, "EXP/exp160/pf_common.py"), "井ローダ / prep_well / pooled_rmse"),
    (os.path.join(ROOT, "EXP/exp224/hmm2_cuda.py"), "GPU HMM(numba.cuda)"),
    # ★hmm2_cuda.py:23 が `from hmm2_gpu import _prep, _identity_pad_tables` を呼ぶ。
    #   2026-07-19 に梱包漏れで Kaggle 実行が ModuleNotFoundError で落ちた。
    #   以後は下の check_import_closure() が同種の漏れを機械的に検出する。
    (os.path.join(ROOT, "EXP/exp224/hmm2_gpu.py"), "hmm2_cuda が _prep/_identity_pad_tables を借りる"),
    (os.path.join(EXP260, "prep_cuts.py"), "prefix-cut(決定的)"),
    (os.path.join(EXP260, "common260.py"), "4ft 変換 / 集計ゲート"),
    (os.path.join(EXP260, "cut_info.npz"), "★cut 再生成の照合用チェックサム"),
    (os.path.join(EXP260, "fold_map.json"), "exp140 recovered fold"),
]


# Kaggle に最初から入っている(=同梱不要)パッケージ
KAGGLE_AVAILABLE = {
    "numpy", "pandas", "scipy", "torch", "numba", "joblib", "sklearn", "matplotlib",
    "os", "sys", "math", "json", "time", "glob", "shutil", "zipfile", "hashlib",
    "argparse", "warnings", "collections", "itertools", "functools", "pathlib",
    "typing", "dataclasses", "re", "copy", "pickle", "traceback", "subprocess",
    "multiprocessing", "difflib", "py_compile", "__future__",
}


def check_import_closure(shipped_paths):
    """同梱した .py が import するローカルモジュールが全て同梱されているかを検証。

    ★2026-07-19 の実害: hmm2_cuda.py が hmm2_gpu.py を import するのを見落とし、
      Kaggle 実行が ModuleNotFoundError で落ちた。手で列挙する限り再発するので機械化する。
    """
    import ast
    shipped_mods = {os.path.splitext(os.path.basename(p))[0]
                    for p in shipped_paths if p.endswith(".py")}
    missing = []
    for p in shipped_paths:
        if not p.endswith(".py"):
            continue
        tree = ast.parse(open(p, encoding="utf-8").read())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module.split(".")[0]] if node.module and node.level == 0 else []
            else:
                continue
            for nm in names:
                if nm in KAGGLE_AVAILABLE or nm in shipped_mods:
                    continue
                missing.append((os.path.basename(p), nm))
    if missing:
        print("\n*** 依存閉包チェック 不通過 — 同梱漏れがあります:")
        for src, nm in sorted(set(missing)):
            print(f"      {src} が import する '{nm}' が同梱されていません")
        raise SystemExit(1)
    print(f"  [gate] 依存閉包 OK — 同梱 {len(shipped_mods)} モジュールで自己完結 ✅")


def main():
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT)
    manifest = []
    for src, desc in FILES:
        if not os.path.exists(src):
            print(f"  ⚠ MISSING: {src}  ({desc})")
            continue
        dst = os.path.join(OUT, os.path.basename(src))
        shutil.copy(src, dst)
        h = hashlib.sha256(open(src, "rb").read()).hexdigest()[:12]
        sz = os.path.getsize(src)
        manifest.append((os.path.basename(src), sz, h, desc))
        print(f"  [ok] {os.path.basename(src):24s} {sz/1024:8.1f} KB  sha={h}  {desc}")

    check_import_closure([s for s, _ in FILES if os.path.exists(s)])

    with open(os.path.join(OUT, "MANIFEST.txt"), "w", encoding="utf-8") as f:
        f.write("exp260 Kaggle src bundle\n")
        for n, sz, h, d in manifest:
            f.write(f"{n}\t{sz}\t{h}\t{d}\n")

    zp = os.path.join(HERE, "kaggle_src.zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for n, *_ in manifest:
            z.write(os.path.join(OUT, n), n)
        z.write(os.path.join(OUT, "MANIFEST.txt"), "MANIFEST.txt")
    total = sum(s for _, s, _, _ in manifest)
    print(f"\n  合計 {total/1024:.0f} KB → {zp} ({os.path.getsize(zp)/1024:.0f} KB)")
    print(f"  ★この zip を Kaggle Dataset 'rogii-exp260-src' としてアップロードしてください")
    print(f"  ★cut_wells(577MB) は不要 — NB 側で決定的に再生成し cut_info.npz と照合します")


if __name__ == "__main__":
    main()
