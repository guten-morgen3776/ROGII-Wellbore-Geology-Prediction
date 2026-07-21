"""exp260: exp219 の GPU PF エンジンから「seed spread も返す」派生版を生成する。

★exp219/gpu/pf_gpu_engine.py は **bit-parity 検証済みの提出成果物**なので直接編集しない。
  このリポジトリの既存流儀([[exp255]]/[[exp258]] のカーネルビルダ)に倣い、
  **一意文字列置換(count != 1 なら停止)** で派生ファイルを生成する。

差分は host 側 numpy の末尾だけ。**CUDA カーネル `pf_bt` は一切触らない**ので
exp180/exp184/exp231 で確立した bit-parity チェーンはそのまま保たれる。

追加するもの:
  run_batched(..., with_spread=False)
    with_spread=True のとき out[wid]["spread"] に seed 間 posterior spread を入れる。
    式は exp260/pf_store.seed_spread と同一(scale=5.0 の lik 重みで測る重み付き std)。

使い方: python build_pf_features_engine.py
出力  : EXP/exp260/gpu/pf_gpu_features.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.abspath(os.path.join(HERE, "..", "..", "exp219", "gpu", "pf_gpu_engine.py"))
DST = os.path.join(HERE, "pf_gpu_features.py")

# ---------------------------------------------------------------- 置換定義
OLD_SIG = "    def run_batched(preps, wids, n_seeds=128, scales=(5.0,), max_buf_gb=2.0):"
NEW_SIG = "    def run_batched(preps, wids, n_seeds=128, scales=(5.0,), max_buf_gb=2.0, with_spread=False):"

OLD_TAIL = """            for k,wid in enumerate(chunk):
                nn=ns[k]; pk=preds[k*n_seeds:(k+1)*n_seeds,:nn]; lk=liks[k]
                out[wid]={s: (lambda wg: (wg/wg.sum())[:,None]*pk)(np.exp((lk-lk.max())/s)).sum(0) for s in scales}"""

NEW_TAIL = """            for k,wid in enumerate(chunk):
                nn=ns[k]; pk=preds[k*n_seeds:(k+1)*n_seeds,:nn]; lk=liks[k]
                out[wid]={s: (lambda wg: (wg/wg.sum())[:,None]*pk)(np.exp((lk-lk.max())/s)).sum(0) for s in scales}
                if with_spread:
                    # exp260 追加: seed 間 posterior spread(scale=5.0 の lik 重みで測る)。
                    # pf_store.seed_spread と同一式。カーネルは不変、host numpy のみ。
                    _wg = np.exp((lk - lk.max()) / 5.0); _wg = _wg / _wg.sum()
                    _m = (_wg[:, None] * pk).sum(0)
                    out[wid]["spread"] = np.sqrt(np.maximum((_wg[:, None] * (pk - _m) ** 2).sum(0), 0.0))"""

HEADER = '''"""exp260/gpu/pf_gpu_features.py — 自動生成。手で編集しないこと。

  生成元: EXP/exp219/gpu/pf_gpu_engine.py (bit-parity 検証済みの提出成果物)
  生成器: EXP/exp260/gpu/build_pf_features_engine.py
  差分  : run_batched に with_spread を足しただけ。**CUDA カーネルは完全に同一**。

★with_spread=False で呼べば返り値は exp219 と完全に同一(deploy 互換)。
★EXP180_TPB と max_buf_gb は特徴に影響する(chunk 構成が xoroshiro substream を変える
  = exp180 で per-well vs batched が pooled CV 0.12ft 差)。必ず固定して provenance に記録すること。
"""
'''


def strip_module_docstring(text):
    """冒頭のモジュール docstring を落としてコード本体だけを返す。
    diff ゲートを「コードの差分だけ」に限定するため(docstring は意図的に差し替えている)。"""
    lines = text.split("\n")
    if not lines or not lines[0].lstrip().startswith('"""'):
        return lines
    i = 1
    while i < len(lines) and '"""' not in lines[i]:
        i += 1
    return lines[i + 1:]


def main():
    with open(SRC, encoding="utf-8") as f:
        src = f.read()

    # ★momentum エンジンと seg(cseg) エンジンが **同一の** run_batched 実装を持つので
    #   期待ヒット数は 2。両方に with_spread を付ける(既定 False ゆえ deploy 互換は不変)。
    EXPECT = 2
    for old, new, name in ((OLD_SIG, NEW_SIG, "signature"), (OLD_TAIL, NEW_TAIL, "host tail")):
        n = src.count(old)
        if n != EXPECT:
            print(f"*** 置換 '{name}' が {n} 箇所ヒット(期待 {EXPECT})。exp219 側が変わった可能性 → 中止")
            sys.exit(1)
        src = src.replace(old, new)
        print(f"  [ok] {name} を {n} 箇所すべて置換(momentum + cseg)")

    # 生成物であることを冒頭に明示
    lines = src.split("\n")
    i = 0
    if lines and lines[0].startswith('"""'):          # 元の docstring を読み飛ばす
        i = 1
        while i < len(lines) and '"""' not in lines[i]:
            i += 1
        i += 1
    out = HEADER + "\n" + "\n".join(lines[i:])

    with open(DST, "w", encoding="utf-8") as f:
        f.write(out)
    print(f"  [ok] wrote {DST} ({len(out.splitlines())} lines)")

    # --- 生成物の健全性チェック(GPU 無しでも通る) ---
    assert "with_spread" in out and "@cuda.jit" in out

    # ★最強のゲート: 原本との行 diff が「意図した差分だけ」であることを実証する。
    #   期待する差分 = docstring 差し替え + signature 2行 + 追加ブロック 5行×2。
    #   ここに CUDA カーネル行が1行でも現れたら異常。
    import difflib
    with open(SRC, encoding="utf-8") as f:
        orig_body = strip_module_docstring(f.read())
    new_body = strip_module_docstring(out)
    body = [ln for ln in difflib.unified_diff(orig_body, new_body, n=0, lineterm="")
            if (ln.startswith("+") or ln.startswith("-"))
            and not ln.startswith("+++") and not ln.startswith("---")]
    print(f"  [gate] コード本体の差分行数(docstring 除外) = {len(body)}")
    for ln in body:
        print(f"        {ln}")
    forbidden = ("cuda.jit", "cuda.shared", "cuda.grid", "cuda.syncthreads", "xoroshiro",
                 "pf_bt[", "seg_bt[", "MOM", "VN", "PN", "CAP", "TPB")
    bad = [ln for ln in body if any(t in ln for t in forbidden)]
    assert not bad, f"*** カーネル/ハイパラに触れる差分がある — 中止:\n" + "\n".join(bad)
    expected = {"def run_batched", "with_spread", "_wg", "_m", "out[wid][\"spread\"]", "# exp260", "# pf_store"}
    unexpected = [ln for ln in body if ln[1:].strip() and not any(t in ln for t in expected)]
    assert not unexpected, f"*** 想定外の差分:\n" + "\n".join(unexpected)
    print("  [gate] 差分は run_batched の host 側のみ / カーネル・ハイパラ無改変 ✅")

    import py_compile
    py_compile.compile(DST, doraise=True)
    print("  [gate] py_compile PASS")
    print("\n生成完了。★実行は CUDA GPU 必須(Kaggle T4)。")


if __name__ == "__main__":
    main()
