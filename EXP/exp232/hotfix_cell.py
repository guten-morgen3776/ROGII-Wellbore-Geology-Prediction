"""
exp232 — **実行中の Kaggle セッションを捨てずに続行する**ためのホットフィックス。

症状(2026-07-13 実測):
    cell5(GPU likpf)で
        TypeError: Expected a Stream object or 0, got NoneType
        at pf_cuda.py:251  kernel[n_seeds, TPB, stream](...)

原因:
    Kaggle が新しい **numba_cuda**(python3.12)に移行し、`Dispatcher.launch()` 内の
    `driver._stream_handle(stream)` が **None を弾く**ようになった。旧 numba は
    `kernel[grid, block, None]` を 0(デフォルトストリーム)として通していたので、
    exp180 が T4 で実測した時(2026-07-03)は動いていた。**コード側のロジックバグではなく
    Kaggle イメージ側の regression**。

恒久対応:
    生成 NB は既に修正済(`build_cv_nb.py` が pf_cuda の起動行 1行だけをパッチして書き出す:
    `kernel[n_seeds, TPB, stream]` → `kernel[n_seeds, TPB, stream if stream is not None else 0]`)。
    ★実 Stream を渡す修正は **してはいけない**: pf_cuda は `copy_to_host(stream=stream).astype(...)` の
      **後に** `stream.synchronize()` する順序なので、実 stream だと非同期コピーと astype が競合する。
      stream=None のままにして起動式だけ 0 に落とせば、to_device/copy_to_host は同期コピー = 元の挙動と同一。

使い方(pass1 の 25-40分を捨てたくない場合):
    実行中のノートブックに **新しいセルを挿入して以下を実行 → その後 cell5 から再実行**。
    (NB を上げ直すとセッションが飛んで pass1 の特徴ビルドをやり直すことになる)
"""

# ═══════════ ここから下を Kaggle のセルにコピペ ═══════════
import pf_cuda


class _KWrap:
    """kernel[grid, block, None] を kernel[grid, block, 0] に読み替えるだけの薄いラッパ。"""

    def __init__(self, k):
        self._k = k

    def __getitem__(self, cfg):
        if isinstance(cfg, tuple) and len(cfg) == 3 and cfg[2] is None:
            cfg = (cfg[0], cfg[1], 0)
        return self._k[cfg]

    def __getattr__(self, a):
        return getattr(self._k, a)


pf_cuda._KERNELS = {k: _KWrap(v) for k, v in pf_cuda._KERNELS.items()}
print("[hotfix] kernel launch: stream=None -> 0 (新 numba_cuda 互換)")
# ═══════════ ここまで ═══════════
