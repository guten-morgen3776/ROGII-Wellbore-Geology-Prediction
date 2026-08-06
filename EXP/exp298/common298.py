"""exp298 共通ライブラリ — SCA-U2Net を 421列(ModelB/TabM と同一)の井系列として学習する。

★設計の要点(README §1/§4 参照)
  - `EXP/exp292/artifacts/X421.f32.memmap` は **773 well の連続セグメント**で
    `md_since` の差分が全行 1.0ft = リサンプル不要でそのまま 1ft 等間隔の系列。
  - target は `EXP/exp280/artifacts/y.npy` = drift(TVT − last_tvt) = U2Net が元々予測する delta。
  - モデル本体(`SCA_U2Net_Reg` / `deep_supervision_rmse`)は
    [EXP/exp137/u2net_core.py](../exp137/u2net_core.py) から **import して使う**(fork しない)。
  - ★fork するのは `WellSeqDataset` だけ。421ch では窓の materialize が 12.7GB になり RAM で死ぬので、
    **fold ごとに QT 変換済み行列を fp16 の scratch memmap に書き、遅延スライスで読む**。
  - ★early stopping は held fold で行わない(exp137 の train_one_fold は行っている = 選択バイアス)。
"""
from __future__ import annotations

import json
import os
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
E280 = REPO / "EXP" / "exp280" / "artifacts"
E292 = REPO / "EXP" / "exp292" / "artifacts"
ART = HERE / "artifacts"
SCRATCH = HERE / "scratch"

N_ROWS = 3_783_989
N_COLS = 421
N_WELLS = 773
EXPECT_PERSISTENCE = 15.9099

WINDOW = 512
STRIDE = 256


# ---------------------------------------------------------------- data loading
def load_meta() -> dict:
    return json.loads((E292 / "meta421.json").read_text())


def load_matrix():
    """X(memmap, 読み取り専用) / y / fold / well を返す。"""
    meta = load_meta()
    n, k = int(meta["nrow"]), int(meta["ncol"])
    assert (n, k) == (N_ROWS, N_COLS), f"想定外の形 {(n, k)}"
    X = np.memmap(E292 / "X421.f32.memmap", dtype=np.float32, mode="r", shape=(n, k), order="C")
    y = np.load(E280 / "y.npy").astype(np.float32)
    fold = np.load(E292 / "fold421.npy").astype(np.int8)
    well = np.load(E280 / "well.npy", allow_pickle=True).astype(str)
    assert len(y) == len(fold) == len(well) == n
    return X, y, fold, well, meta


def well_segments(well: np.ndarray):
    """井ごとの連続区間 [start, end) を返す。★連続でなければ assert で落とす。"""
    chg = np.flatnonzero(well[1:] != well[:-1]) + 1
    starts = np.r_[0, chg].astype(np.int64)
    ends = np.r_[chg, len(well)].astype(np.int64)
    assert len(starts) == len(set(well.tolist())) == N_WELLS, "well が連続セグメントでない"
    wids = well[starts]
    return starts, ends, wids


# ------------------------------------------------------------------- QT / 変換
def fit_qt(X, train_rows: np.ndarray, seed: int, n_fit: int = 300_000):
    """outer train 行のみで QuantileTransformer を fit する。

    ★sklearn は内部で subsample するので、先に行を間引いてから渡す(4GB の float64 を作らないため)。
    fit に使った行 index を返す(リークゲート G3 用)。
    """
    from sklearn.preprocessing import QuantileTransformer

    rng = np.random.default_rng(seed)
    if len(train_rows) > n_fit:
        sel = np.sort(rng.choice(len(train_rows), n_fit, replace=False))
        rows = train_rows[sel]
    else:
        rows = train_rows
    qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal",
                             subsample=n_fit, random_state=seed)
    qt.fit(np.asarray(X[rows], np.float64))
    return qt, rows


def transform_to_scratch(X, qt, path: Path, dtype=np.float16, chunk: int = 200_000, log=print):
    """全行を QT 変換して scratch memmap(既定 fp16, 3.2GB)に書き出す。"""
    n, k = X.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    Z = np.memmap(path, dtype=dtype, mode="w+", shape=(n, k), order="C")
    t0 = time.time()
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        Z[s:e] = qt.transform(np.asarray(X[s:e], np.float64)).astype(dtype)
        if (s // chunk) % 5 == 0:
            log(f"    [qt] {e:,}/{n:,} ({time.time()-t0:.0f}s)")
    Z.flush()
    log(f"    [qt] done {time.time()-t0:.0f}s -> {path.name}")
    return Z


def open_scratch(path: Path, dtype=np.float16):
    return np.memmap(path, dtype=dtype, mode="r", shape=(N_ROWS, N_COLS), order="C")


# --------------------------------------------------------------------- windows
def build_windows(starts, ends, keep: np.ndarray, window=WINDOW, stride=STRIDE):
    """keep(bool, 井単位)の井について (abs_start, length) の窓リストを作る。"""
    out = []
    for i in np.flatnonzero(keep):
        s, e = int(starts[i]), int(ends[i])
        L = e - s
        if L <= window:
            out.append((s, L))
        else:
            offs = list(range(0, L - window + 1, stride))
            if offs[-1] + window < L:
                offs.append(L - window)
            out += [(s + o, window) for o in offs]
    return np.array(out, dtype=np.int64)


class BatchFeeder:
    """窓リストをシャッフルしてバッチを作り、別スレッドで先読みする。"""

    def __init__(self, Z, y, windows, batch, rng, window=WINDOW, depth=4):
        self.Z, self.y, self.win, self.B, self.rng, self.W = Z, y, windows, batch, rng, window
        self.depth = depth
        self.n_batches = len(windows) // batch  # drop_last(exp137 と同じ)

    def _make(self, idx):
        B, W, C = len(idx), self.W, self.Z.shape[1]
        x = np.zeros((B, W, C), np.float32)
        t = np.zeros((B, W), np.float32)
        m = np.zeros((B, W), np.float32)
        for j, wi in enumerate(idx):
            a, L = self.win[wi]
            x[j, :L] = self.Z[a:a + L]
            t[j, :L] = self.y[a:a + L]
            m[j, :L] = 1.0
        return x, t, m

    def __iter__(self):
        order = self.rng.permutation(len(self.win))[: self.n_batches * self.B]
        order = order.reshape(self.n_batches, self.B)
        q: queue.Queue = queue.Queue(maxsize=self.depth)

        def worker():
            for row in order:
                q.put(self._make(row))
            q.put(None)

        th = threading.Thread(target=worker, daemon=True)
        th.start()
        while True:
            item = q.get()
            if item is None:
                break
            yield item

    def __len__(self):
        return self.n_batches


# -------------------------------------------------------------- train / predict
@dataclass
class TrainCfg:
    epochs: int = 20
    batch: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-4
    window: int = WINDOW
    stride: int = STRIDE
    seed: int = 42


def get_core():
    import sys
    p = str(REPO / "EXP" / "exp137")
    if p not in sys.path:
        sys.path.insert(0, p)
    import u2net_core as U  # noqa: E402
    return U


def predict_rows(model, Z, starts, ends, keep, device, window=WINDOW, stride=STRIDE,
                 batch=16, out=None):
    """keep の井について sliding window の重なり平均で全行を予測する(exp137 predict_well_oof と同型)。"""
    import torch

    if out is None:
        out = np.zeros(Z.shape[0], np.float32)
    model.eval()
    with torch.no_grad():
        for i in np.flatnonzero(keep):
            s, e = int(starts[i]), int(ends[i])
            L = e - s
            if L <= window:
                x = np.zeros((1, window, Z.shape[1]), np.float32)
                x[0, :L] = Z[s:e]
                xb = torch.from_numpy(x).to(device).transpose(1, 2)
                fuse, _ = model(xb)
                out[s:e] = fuse[0, :L].float().cpu().numpy()
                continue
            offs = list(range(0, L - window + 1, stride))
            if offs[-1] + window < L:
                offs.append(L - window)
            acc = np.zeros(L, np.float64)
            cnt = np.zeros(L, np.float64)
            for bi in range(0, len(offs), batch):
                blk = offs[bi:bi + batch]
                x = np.stack([np.asarray(Z[s + o:s + o + window], np.float32) for o in blk])
                xb = torch.from_numpy(x).to(device).transpose(1, 2)
                fuse, _ = model(xb)
                pr = fuse.float().cpu().numpy()
                for j, o in enumerate(blk):
                    acc[o:o + window] += pr[j]
                    cnt[o:o + window] += 1.0
            out[s:e] = (acc / np.maximum(cnt, 1.0)).astype(np.float32)
    return out


def train_model(Z, y, starts, ends, tr_keep, cfg: TrainCfg, device, log=print,
                val_keep=None, val_every=1):
    """固定エポック学習(★early stopping なし)。val_keep を渡すと毎 epoch の RMSE を記録する(診断用)。"""
    import torch

    U = get_core()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    model = U.SCA_U2Net_Reg(U.UNetRegConfig(in_ch=Z.shape[1])).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs, eta_min=1e-6)

    windows = build_windows(starts, ends, tr_keep, cfg.window, cfg.stride)
    rng = np.random.default_rng(cfg.seed)
    feeder = BatchFeeder(Z, y, windows, cfg.batch, rng, cfg.window)
    log(f"    [train] windows={len(windows):,} batches/epoch={len(feeder):,} device={device}")

    hist = []
    for ep in range(cfg.epochs):
        model.train()
        t0 = time.time()
        ls, ln = 0.0, 0.0
        for x, t, m in feeder:
            xb = torch.from_numpy(x).to(device).transpose(1, 2)
            tb = torch.from_numpy(t).to(device)
            mb = torch.from_numpy(m).to(device)
            opt.zero_grad()
            fuse, sides = model(xb)
            loss = U.deep_supervision_rmse(fuse, sides, tb, mb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            w = float(mb.sum().item())
            ls += float(loss.item()) * w
            ln += w
        sch.step()
        rec = {"epoch": ep + 1, "train_loss": ls / max(ln, 1.0),
               "lr": sch.get_last_lr()[0], "secs": time.time() - t0}
        if val_keep is not None and ((ep + 1) % val_every == 0 or ep == cfg.epochs - 1):
            pv = predict_rows(model, Z, starts, ends, val_keep, device, cfg.window, cfg.stride)
            rows = np.zeros(len(y), bool)
            for i in np.flatnonzero(val_keep):
                rows[starts[i]:ends[i]] = True
            rec["val_rmse"] = float(np.sqrt(np.mean((pv[rows] - y[rows]) ** 2)))
            model.train()
        hist.append(rec)
        log(f"    [ep{ep+1:02d}] loss={rec['train_loss']:.4f} "
            f"{'val=' + format(rec['val_rmse'], '.4f') + ' ' if 'val_rmse' in rec else ''}"
            f"lr={rec['lr']:.2e} {rec['secs']:.0f}s")
    return model, hist


def pooled_rmse(pred, y):
    return float(np.sqrt(np.mean((np.asarray(pred, np.float64) - np.asarray(y, np.float64)) ** 2)))


def set_threads(n: int = 4):
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(v, str(n))
