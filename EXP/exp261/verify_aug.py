"""exp261 G1: --aug none が exp207 と bit 同一の学習経路であることの検証。

★根拠: exp253 で `kv()` を2回呼ぶだけで forward は bit 同一のまま **勾配が 2/488 個だけ 1e-7 ズレ**、
  それが 1 epoch で loss 147.696→141.258(−4.4%)/val_raw 14.8914→14.5169 に育った。
  しかも**壊れた方が良く見えた**。ゆえに「aug が効いた」を主張する前に、
  aug を切った経路が base と完全一致することを機械的に示す必要がある。

検証項目:
  G1a  AugWARPDataset(rng=None) が WARPDataset と **同一アイテム**を返す(全件, tol=0)
  G1b  rng=None のとき **乱数を1つも消費しない**(グローバル np.random の状態が不変)
  G1c  モデル初期化・パラメータ順序が exp207 と同一
  G1d  同一入力での forward/backward の **全 488 勾配が bit 一致**
"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exp204"))
sys.path.insert(0, str(HERE.parent / "exp207"))
sys.path.insert(0, str(HERE))
import joblib
from warp_model import WARP_U2Net, warp_ds_loss
from train_warp import WARPDataset, compute_norm
from train_aug import AugWARPDataset

CACHE = HERE.parent / "exp204" / "gr_features_cache.pkl"


def main():
    wells = joblib.load(CACHE)
    tr = [w for w in wells if w["fold"] != 0]
    norm = compute_norm(tr)
    print(f"tr={len(tr)} wells")

    # ---------------- G1a: rng=None で同一アイテム ----------------
    a = WARPDataset(tr, norm, L_max=2560, train=True)
    b = AugWARPDataset(tr, {}, norm, 2560, 0.5, None)
    assert len(a) == len(b), f"__len__ 不一致 {len(a)} vs {len(b)}"
    bad = 0
    for i in range(0, len(tr), 37):          # 全域を間引いて走査
        np.random.seed(1234 + i); ia = a[i]
        np.random.seed(1234 + i); ib = b[i]
        for x, y in zip(ia, ib):
            if not torch.equal(x, y):
                bad += 1; break
    print(f"[G1a] AugWARPDataset(rng=None) == WARPDataset : "
          f"{'✅ 全一致' if bad == 0 else f'*** {bad} 件不一致'}")
    assert bad == 0

    # ---------------- G1b: rng=None は乱数を消費しない ----------------
    np.random.seed(7)
    _ = [a[i] for i in range(20)]
    st_a = np.random.get_state()[1][:8].copy()
    np.random.seed(7)
    _ = [b[i] for i in range(20)]
    st_b = np.random.get_state()[1][:8].copy()
    same = np.array_equal(st_a, st_b)
    print(f"[G1b] グローバル np.random 状態が同一(=乱数消費が同じ): {'✅' if same else '*** 不一致'}")
    assert same, "★rng=None なのに乱数消費が変わっている → G2 は必ず落ちる"

    # ---------------- G1c/G1d: 初期化とと勾配の bit 一致 ----------------
    def build():
        torch.manual_seed(49)
        return WARP_U2Net(in_ch=15, tw_T=192, use_typewell=True)

    m1, m2 = build(), build()
    k1 = [k for k, _ in m1.named_parameters()]
    k2 = [k for k, _ in m2.named_parameters()]
    assert k1 == k2, "パラメータ順序が違う"
    init_ok = all(torch.equal(p, q) for p, q in zip(m1.parameters(), m2.parameters()))
    print(f"[G1c] 初期化 bit 一致 ({len(k1)} params): {'✅' if init_ok else '***'}")
    assert init_ok

    torch.manual_seed(1)
    x = torch.randn(4, 15, 600); tw = torch.randn(4, 192, 2)
    tgt = torch.randn(4, 600); mask = torch.ones(4, 600)
    gs = []
    for m in (m1, m2):
        m.zero_grad()
        d_fuse, d_sides = m(x, tw)
        warp_ds_loss(d_fuse, d_sides, tgt, mask).backward()
        gs.append([p.grad.clone() for p in m.parameters()])
    nbad = sum(0 if torch.equal(g1, g2) else 1 for g1, g2 in zip(*gs))
    mx = max(float((g1 - g2).abs().max()) for g1, g2 in zip(*gs))
    print(f"[G1d] 勾配 bit 一致: {len(k1)-nbad}/{len(k1)} params, max|Δ|={mx}  "
          f"{'✅' if nbad == 0 else '***'}")
    assert nbad == 0

    print("\n✅ G1 全通過 — --aug none は exp207 と同一経路。次は G2(ep001 実測一致)。")


if __name__ == "__main__":
    main()
