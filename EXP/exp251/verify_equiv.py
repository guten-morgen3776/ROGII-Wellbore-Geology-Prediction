"""
exp251 健全性ゲート — base アームが exp204 WARP_U2Net と**厳密に同一構造**であることを検算する。

1) state_dict の key/shape が完全一致
2) exp207 の学習済み重み(warp_raw_fold0.pt)を base へ strict=True でロードでき、
   exp204 WARP_U2Net と **同一入力に対し出力が bit 一致**(atol=0)
3) 各 ablation アームのパラメータ数を一覧(何が減ったかを可視化)

  ../exp008/.venv/bin/python verify_equiv.py
"""
import sys
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "exp204"))
from ablation_model import AblationWARP, ARMS          # noqa: E402
from warp_model import WARP_U2Net                       # noqa: E402

EXP207_W = HERE.parent / "exp207" / "warp_raw_fold0.pt"


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def main():
    torch.manual_seed(0)
    ref = WARP_U2Net(in_ch=15, tw_T=192)
    new = AblationWARP(in_ch=15, tw_T=192)

    # --- 1) key/shape 一致 ---
    kr = {k: tuple(v.shape) for k, v in ref.state_dict().items()}
    kn = {k: tuple(v.shape) for k, v in new.state_dict().items()}
    assert kr.keys() == kn.keys(), (f"key mismatch\nonly ref: {sorted(kr.keys()-kn.keys())[:5]}\n"
                                    f"only new: {sorted(kn.keys()-kr.keys())[:5]}")
    bad = [k for k in kr if kr[k] != kn[k]]
    assert not bad, f"shape mismatch: {bad[:5]}"
    print(f"[1] state_dict key/shape 完全一致 ({len(kr)} keys, params={n_params(ref):,})  OK")

    # --- 2) exp207 重みロード → 出力 bit 一致 ---
    if EXP207_W.exists():
        sd = torch.load(EXP207_W, map_location="cpu")
        ref.load_state_dict(sd); new.load_state_dict(sd)   # strict=True(既定)
        ref.eval(); new.eval()
        x = torch.randn(2, 15, 512); tw = torch.randn(2, 192, 2)
        with torch.no_grad():
            fr, sr = ref(x, tw)
            fn, sn = new(x, tw)
        assert torch.equal(fr, fn), f"fuse mismatch, max|d|={(fr-fn).abs().max():.3e}"
        for a, b in zip(sr, sn):
            assert torch.equal(a, b)
        print(f"[2] exp207 warp_raw_fold0.pt ロード → exp204 と出力 bit 一致 (max|d|=0)  OK")
    else:
        print(f"[2] SKIP: {EXP207_W} が無い")

    # --- 3) 各アームのパラメータ数 ---
    print("\n[3] アーム別パラメータ数:")
    base_n = None
    for name, kw in ARMS.items():
        m = AblationWARP(in_ch=15, tw_T=192, **kw)
        n = n_params(m)
        if base_n is None:
            base_n = n
        print(f"    {name:9s} {n:>10,}  ({100*n/base_n:6.1f}% of base)  {kw}")


if __name__ == "__main__":
    main()
