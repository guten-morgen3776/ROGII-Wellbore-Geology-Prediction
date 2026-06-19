"""
exp079 — exp059(ローカル最高精度 = honest stack)の per-point OOF 予測を復元し、
水平井ごとに「eval zone の予測 TVT」を再構成してキャッシュする。

予測 = exp059 確定ブレンド  d_blend = 0.90 * d41 + 0.10 * d_sub1   (w(exp041)=0.90, pooled 8.305)
  - d41    : exp041 gated combiner per-point OOF delta (a_w*sel + b_w*uk)  -- combiner で復元(~3s)
  - d_sub1 : ridge-sp45 sub_1(LGB×3+CB×2+Ridge)tw-fold OOF delta -- EXP/exp059/sub1_oof_all.npz から読込

絶対 TVT(eval zone)= last_known_tvt + d_blend
  last_known_tvt = 水平井 CSV の TVT_input 最終既知値(PS 直前のアンカー)。
  検算: last_known + target == 真 TVT(max|Δ| ~6e-4 ft, 丸めのみ)で確認済(exp079 verify)。

出力: EXP/exp079/pred_cache.npz
  well(U8), blend_delta(f8), d41(f8), d_sub1(f8), target(f8), sel(f8), uk(f8)  ※すべて npz 点順
"""
import os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp059"))
sys.path.insert(0, os.path.join(ROOT, "EXP", "exp041"))

W_EXP041 = 0.90  # exp059 確定ブレンド重み(exp041 寄り)


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def reconstruct(cache=os.path.join(HERE, "pred_cache.npz"), force=False):
    if os.path.exists(cache) and not force:
        log(f"load cache {cache}")
        return np.load(cache, allow_pickle=True)

    import exp059_run as E

    # 1) canonical 点順 + components
    d = np.load(os.path.join(ROOT, "EXP", "exp034", "exp034_components.npz"), allow_pickle=True)
    sel = d["sel_delta"].astype(np.float64)
    uk = d["uk_delta"].astype(np.float64)
    tgt = d["target"].astype(np.float64)
    well = d["well"].astype(str)
    log(f"npz points={len(tgt):,} flat={np.sqrt(np.mean(tgt**2)):.4f}")

    # 2) exp041 per-point OOF delta(combiner gate を復元 ~3s)
    aw, bw, group_map, fmap_tw, pooled41 = E.build_exp041_oof()
    a_pt = np.array([aw[w] for w in well])
    b_pt = np.array([bw[w] for w in well])
    d41 = a_pt * sel + b_pt * uk
    r41 = float(np.sqrt(np.mean((d41 - tgt) ** 2)))
    log(f"exp041 per-point pooled = {r41:.4f} (expect {pooled41:.4f})")

    # 3) sub_1 OOF delta(キャッシュ読込, LGB×3+CB×2+Ridge tw-fold)
    z = np.load(os.path.join(ROOT, "EXP", "exp059", "sub1_oof_all.npz"))
    d_sub1 = z["d_sub1"].astype(np.float64)
    r_sub1 = float(np.sqrt(np.mean((d_sub1 - tgt) ** 2)))
    log(f"sub_1 OOF pooled = {r_sub1:.4f} (expect 10.6326)")

    # 4) 確定ブレンド
    blend = W_EXP041 * d41 + (1 - W_EXP041) * d_sub1
    rb = float(np.sqrt(np.mean((blend - tgt) ** 2)))
    log(f"blend(w={W_EXP041}) pooled = {rb:.4f} (expect 8.3049)")

    np.savez_compressed(cache, well=well, blend_delta=blend, d41=d41,
                        d_sub1=d_sub1, target=tgt, sel=sel, uk=uk)
    log(f"saved {cache}")
    return np.load(cache, allow_pickle=True)


if __name__ == "__main__":
    reconstruct(force="--force" in sys.argv)
