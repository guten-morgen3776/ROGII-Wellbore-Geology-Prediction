"""
exp229 案1-A(最小・推奨)— クロップ再アンカー整合修正の Dataset。

── 直す不整合 ────────────────────────────────────────────────────────────────
exp204 `WARPDataset.__getitem__`(train_warp.py L43-56)はランダムクロップ後、target を

    anchor    = true[s-1]           (s>0; s==0 なら last_tvt)
    tgt_delta = true[s:e] - anchor  ← **0点はクロップ先頭 s-1**

と取り直すのに、**特徴とルーラーは PS 基準のまま**渡している:

    tw_tokens[:,1] = tgrid - last_tvt   ← ruler の 0点が **PS の TVT**
    z_rel          = Z    - last_Z      ← 鉛直 level の 0点が **PS の Z**

推論は常に s=0(=実 PS アンカー)なので、この 0点ズレは **学習サンプルにだけ**、
しかも井ごとにランダムな定数 (true[s-1]-last_tvt) / (Z[s-1]-last_Z) だけ発生する
= 正真の train/infer 不整合(実測 757/773 井=97.9%、eval 点の 99.2% がクロップされる)。

★ 効き所は **ruler**: cross-attn は「今の delta=d のとき typewell GR はどう見えるか」を
   引く唯一の level 登録装置。その座標系の 0点が学習の ~98% でランダムにズレる
   → net は ruler を level 登録に使えず「レベル手掛かりへの依存を縮める」のが合理的応答
   → exp228 の under-warp(warp_amt≈0.27·max_exc+4, offset が SSE の 66%)と
     exp214 のルーラー寄与の弱さ(−0.26)を機序的に説明しうる。

── 案1-A(最小差分)───────────────────────────────────────────────────────────
**level 系 2ch(z_rel / ruler tvt_rel)だけ**をクロップアンカー基準へ再相対化する。

    z_rel[i]        -= z_rel[s-1]            →  Z[i]   - Z[s-1]
    tw_tokens[:,1]  -= (true[s-1] - last)    →  tgrid  - true[s-1]

md_since / frac / dxy(= along-hole 距離軸)は **案2 の領分**なので触らない(単一差分を保つ)。
s==0(推論・短井 nh<=L_max)では減算量が厳密に 0 → **推論経路は bit 恒等** = clean A/B。

MODE を切れば ablation(どちらの ch が効いたか)も同一コードで測れる。
"""
import numpy as np
import torch
from torch.utils.data import Dataset

# build_gr_features.py の列順:
#   [hgr, gr_d1, gr_d2, gr_env, gr_sm5, gr_sm15, gr_lstd, z_rel, dzdmd, dxdmd, dydmd, md_since, frac, dxy, azimuth]
Z_REL = 7          # z_rel = Z - last_Z
MD_SINCE = 11      # md_since = MD - last_MD (案1-A では触らない = 案1-B の領分)
TW_TVT_REL = 1     # tw_tokens = [tw_gr, tw_tvt_rel]

VALID_MODES = ("both", "zrel", "ruler", "off")


class ReanchorWARPDataset(Dataset):
    """exp204 WARPDataset と同一。差は「クロップ確定後、生単位で level 系 ch をアンカー基準に再相対化」のみ。

    MODE(class 変数):
      "both"  … 案1-A 本体(z_rel + ruler の両方を再アンカー)
      "zrel"  … z_rel のみ(ablation)
      "ruler" … ruler tvt_rel のみ(ablation)
      "off"   … 無変更 = exp204 原版と **bit 等価**(パリティ検証用)
    """
    MODE = "both"

    def __init__(self, wells, norm, L_max=2560, train=True):
        self.wells = wells
        self.norm = norm
        self.L_max = L_max
        self.train = train
        assert self.MODE in VALID_MODES, f"bad MODE={self.MODE}"

    def __len__(self):
        return len(self.wells)

    def __getitem__(self, i):
        w = self.wells[i]
        true = w["target_tvt"]
        last = w["last_tvt"]
        nh = len(true)

        # ★ RNG 消費は原版と完全同一(正規化は RNG を使わないので randint の位置は stream に無影響)
        if self.train and nh > self.L_max:
            s = np.random.randint(0, nh - self.L_max + 1)
            e = s + self.L_max
        else:
            s, e = 0, nh
        anchor = last if s == 0 else float(true[s - 1])

        feat_raw = w["features"]
        tw_raw = w["tw_tokens"]

        if s > 0 and self.MODE != "off":
            feat_raw = feat_raw.copy()
            tw_raw = tw_raw.copy()
            if self.MODE in ("both", "zrel"):
                # 生単位で定数を引く(正規化は affine なので順序は「生 → 正規化」でなければならない)
                c_z = float(feat_raw[s - 1, Z_REL])          # = Z[s-1] - last_Z
                feat_raw[:, Z_REL] -= np.float32(c_z)        # → Z[i] - Z[s-1]
            if self.MODE in ("both", "ruler"):
                c_t = np.float32(anchor - last)              # = true[s-1] - last_tvt
                tw_raw[:, TW_TVT_REL] -= c_t                 # → tgrid - true[s-1]

        feat = (feat_raw - self.norm["fmean"]) / self.norm["fstd"]
        tw = (tw_raw - self.norm["tmean"]) / self.norm["tstd"]
        tgt_delta = (true[s:e] - anchor).astype(np.float32)
        return (torch.from_numpy(feat[s:e].astype(np.float32)),   # (Lc, C)
                torch.from_numpy(tw.astype(np.float32)),           # (T, 2)
                torch.from_numpy(tgt_delta))                       # (Lc,)


def set_mode(mode):
    assert mode in VALID_MODES, f"bad mode={mode}"
    ReanchorWARPDataset.MODE = mode
    return mode
