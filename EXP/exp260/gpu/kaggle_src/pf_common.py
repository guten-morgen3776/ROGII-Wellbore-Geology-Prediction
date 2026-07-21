"""
exp160 共有: well 読込 + per-well prep (exp011 PF と完全一致するセットアップ)。

PF 高速化の検証は「同じ入力・同じ前処理から、正準 PF (exp011) と同一の答えを、
より速く出す」ことを示すのが目的。そのため prep_well は exp011 の
run_particle_filter 冒頭(L70-107)と **数値的に同一**になるよう作る:
  tw を TVT 昇順ソート, tw_gr は NaN を平均で埋める,
  gs = clip(nanstd(GR_known - interp(tw_gr@TVT_input)), 10, 60),
  ir = median((dt+dz)/dm) over 末尾30点 (dm>0, >=3点),
  gr_v = hw.GR を両方向 interpolate して ev 行を取り出す,
  clip 境界 = [tw_tvt[0]-100, tw_tvt[-1]+100].

prep が返す dict をすべての PF 実装(ref / numpy-vec / numba / torch)に渡す。
"""
import os
import glob
import numpy as np
import pandas as pd
import warnings

warnings.filterwarnings("ignore")

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))


def find_input_dir():
    cands = [
        "/kaggle/input/rogii-wellbore-geology-prediction",
        "/kaggle/input/competitions/rogii-wellbore-geology-prediction",
        os.path.join(_ROOT, "input"),
        os.path.join(os.getcwd(), "input"),
    ]
    for c in cands:
        if os.path.isfile(os.path.join(c, "sample_submission.csv")):
            return c
    hits = glob.glob("/kaggle/input/**/sample_submission.csv", recursive=True)
    if hits:
        return os.path.dirname(hits[0])
    raise FileNotFoundError("Cannot locate competition data")


def train_dir():
    return os.path.join(find_input_dir(), "train")


def list_train_wells(base=None):
    base = base or train_dir()
    return sorted(
        os.path.basename(f).split("__")[0]
        for f in glob.glob(os.path.join(base, "*__horizontal_well.csv"))
    )


def load_well(wid, base):
    hw = pd.read_csv(os.path.join(base, f"{wid}__horizontal_well.csv"))
    tw = pd.read_csv(os.path.join(base, f"{wid}__typewell.csv"))
    return hw, tw


def prep_well(wid, base=None):
    """exp011 run_particle_filter の前処理を再現し、PF が必要とする全配列/定数を返す。
    eval ゾーンが空 / known が少ない well は None。"""
    base = base or train_dir()
    hw, tw = load_well(wid, base)

    tw_s = tw.sort_values("TVT")
    tw_tvt = tw_s["TVT"].values.astype(np.float64)
    tw_gr = tw_s["GR"].fillna(tw_s["GR"].mean()).values.astype(np.float64)

    kn = hw[hw["TVT_input"].notna()]
    ev = hw[hw["TVT_input"].isna()]
    if len(ev) == 0 or len(kn) < 5:
        return None

    last = kn.iloc[-1]
    last_tvt = float(last["TVT_input"])
    last_Z = float(last["Z"])
    last_MD = float(last["MD"])

    tw_at_k = np.interp(kn["TVT_input"].values, tw_tvt, tw_gr)
    gs = float(np.clip(np.nanstd(kn["GR"].fillna(0).values - tw_at_k), 10.0, 60.0))

    tail = kn.tail(30)
    dt = np.diff(tail["TVT_input"].values)
    dz = np.diff(tail["Z"].values)
    dm = np.diff(tail["MD"].values)
    m = dm > 0
    ir = float(np.median((dt + dz)[m] / dm[m])) if m.sum() >= 3 else 0.0

    md_v = ev["MD"].values.astype(np.float64)
    z_v = ev["Z"].values.astype(np.float64)
    gr_interp = hw["GR"].interpolate(limit_direction="both").fillna(tw_gr.mean())
    gr_v = gr_interp.values.astype(np.float64)[ev.index]

    # true TVT (CV 用; test では存在しない)
    true = ev["TVT"].values.astype(np.float64) if "TVT" in hw.columns else None

    return dict(
        wid=wid,
        md_v=md_v, z_v=z_v, gr_v=gr_v, true=true,
        tw_tvt=tw_tvt, tw_gr=tw_gr,
        gs=gs, last_tvt=last_tvt, last_Z=last_Z, last_MD=last_MD, ir=ir,
        lo=float(tw_tvt[0] - 100), hi=float(tw_tvt[-1] + 100),
        n=len(ev),
    )


# exp011 と同一ハイパラ
MOM, VN, PN, RP, RR, RESAMP = 0.998, 0.002, 0.005, 0.1, 0.001, 0.5


def pooled_rmse(preds_by_well, preps):
    """preds_by_well: {wid: pred over eval zone}. preps: {wid: prep dict}.
    全 well の eval 点をプールした RMSE (公式 CV と同集計)。"""
    sse, n = 0.0, 0
    for wid, pred in preds_by_well.items():
        t = preps[wid]["true"]
        sse += float(np.sum((t - pred) ** 2))
        n += len(t)
    return float(np.sqrt(sse / n)), n
