"""
exp171 — exp160 numba_grid PF の「ステップごと計装トレーサ」。

目的: exp160(=exp011 の numba_grid 高速版, LB8.929)の PF を **1ビットも変えずに**
      走らせ、773 井 全評価点について「各ステップで PF が GR にどう追従し、
      どのタイミングでどう外し、回復するか」を追える per-step 診断量を吐く。

核心: pf_numba._ens を直接呼ぶと per-seed×per-step の pred 行列 preds(Sd,n) と
      lik(Sd) がそのまま得られる。exp160 run_ens はこれを lik 重み平均に潰すだけ
      なので、同じ seeds(SeedSequence(12345))で呼べば

          pred = (weights[:,None]*preds).sum(0)  ==  run_ens 出力(bit一致, 検証済 diff=0.0000)

      が成立し、加えて **seed 間の重み付きばらつき seed_std**(=PF自身の自信/発散度)も
      無償で取れる。GR 追従は eg=interp(tvt, tw) を使う尤度そのものなので、
      pred/true における期待GR eg_pred/eg_true と観測GR の残差を並べれば
      「GRに合っているのに外している(=GR選好の誤マッチ, exp096/126)」対
      「GR平坦で漂流(=過少決定, exp151)」を step 単位で切り分けられる。

出力は raw per-step 配列のみ(閾値やイベント判定は analyze 側で後段実施=再band可能)。
"""
import os
import sys
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_EXP160 = os.path.abspath(os.path.join(_HERE, "..", "exp160"))
if _EXP160 not in sys.path:
    sys.path.insert(0, _EXP160)

import pf_numba  # noqa: E402  (exp160 の numba_grid PF)


def trace_well(S, n_seeds=128, n_particles=500, scale=5.0):
    """1 井の PF を走らせ per-step 診断量 dict を返す(pred は exp160 と bit一致)。"""
    md_v, z_v, gr_v = S["md_v"], S["z_v"], S["gr_v"]
    tw_tvt, tw_gr = S["tw_tvt"], S["tw_gr"]
    true = S["true"]
    Sd, N, n = n_seeds, n_particles, len(md_v)

    gg, vmin, step = pf_numba._build_grid(tw_tvt, tw_gr)
    preds = np.empty((Sd, n))
    # exp160 と同一: numba MT の連番seed相関を避けるため SeedSequence 分散シード
    seeds = np.random.SeedSequence(12345).generate_state(Sd).astype(np.int64)
    liks = pf_numba._ens(
        md_v, z_v, gr_v, tw_tvt, tw_gr, gg, vmin, step, True,
        S["gs"], S["last_tvt"], S["last_Z"], S["last_MD"], S["ir"],
        S["lo"], S["hi"], N, Sd, seeds, preds,
    )

    # --- lik 重みアンサンブル(exp160 run_ens と同一)---
    weights = np.exp((liks - liks.max()) / scale)
    weights /= weights.sum()
    pred = (weights[:, None] * preds).sum(0)                    # == run_ens (bit一致)
    seed_std = np.sqrt(np.maximum((weights[:, None] * (preds - pred) ** 2).sum(0), 0.0))
    seed_std_u = preds.std(0)                                   # 無重みの全seed不一致(発散度)
    # seed 分布の分位(片側テール): 予測がどちら向きに割れているか
    p10 = np.percentile(preds, 10, axis=0)
    p90 = np.percentile(preds, 90, axis=0)

    # --- GR 追従診断 ---
    tw_grad = np.gradient(tw_gr, tw_tvt)
    abs_grad = np.abs(tw_grad)
    eg_pred = np.interp(pred, tw_tvt, tw_gr)
    eg_true = np.interp(true, tw_tvt, tw_gr)
    grad_true = np.interp(true, tw_tvt, abs_grad)               # 低=GR平坦=局在化困難(過少決定)
    grad_pred = np.interp(pred, tw_tvt, abs_grad)

    err = pred - true
    dist_ps = md_v - S["last_MD"]
    persist_err = np.full(n, S["last_tvt"] - 0.0)               # placeholder; 下で true 引く
    persist_err = S["last_tvt"] - true                          # flat persistence の誤差

    d_true = np.empty(n); d_true[0] = 0.0; d_true[1:] = np.diff(true)   # 断層/ジャンプ検出
    d_pred = np.empty(n); d_pred[0] = 0.0; d_pred[1:] = np.diff(pred)
    d_z = np.empty(n); d_z[0] = 0.0; d_z[1:] = np.diff(z_v)

    return dict(
        wid=S["wid"], n=n,
        # per-well scalars (meta)
        last_tvt=float(S["last_tvt"]), last_Z=float(S["last_Z"]),
        last_MD=float(S["last_MD"]), ir=float(S["ir"]), gs=float(S["gs"]),
        rmse=float(np.sqrt(np.mean(err ** 2))),
        persist_rmse=float(np.sqrt(np.mean(persist_err ** 2))),
        w_eff=float(1.0 / np.sum(weights ** 2)),               # 有効seed数(発散時 小)
        # per-step arrays (float32 で保存)
        md=md_v, dist_ps=dist_ps, z=z_v, gr=gr_v,
        true=true, pred=pred, err=err, persist_err=persist_err,
        seed_std=seed_std, seed_std_u=seed_std_u, p10=p10, p90=p90,
        eg_pred=eg_pred, eg_true=eg_true,
        gr_res_pred=gr_v - eg_pred, gr_res_true=gr_v - eg_true,
        grad_true=grad_true, grad_pred=grad_pred,
        d_true=d_true, d_pred=d_pred, d_z=d_z,
    )


# per-step で parquet に落とす列(float32)
STEP_COLS = [
    "md", "dist_ps", "z", "gr", "true", "pred", "err", "persist_err",
    "seed_std", "seed_std_u", "p10", "p90",
    "eg_pred", "eg_true", "gr_res_pred", "gr_res_true",
    "grad_true", "grad_pred", "d_true", "d_pred", "d_z",
]
META_COLS = ["wid", "n", "last_tvt", "last_Z", "last_MD", "ir", "gs",
             "rmse", "persist_rmse", "w_eff"]
