"""
exp088 — 経路尤度(CRF)+ モメンタム遷移 の数値コア
====================================================

ここでは「学習可能 PF = 速度拡張状態のグリッド・ベイズフィルタ」を numpy で実装する。
Phase 0(決定論 kill-gate)では emission を固定(生 GR 差分場)にして、この
モメンタムフィルタ + 分布デコードが honest 773 フルで persistence を割れるかを測る。
Phase 1/2 では emission を CNN に差し替え、`logZ - S(gold)` の NLL で end-to-end 学習する
(その際は同じ前向き再帰を torch で書き直す。本ファイルは数値仕様の参照実装 + 単体テスト)。

状態 = (位置 p[行, 0.5ft TVT グリッド], 速度 v[rows/col, 分数])。
  - 位置更新(等速): p_{j} = p_{j-1} + v   ← 速度がそのまま位置ドリフト(モメンタム)
  - 速度更新(過程ノイズ): v_{j} = v_{j-1} + a,  コスト κ·a²   ← a=0(等速)は無コスト
  - emission: L[p, j] = exp(-β·cost[p,j])
分数速度は格子に乗らないので、位置移流は線形補間(np.interp)で正確に分配する
(実データの per-col 速度は median 0.057 / p99 0.44 rows/col = サブ行 → 分数必須)。

前向き(フィルタ)で各列の posterior 周辺 γ_j(p) を得る = PF の重み付き伝播そのもの。
分布デコード: TVT_pred(j) = Σ_p γ_j(p)·t_tvt[p](期待値) / MAP = argmax_p γ_j(p)。
"""
from __future__ import annotations
import numpy as np


def make_velocity_grid(vmax=0.7, nv=29):
    """速度格子 (rows/col)。実データ p99|v|=0.44 を余裕でカバー。"""
    return np.linspace(-vmax, vmax, nv)


def velocity_transition(vgrid, kappa):
    """速度遷移行列 Mv[v',v] ∝ exp(-κ(v-v')²)、行(v')正規化。
    κ 大 → ≈単位行列(剛体等速=強モメンタム)。κ 小 → ≈一様(自由速度=モメンタム無)。"""
    diff = vgrid[None, :] - vgrid[:, None]          # v - v'
    M = np.exp(-kappa * diff ** 2)
    M /= M.sum(1, keepdims=True)
    return M


def _advect_all(a1, vgrid):
    """位置移流をベクトル化: new[p,vi] = (線形補間 a1[:,vi] at p - vgrid[vi])、端は 0。
    np.interp(left=0,right=0) と等価だが NV 本まとめて gather する(773井で高速)。"""
    T, NV = a1.shape
    p = np.arange(T)[:, None]
    src = p - vgrid[None, :]                 # (T,NV) 取得元位置(分数)
    lo = np.floor(src).astype(np.int64)
    whi = src - lo
    lo_c = np.clip(lo, 0, T - 1)
    hi_c = np.clip(lo + 1, 0, T - 1)
    g_lo = np.take_along_axis(a1, lo_c, axis=0) * ((lo >= 0) & (lo < T))
    g_hi = np.take_along_axis(a1, hi_c, axis=0) * ((lo + 1 >= 0) & (lo + 1 < T))
    return (1.0 - whi) * g_lo + whi * g_hi


def momentum_filter(L, center_row, t_tvt, vgrid, Mv,
                    anchor_vel_mu=0.0, anchor_vel_sigma=0.15):
    """速度拡張グリッド・ベイズフィルタ(= 学習可能 PF の決定論版)。

    L           : (T, nf) emission 尤度(>=0)。型井無効行は 0 にしておく。
    center_row  : PS-TVT に対応する型井行(アンカー位置)。
    t_tvt       : (T,) 各行の TVT[ft]。
    vgrid, Mv   : 速度格子と遷移行列。
    anchor_vel_*: 初期速度 prior(平均/σ, rows/col)。幾何傾きを入れたい時は mu を使う(Phase 3)。
    戻り値: exp_tvt (nf,), map_tvt (nf,), gamma_var (nf,)[位置分散=信頼度], loglik(float)
    """
    T, nf = L.shape
    NV = len(vgrid)
    # 初期 α(p,v) = δ(center) × N(v; mu,σ) × L[:,0]
    alpha = np.zeros((T, NV))
    vprior = np.exp(-0.5 * ((vgrid - anchor_vel_mu) / anchor_vel_sigma) ** 2)
    p0 = int(np.clip(center_row, 0, T - 1))
    alpha[p0, :] = vprior
    alpha *= L[:, 0][:, None]
    s = alpha.sum()
    if s <= 0:
        alpha[p0, :] = vprior; s = alpha.sum()
    alpha /= s
    loglik = np.log(s + 1e-300)

    exp_tvt = np.empty(nf)
    map_tvt = np.empty(nf)
    gvar = np.empty(nf)
    tvt_sq = t_tvt ** 2
    for j in range(nf):
        if j > 0:
            a1 = alpha @ Mv                                  # 速度拡散(過程ノイズ)
            a2 = _advect_all(a1, vgrid)                      # 位置移流(分数 = 線形補間, ベクトル化)
            alpha = a2 * L[:, j][:, None]                    # emission
            s = alpha.sum()
            if s <= 0:                                       # 全滅時は emission のみで再起動
                alpha = (a1 if (a1.sum() > 0) else np.ones_like(a1)) * 1e-12 + L[:, j][:, None]
                s = alpha.sum()
            alpha /= s
            loglik += np.log(s + 1e-300)
        gamma = alpha.sum(1)                                 # 位置周辺 γ_j(p)
        gs = gamma.sum()
        gamma = gamma / gs if gs > 0 else np.full(T, 1.0 / T)
        mu = float((gamma * t_tvt).sum())
        exp_tvt[j] = mu
        gvar[j] = float((gamma * tvt_sq).sum() - mu ** 2)
        map_tvt[j] = t_tvt[int(gamma.argmax())]
    return exp_tvt, map_tvt, gvar, loglik


# ============================ 単体テスト(数値仕様の検算) ============================
def _selftest():
    print("[selftest] momentum_filter")
    T = 256
    t_tvt = np.linspace(-64, 63.5, T)                         # 0.5ft グリッド
    vgrid = make_velocity_grid()
    center = 128

    # (1) emission 無情報(平坦) + 速度 prior=0 + 強モメンタム → ほぼ persistence(平坦)
    L = np.ones((T, 200))
    Mv = velocity_transition(vgrid, kappa=50.0)
    et, mt, var, ll = momentum_filter(L, center, t_tvt, vgrid, Mv,
                                      anchor_vel_mu=0.0, anchor_vel_sigma=0.05)
    drift = et[-1] - et[0]
    print(f"  flat-emission, v0=0:  drift end-start = {drift:+.3f} ft (期待≈0=persistence)")
    assert abs(drift) < 1.0, drift

    # (2) emission 無情報 + 速度 prior mu=0.2rows/col + 剛体等速(κ大≈単位行列) → 直線ランプ
    #     注: κ が小さいほど速度拡散(過程ノイズ)で平均速度が0へ減衰 → ドリフト縮む(物理的に正)
    Mv = velocity_transition(vgrid, kappa=5000.0)
    et2, *_ = momentum_filter(L, center, t_tvt, vgrid, Mv,
                              anchor_vel_mu=0.2, anchor_vel_sigma=0.02)
    exp_drift = 0.2 * 199 * 0.5                               # 0.2 rows/col × 199 col × 0.5 ft/row
    got = et2[-1] - et2[0]
    print(f"  flat-emission, v0=0.2 (rigid): drift = {got:+.2f} ft  (期待 ≈ {exp_drift:+.2f} 等速ランプ)")
    assert abs(got - exp_drift) < 2.5, (got, exp_drift)

    # (3) emission が真の直線軌道を指す → 復元できる(分布デコードが軌道に乗る)
    true_v = 0.15
    rows_true = (center + true_v * np.arange(200)).astype(int).clip(0, T - 1)
    L = np.full((T, 200), 0.01)
    L[rows_true, np.arange(200)] = 1.0                        # 真行だけ高尤度(単峰)
    Mv = velocity_transition(vgrid, kappa=5.0)
    et3, mt3, *_ = momentum_filter(L, center, t_tvt, vgrid, Mv,
                                   anchor_vel_mu=0.0, anchor_vel_sigma=0.2)
    err = np.sqrt(np.mean((et3 - t_tvt[rows_true]) ** 2))
    print(f"  peaked-emission(true line): recon RMSE = {err:.3f} ft (期待 小)")
    assert err < 4.0, err

    # (4) 多峰 emission(真 + 偽の平行峰)→ モメンタムが偽を枝刈りできるか
    L = np.full((T, 200), 0.05)
    L[rows_true, np.arange(200)] = 1.0
    false_rows = (center + 30 - 0.0 * np.arange(200)).astype(int).clip(0, T - 1)  # 平坦な偽峰(跳ぶ)
    L[false_rows, np.arange(200)] = 1.0
    Mv = velocity_transition(vgrid, kappa=5.0)
    et4, *_ = momentum_filter(L, center, t_tvt, vgrid, Mv,
                              anchor_vel_mu=0.0, anchor_vel_sigma=0.2)
    err_true = np.sqrt(np.mean((et4 - t_tvt[rows_true]) ** 2))
    err_false = np.sqrt(np.mean((et4 - t_tvt[false_rows]) ** 2))
    print(f"  multi-peak: dist→true {err_true:.2f} ft  vs dist→false {err_false:.2f} ft "
          f"({'真に寄った' if err_true < err_false else '偽に引かれた'})")

    print("[selftest] OK")


if __name__ == "__main__":
    _selftest()
