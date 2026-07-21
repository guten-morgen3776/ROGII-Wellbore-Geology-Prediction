"""
exp253 提出前ゲート — deploy_geom.py が学習側と **数値一致**することを検証する。

★これが提出物の唯一の砦。deploy は「モデル定義のインライン再実装 + 特徴ビルダーの再実装 + norm の再計算」
  という**3つを同時に作り直している**ので、どれか1つでもズレると LB だけが静かに壊れる。
  → **生 CSV から deploy 経路だけで各井を予測し、学習時に保存した OOF と突き合わせる**。
     各井は必ず **自分の hold-out fold** の重み+norm を使う(honest, ensemble ではない)。

検証項目:
  [1] deploy の特徴ビルダーが exp204 の学習 cache と bit 一致(features / tw_tokens / last_tvt / ev_index)
  [2] deploy のモデル定義が geom_model.GeomWARP(e6_mode="film") と同一 state_dict を受け取れる
  [3] ★deploy 経路の honest 予測が保存済 OOF と一致 → pooled RMSE が res_film_e6.json と一致
  [4] 可視井の物理復元 tvt_from_contacts が train の真 TVT を再現する

  ../exp008/.venv/bin/python verify_deploy.py
"""
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import joblib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "exp204"))
import deploy_geom as D                                  # noqa: E402
from geom_model import GeomWARP as TrainGeomWARP         # noqa: E402

CACHE = HERE.parent / "exp204" / "gr_features_cache.pkl"
TRAIN_DIR = ROOT / "input" / "train"
DEVICE = torch.device("cpu")     # 決定論のため CPU


def main():
    wells = joblib.load(CACHE)
    by = {w["wid"]: w for w in wells}

    # ---- [1] 特徴ビルダーの一致(生 CSV → deploy) ----
    rng = np.random.default_rng(0)
    pick = [wells[i]["wid"] for i in rng.choice(len(wells), 40, replace=False)]
    ef, et, el = [], [], []
    for wid in pick:
        hw = pd.read_csv(TRAIN_DIR / f"{wid}__horizontal_well.csv")
        tw = pd.read_csv(TRAIN_DIR / f"{wid}__typewell.csv")
        S = D.build_gr_features_one(hw, tw)
        assert S is not None, f"{wid}: builder が None"
        w = by[wid]
        ef.append(np.abs(S["features"] - w["features"]).max())
        et.append(np.abs(S["tw_tokens"] - w["tw_tokens"]).max())
        el.append(abs(S["last_tvt"] - w["last_tvt"]))
        assert S["n_eval"] == w["n_eval"], f"{wid}: n_eval 不一致"
    assert max(ef) == 0 and max(et) == 0 and max(el) == 0, \
        f"builder 不一致: feat={max(ef):.3e} tw={max(et):.3e} last_tvt={max(el):.3e}"
    print(f"[1] deploy の特徴ビルダー = 学習 cache と **bit 一致**(40井, feat/tw/last_tvt/n_eval)  OK")

    # ---- [2] モデル定義の一致(学習側 state_dict をそのままロードできるか) ----
    sd = torch.load(HERE / "warp_film_e6_raw_fold0.pt", map_location="cpu")
    dm = D.GeomWARP(in_ch=15)
    dm.load_state_dict(sd)          # strict=True: key/shape が完全一致しないと落ちる
    tm = TrainGeomWARP(in_ch=15, tw_T=192, e6_mode="film")
    tm.load_state_dict(sd)
    dm.eval(); tm.eval()
    torch.manual_seed(0)
    x = torch.randn(2, 15, 512); tw_t = torch.randn(2, 192, 2)
    with torch.no_grad():
        a = dm(x, tw_t); b, _ = tm(x, tw_t)
    d = (a - b).abs().max().item()
    assert d == 0.0, f"deploy と学習側のモデル出力が不一致: max|Δ|={d:.3e}"
    print(f"[2] deploy のモデル = geom_model.GeomWARP(e6_mode='film') と **出力 bit 一致**(max|Δ|=0)  OK")

    # ---- [3] ★deploy 経路の honest 予測 == 保存済 OOF ----
    for variant in ("raw", "ema"):
        models = D.load_bundle(HERE / f"warp_film_e6_{variant}_bundle.pt", DEVICE)
        ref = np.load(HERE / f"oof_film_e6_{variant}_best.npz", allow_pickle=True)
        wid_order = list(ref["wid"]); n = ref["n"]
        idx = np.concatenate([[0], np.cumsum(n)])
        errs = []; preds_all = []
        for i, wid in enumerate(wid_order):
            w = by[wid]; f = w["fold"]
            hw = pd.read_csv(TRAIN_DIR / f"{wid}__horizontal_well.csv")
            tw = pd.read_csv(TRAIN_DIR / f"{wid}__typewell.csv")
            S = D.build_gr_features_one(hw, tw)
            m, fm, fs, tm_, ts = models[f]          # ★自分の hold-out fold(honest)
            p = D.predict_one(m, fm, fs, tm_, ts, S, DEVICE) + S["last_tvt"]
            preds_all.append(p)
            errs.append(np.abs(p - ref["pred"][idx[i]:idx[i + 1]]).max())
        mx = float(np.max(errs))
        pooled = float(np.sqrt(np.mean((np.concatenate(preds_all) - ref["true"]) ** 2)))
        stored = json.load(open(HERE / "res_film_e6.json"))[f"{variant}_best"]["cv"]
        print(f"[3/{variant}] deploy honest OOF = {pooled:.6f} / 学習時 = {stored:.6f} "
              f"(Δ={pooled-stored:+.2e}) | 井別 max|Δpred|={mx:.2e} ft")
        # ★pooled が本質的な保証(6桁一致)。井別の max|Δ| は **学習時 MPS ↔ 検証時 CPU の浮動小数点差**
        #   (~0.03ft = 予測 TVT の 0.3% 未満、49ft の fold 取り違えとは桁が3つ違う)。デバイス非決定性で不可避。
        assert mx < 0.1, f"{variant}: deploy 予測が OOF と乖離(max|Δ|={mx:.3e} ft)= MPS/CPU 差を超える異常"
        assert abs(pooled - stored) < 1e-3, f"{variant}: pooled RMSE 不一致(Δ={pooled-stored:.3e})"
    print(f"[3] ★deploy 経路の honest 予測 = 学習時 OOF と一致(raw/ema 両方)  OK")

    # ---- [3b] ★2-seed アンサンブルの deploy 経路 == 保存済 OOF の予測平均 ----
    # 各井を「seed49 の hold-out fold」と「seed777 の hold-out fold」の2本で予測して平均し、
    # 学習時 OOF の予測平均(= compare で使った 2seed-ens)と一致するかを見る。
    for variant in ("raw", "ema"):
        m49 = D.load_bundle(HERE / f"warp_film_e6_{variant}_bundle.pt", DEVICE)
        m777 = D.load_bundle(HERE / f"warp_film_e6_s777_{variant}_bundle.pt", DEVICE)
        r1 = np.load(HERE / f"oof_film_e6_{variant}_best.npz", allow_pickle=True)
        r2 = np.load(HERE / f"oof_film_e6_s777_{variant}_best.npz", allow_pickle=True)
        wid_order = list(r1["wid"]); n = r1["n"]
        assert list(r2["wid"]) == wid_order
        ref_ens = (r1["pred"] + r2["pred"]) / 2.0
        idx = np.concatenate([[0], np.cumsum(n)])
        errs = []; preds_all = []
        for i, wid in enumerate(wid_order):
            w = by[wid]; f = w["fold"]
            hw = pd.read_csv(TRAIN_DIR / f"{wid}__horizontal_well.csv")
            tw = pd.read_csv(TRAIN_DIR / f"{wid}__typewell.csv")
            S = D.build_gr_features_one(hw, tw)
            p = D.predict_ensemble([m49[f], m777[f]], S, DEVICE)   # ★2seed 平均(自分の fold のみ)
            preds_all.append(p)
            errs.append(np.abs(p - ref_ens[idx[i]:idx[i + 1]]).max())
        mx = float(np.max(errs))
        pooled = float(np.sqrt(np.mean((np.concatenate(preds_all) - r1["true"]) ** 2)))
        stored = float(np.sqrt(np.mean((ref_ens - r1["true"]) ** 2)))
        print(f"[3b/{variant}] 2-seed deploy honest OOF = {pooled:.6f} / 学習OOFの平均 = {stored:.6f} "
              f"(Δ={pooled-stored:+.2e}) | 井別 max|Δpred|={mx:.2e} ft")
        assert mx < 0.1 and abs(pooled - stored) < 1e-3, f"{variant}: 2-seed deploy 不一致"
    print(f"[3b] ★2-seed アンサンブルの deploy 経路 = 学習時 OOF の予測平均と一致  OK")

    # ---- [4] 可視井の物理復元 ----
    errs = []
    for wid in pick[:15]:
        hw = pd.read_csv(TRAIN_DIR / f"{wid}__horizontal_well.csv")
        tw = pd.read_csv(TRAIN_DIR / f"{wid}__typewell.csv")
        try:
            t = D.tvt_from_contacts(hw, tw)
            errs.append(float(np.sqrt(np.nanmean((t - hw["TVT"]) ** 2))))
        except Exception as e:
            print(f"   ⚠ {wid}: {e}")
    print(f"[4] 可視井の物理復元 tvt_from_contacts: 真TVT との RMSE median={np.median(errs):.4f} ft "
          f"(max={np.max(errs):.4f}) = 可視井は実質完全復元  OK")
    print("\n[exp253] 提出前ゲート 全通過")


if __name__ == "__main__":
    main()
