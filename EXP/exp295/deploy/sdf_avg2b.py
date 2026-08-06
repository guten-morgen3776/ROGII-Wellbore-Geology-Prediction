"""exp295 deploy 共通部 — CNN-SDF アームを `avg2b`(v3.51 + v3.7)に差し替えるパッチ。

exp292 エンジン(5アーム)と exp293 エンジン(6アーム F6)は **`compute_sdf_drift` が
バイト同一**なので、SDF 経路のパッチはここに1本化して両方から import する
(fork すると片方だけ直す事故が起きる = exp282/exp293 と同じ作法)。

  feat(ModelB / TabM の `sdf_base_d` と cross 列) = **v3.1 のみ** 5fold 場平均 → argmin  … 不変
  arm (線形層の CNN-SDF アーム)                   = **v3.51 + v3.7** 10モデル場平均 → argmin … ★差し替え

★v3.1 を arm から抜く理由([../README.md](../README.md) §7-5): ModelB は 411列の SDF 43列を
  v3.1 由来で持っており、v3.1 は既にスタック内に居る。実測 ρ_level(vs ModelB) =
  v3.1 **0.7538** > v3.51 0.7312 > v3.7 **0.6883**。
★feat は変えられない(変えると ModelB / TabM の再学習が要る)ので、deploy の forward は
  5(v3.1) + 5(v3.51) + 5(v3.7) = **15モデル**になる(現行 10モデルから 1.5倍)。
"""
from __future__ import annotations

# =====================================================================
# エンジン本体へのパッチ(すべてアンカー一意を呼び出し側で検査する)
# =====================================================================
SDF_PATCHES = [
    # ---- 1) compute_sdf_drift のシグネチャに v3.7 を足す ----
    ('def compute_sdf_drift(test_df: pd.DataFrame, data_root: Path, sdf_code: Path,\n'
     '                      sdf_weight: Path, decode: str = "argmin",\n'
     '                      sdf_weight2: Path | None = None):',
     'def compute_sdf_drift(test_df: pd.DataFrame, data_root: Path, sdf_code: Path,\n'
     '                      sdf_weight: Path, decode: str = "argmin",\n'
     '                      sdf_weight2: Path | None = None,\n'
     '                      sdf_weight3: Path | None = None):'),

    # ---- 2) docstring(戻り値の説明)----
    ('      arm_drift  … v3.1+v3.51 の 10モデル場平均 → argmin → **savgol(101,3) future**\n'
     '                   (= exp284 `avg_argmin_sg`, standalone 7.4904。ブレンド用アーム)',
     '      arm_drift  … ★**v3.51+v3.7** の 10モデル場平均 → argmin(savgol 無し)\n'
     '                   (= exp295 `avg2b_argmin`, standalone 7.4087。ブレンド用アーム)\n'
     '                   ★**v3.1 は arm に入れない**。ModelB の 43特徴が既に v3.1 由来なので、\n'
     '                     arm にも入れると二重計上になり ρ_level が上がる(exp295 §7-5)。'),

    # ---- 3) v3.7 の 5fold をロードする ----
    ('    models = _load(sdf_weight, "v3.1")\n'
     '    if sdf_weight2 is None:\n'
     '        raise RuntimeError("[sdf] exp287 は 2バンドル必須(SDF_ASSET2 が解決できていない)")\n'
     '    models2 = _load(sdf_weight2, "v3.51")\n'
     '    print(f"[sdf] device={sdf_device} decode={decode} folds={len(models)}+{len(models2)} "\n'
     '          f"(feat=v3.1 argmin / arm=10模型平均 argmin+savgol)", flush=True)',
     '    models = _load(sdf_weight, "v3.1")          # ★feat 専用(ModelB/TabM の 43列の源)\n'
     '    if sdf_weight2 is None:\n'
     '        raise RuntimeError("[sdf] exp295 は 3バンドル必須(SDF_ASSET2 が解決できていない)")\n'
     '    if sdf_weight3 is None:\n'
     '        raise RuntimeError("[sdf] exp295 は 3バンドル必須(SDF_ASSET3=v3.7 が解決できていない)")\n'
     '    models2 = _load(sdf_weight2, "v3.51")       # ★arm の 1/2\n'
     '    models3 = _load(sdf_weight3, "v3.7")        # ★arm の 2/2(exp295 で追加)\n'
     '    print(f"[sdf] device={sdf_device} decode={decode} "\n'
     '          f"folds={len(models)}+{len(models2)}+{len(models3)} "\n'
     '          f"(feat=v3.1 argmin / ★arm=v3.51+v3.7 の10モデル平均 argmin, savgol 無し)", flush=True)'),

    # ---- 4) forward に v3.7 を足す ----
    ('        with torch.no_grad():\n'
     '            outs = [mm(batch) for mm in models]\n'
     '            outs2 = [mm(batch) for mm in models2]\n'
     '        sa = [o["sdf"][0, 0].float().cpu().numpy() for o in outs]\n'
     '        ga = [o["seg"][0, 0].float().cpu().numpy() for o in outs]\n'
     '        sb = [o["sdf"][0, 0].float().cpu().numpy() for o in outs2]\n'
     '        gb = [o["seg"][0, 0].float().cpu().numpy() for o in outs2]',
     '        with torch.no_grad():\n'
     '            outs = [mm(batch) for mm in models]\n'
     '            outs2 = [mm(batch) for mm in models2]\n'
     '            outs3 = [mm(batch) for mm in models3]      # ★exp295: v3.7\n'
     '        sa = [o["sdf"][0, 0].float().cpu().numpy() for o in outs]\n'
     '        ga = [o["seg"][0, 0].float().cpu().numpy() for o in outs]\n'
     '        sb = [o["sdf"][0, 0].float().cpu().numpy() for o in outs2]\n'
     '        gb = [o["seg"][0, 0].float().cpu().numpy() for o in outs2]\n'
     '        sc = [o["sdf"][0, 0].float().cpu().numpy() for o in outs3]\n'
     '        gc = [o["seg"][0, 0].float().cpu().numpy() for o in outs3]'),

    # ---- 5) ★アーム = v3.51 + v3.7(v3.1 を混ぜない)----
    ('        # ★(2) アーム用: 10モデル場平均 → argmin(**savgol 無し** = exp284 avg_argmin)\n'
     '        #    exp292 のブレンド重みは savgol 無しのアームで fit している。\n'
     '        #    exp287 §6-6 の追試で単体は sg が良いのにブレンド後は逆転すると判明済み。\n'
     '        pred_arm = _decode_to_full(np.mean(sa + sb, axis=0), np.mean(ga + gb, axis=0))',
     '        # ★★(2) アーム用: **v3.51 + v3.7** の 10モデル場平均 → argmin(savgol 無し)\n'
     '        #    = exp295 `avg2b_argmin`(standalone 7.4087)。**v3.1(sa/ga)は使わない**。\n'
     '        #    exp295 §7-5: v3.1 は ModelB の 43特徴として既にスタック内に居るので、\n'
     '        #    arm にも入れると ρ_level(vs ModelB) が 0.7409 → 0.7715 に上がって損をする。\n'
     '        pred_arm = _decode_to_full(np.mean(sb + sc, axis=0), np.mean(gb + gc, axis=0))'),

    # ---- 6) 後始末 ----
    ('    del models, models2', '    del models, models2, models3'),

    # ---- 7) feat/arm タグと配線ゲート ----
    ('    arm_drift = _to_drift(arm_tvt_map, "arm_avg_argmin")\n'
     '    # ★savgol を外したので feat と arm を分けているのは **2バンドル平均のみ**。\n'
     '    #   同一なら v3.51 が読めていない = 配線ミス。\n'
     '    if float(np.max(np.abs(feat_drift - arm_drift))) < 1e-6:\n'
     '        raise RuntimeError("[sdf] feat と arm が同一。2バンドル(v3.1+v3.51)平均が効いていない")',
     '    arm_drift = _to_drift(arm_tvt_map, "arm_avg2b_argmin")\n'
     '    # ★exp295: feat(v3.1 単独)と arm(v3.51+v3.7)は **バンドル集合が交わらない**ので、\n'
     '    #   同一になることはあり得ない。同一なら配線ミス。\n'
     '    if float(np.max(np.abs(feat_drift - arm_drift))) < 1e-6:\n'
     '        raise RuntimeError("[sdf] feat と arm が同一。avg2b(v3.51+v3.7)平均が効いていない")'),

    # ---- 8) 呼び出し側に v3.7 を渡す ----
    ('    sdf_d, sdf_arm_d = compute_sdf_drift(test_df, data_root, sdf_code, sdf_weight, decode=SDF_DECODE,\n'
     '                                         sdf_weight2=cfg["SDF_ASSET2"] / "weights")',
     '    sdf_d, sdf_arm_d = compute_sdf_drift(test_df, data_root, sdf_code, sdf_weight, decode=SDF_DECODE,\n'
     '                                         sdf_weight2=cfg["SDF_ASSET2"] / "weights",\n'
     '                                         sdf_weight3=cfg["SDF_ASSET3"] / "weights")'),

    # ---- 9) arms 配列のコメント / meta ----
    ('        sdf_arm_d.astype(np.float64),                 # CNN-SDF exp284 avg_argmin(savgol 無し)',
     '        sdf_arm_d.astype(np.float64),                 # ★CNN-SDF exp295 avg2b(v3.51+v3.7, savgol 無し)'),
    ('                  "sdf_arm_source": "exp284 avg_argmin (v3.1+v3.51 10model map-avg -> argmin, NO savgol)",',
     '                  "sdf_arm_source": "★exp295 avg2b_argmin (v3.51+v3.7 10model map-avg -> argmin, NO savgol; '
     'feat path stays v3.1)",'),
]


def apply_patches(src: str, patches) -> str:
    """アンカーの存在と一意性を検査してから置換する."""
    for old, new in patches:
        if old not in src:
            raise SystemExit(f"パッチのアンカーが見つからない:\n---\n{old[:300]}\n---")
        if src.count(old) != 1:
            raise SystemExit(f"アンカーが {src.count(old)} 箇所ある(一意でない): {old[:80]}")
        src = src.replace(old, new)
    return src


def patch_config(tmpl: str) -> str:
    """CONFIG セルに `SDF_ASSET3`(v3.7)を足す。

    ★CLAUDE.md の運用ルール「パスは冒頭の1セルに集約・自動探索はしない」を守る。
    ★既存ブロックの番号は**振り直さない**(振り直すと後続と衝突する)。v3.51 の直後に
      `#4b` として挿入する。
    """
    anchor = '# ---- #5 ★exp289 新規: UPF コード(yiyu upf_fg2_deploy 一式)----'
    if tmpl.count(anchor) != 1:
        raise SystemExit(f"CONFIG のアンカーが一意でない: {anchor!r} ({tmpl.count(anchor)} 箇所)")
    return tmpl.replace(anchor, '''# ---- #4b ★exp295 新規: CNN-SDF v3.7(★weights のみ使う。code は #3 と同一)----
SDF_ASSET3 = Path("/kaggle/input/rogii-cnn-sdf-v37/kaggle_infer_v3.7")
_SDF3_LOCAL = Path("{local_sdf3}")
if not SDF_ASSET3.exists() and _SDF3_LOCAL.exists():
    SDF_ASSET3 = _SDF3_LOCAL

''' + anchor).replace(
        '"SDF_ASSET": SDF_ASSET, "SDF_ASSET2": SDF_ASSET2,',
        '"SDF_ASSET": SDF_ASSET, "SDF_ASSET2": SDF_ASSET2, "SDF_ASSET3": SDF_ASSET3,').replace(
        '           ("SDF v3.51", SDF_ASSET2), ("  SDF2 weights", SDF_ASSET2 / "weights"),',
        '           ("SDF v3.51", SDF_ASSET2), ("  SDF2 weights", SDF_ASSET2 / "weights"),\n'
        '           ("★SDF v3.7", SDF_ASSET3), ("  SDF3 weights", SDF_ASSET3 / "weights"),')


def sdf_checks(engine: str, config: str) -> list[tuple[str, bool]]:
    """両 NB 共通の静的チェック(SDF 経路 + CONFIG)."""
    return [
        ("★arm = v3.51+v3.7(sb+sc)", "np.mean(sb + sc, axis=0)" in engine),
        ("★arm から v3.1 が抜けた", "np.mean(sa + sb, axis=0)" not in engine),
        ("★feat は v3.1 のまま",
         "pred_full = _decode_to_full(np.mean(sa, axis=0), np.mean(ga, axis=0))" in engine),
        ("★v3.7 の 5fold をロードする", '_load(sdf_weight3, "v3.7")' in engine),
        ("★v3.7 の forward がある", "outs3 = [mm(batch) for mm in models3]" in engine),
        ("★sdf_weight3 を受け取る", "sdf_weight3: Path | None = None" in engine),
        ("★sdf_weight3 を渡している", 'sdf_weight3=cfg["SDF_ASSET3"] / "weights"' in engine),
        ("★SDF_ASSET3 が None なら raise", "SDF_ASSET3=v3.7 が解決できていない" in engine),
        ("★models3 を解放する", "del models, models2, models3" in engine),
        ("★arm タグが avg2b", 'arm_tvt_map, "arm_avg2b_argmin"' in engine),
        ("★SDF_ASSET3 が CONFIG にある", "SDF_ASSET3 = Path(" in config),
        ("★SDF_ASSET3 が _CFG に入る", '"SDF_ASSET3": SDF_ASSET3' in config),
        ("★SDF_ASSET3 の存在チェックがある", '("★SDF v3.7", SDF_ASSET3)' in config),
        ("★SDF_ASSET3 は Path 型", "_SDF3_LOCAL = Path(" in config),
        ("savgol は外れたまま", "_savgol_future(_decode_to_full" not in engine),
        ("__main__ トレーラを除去", 'if __name__ == "__main__":' not in engine),
    ]
