#!/usr/bin/env python3
"""exp286 STEP0 — v6arm 431列のうち「CNN-SDF に依存する列」を機械的に列挙する.

★名前に `sdf` を含むかどうかで判定してはいけない。
  add_cross_sdf の quad_stack 6列 / add_cross_m2 の penta_stack 5列は
  名前に sdf を含まないのに sdf_sg_prop_d / sdf_base_d を材料にしている
  (exp283/train_modelb.py:453 と :518)。しかも src_stack_penta_mean は
  v6arm の最強特徴(gain 44.4%)。

出力: artifacts/sdf_columns.json  (naive / strict / rebuilt 各変種の drop パターン)
"""
from __future__ import annotations

import json
from pathlib import Path

E = Path(__file__).resolve().parent
REPO = E.parent.parent
ART = E / "artifacts"
V6ARM = REPO / "EXP" / "exp283" / "artifacts" / "modelb" / "v6arm_s42"

# ---- 名前に sdf を含まないが SDF 依存の列(ソース読解による。下でコード裏取りする)
#      exp283/train_modelb.py:
#        add_cross_sdf   (c) quad_stack 6列 : quad = (sg+warp_sg+hmm_sg+sdf_sg)/4
#                                             stack S13 に sdf_sg / sdf を含む
#        add_cross_m2    (c) penta_stack 5列: penta = (sg+warp_sg+hmm_sg+sdf_sg+m2)/5
#                                             stack S11 に sdf_sg / sdf を含む
HIDDEN_SDF = [
    "blend_quad_sg_d",
    "blend_quad_minus_exp249_base",
    "abs_blend_quad_minus_sg_prop",
    "src_stack_quad_std",
    "src_stack_quad_range",
    "src_stack_quad_mean",
    "blend_penta_d",
    "blend_penta_minus_exp249_base",
    "src_stack_penta_std",
    "src_stack_penta_range",
    "src_stack_penta_mean",
]

# ---- C(rebuilt)で追加する再構築列。penta 族だけ。quad 族は tri 族と定義一致なので不要。
REBUILT = [
    "blend_quadm2_sg_d",
    "blend_quadm2_minus_exp249_base",
    "src_stack_quadm2_std",
    "src_stack_quadm2_range",
    "src_stack_quadm2_mean",
]


def verify_hidden_against_source() -> dict:
    """HIDDEN_SDF がソース上で本当に sdf を材料にしているかを grep で裏取りする."""
    src = (REPO / "EXP" / "exp283" / "train_modelb.py").read_text()
    checks = {}
    # quad: sdf_sg を含む平均か
    checks["quad_uses_sdf_sg"] = "quad = ((sg + warp_sg + hmm_sg + sdf_sg) / 4.0)" in src
    checks["penta_uses_sdf_sg"] = "penta = ((sg + warp_sg + hmm_sg + sdf_sg + m2) / 5.0)" in src
    checks["quad_stack_uses_sdf"] = "[sg, warp_sg, hmm_sg, sdf_sg, mb, mm, base, warp, hmm, sdf, pf, beam, sc]" in src
    checks["penta_stack_uses_sdf"] = "[sg, warp_sg, hmm_sg, sdf_sg, m2, mb, mm, base, warp, hmm, sdf]" in src
    # tri は sdf を含まない(= quad の非SDF版が既に存在する根拠)
    checks["tri_is_sdf_free"] = "tri = ((sg + warp_sg + hmm_sg) / 3.0)" in src
    checks["tri_stack_is_sdf_free"] = "[sg, warp_sg, hmm_sg, mb, mm, base, warp, hmm, pf, beam, sc]" in src
    return checks


def main() -> int:
    feats = json.loads((V6ARM / "features.json").read_text())
    named = [c for c in feats if "sdf" in c.lower()]
    hidden = [c for c in HIDDEN_SDF if c in feats]
    missing = [c for c in HIDDEN_SDF if c not in feats]
    if missing:
        raise SystemExit(f"HIDDEN_SDF に v6arm に存在しない列がある: {missing}")
    overlap = sorted(set(named) & set(hidden))
    if overlap:
        raise SystemExit(f"named と hidden が重複: {overlap}")

    checks = verify_hidden_against_source()
    bad = [k for k, v in checks.items() if not v]
    if bad:
        raise SystemExit(f"ソース裏取り失敗(train_modelb.py が変わった?): {bad}")

    all_sdf = named + hidden
    out = {
        "v6arm_n_features": len(feats),
        "named_sdf": named,
        "hidden_sdf": hidden,
        "n_named": len(named),
        "n_hidden": len(hidden),
        "n_sdf_dependent": len(all_sdf),
        "source_checks": checks,
        "variants": {
            "naive": {
                "drop_patterns": ["*sdf*"],
                "expect_cols": len(feats) - len(named),
                "note": "名前ベース除去。penta/quad 経由で SDF が残る = 罠の実演",
            },
            "strict": {
                "drop_patterns": ["*sdf*"] + hidden,
                "expect_cols": len(feats) - len(all_sdf),
                "note": "SDF 情報ゼロ。ただし最強集約列(src_stack_penta_mean)も消える",
            },
            "rebuilt": {
                "drop_patterns": ["*sdf*"] + hidden,
                "add_cols": REBUILT,
                "expect_cols": len(feats) - len(all_sdf) + len(REBUILT),
                "note": "penta 族を SDF 抜きで作り直す。D と同条件",
            },
        },
    }
    ART.mkdir(parents=True, exist_ok=True)
    (ART / "sdf_columns.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))

    # 参考: 落とす列の gain シェア
    imp = V6ARM / "feature_importances.csv"
    if imp.exists():
        import csv
        rows = list(csv.DictReader(imp.open()))
        key = "gain" if rows and "gain" in rows[0] else list(rows[0])[1]
        tot = sum(float(r[key]) for r in rows)
        gs = {r[list(rows[0])[0]]: float(r[key]) / tot for r in rows}
        g_named = sum(gs.get(c, 0.0) for c in named)
        g_hidden = sum(gs.get(c, 0.0) for c in hidden)
        out["gain_share"] = {"named": g_named, "hidden": g_hidden, "total": g_named + g_hidden}
        (ART / "sdf_columns.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
        print(f"[gain] 名前sdf {g_named*100:.2f}%  隠れsdf {g_hidden*100:.2f}%  計 {(g_named+g_hidden)*100:.2f}%")

    print(f"v6arm {len(feats)}列")
    print(f"  名前に sdf          : {len(named)}")
    print(f"  隠れ SDF 依存(集約) : {len(hidden)}  -> {hidden}")
    print(f"  SDF 依存 計         : {len(all_sdf)}")
    for k, v in out["variants"].items():
        print(f"  {k:8s} -> {v['expect_cols']}列")
    print(f"[ok] {ART/'sdf_columns.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
