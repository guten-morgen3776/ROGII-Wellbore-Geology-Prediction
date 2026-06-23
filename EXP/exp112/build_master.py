"""
exp112 / build_master.py

同じ垂直井(typewell group)を共有する水平坑井(horizontal well)の
空間的位置関係を調査するための「マスター表」を構築する。

各 case(=水平坑井1本)について以下を抽出して 1 行にまとめる:
  - 空間: heel(MD最小点) / toe(MD最大点) / mid の X,Y,Z, 横方向長, 方位角(azimuth)
  - MD/TVT レンジ, GR レンジ
  - typewell スライス窓: TVT [min,max], span, 行数
  - typewell group(EDA/typewell_groups.csv より)

出力: EXP/exp112/master.csv
"""
import pandas as pd, numpy as np, glob, os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRAIN = os.path.join(ROOT, "input", "train")
GROUPS = os.path.join(ROOT, "EDA", "typewell_groups.csv")
OUT = os.path.join(ROOT, "EXP", "exp112", "master.csv")

g = pd.read_csv(GROUPS)
# train 行のみ(test 3件は train と同IDなので重複; 解析は train 773 で行う)
g = g[g.split == "train"].drop_duplicates("case").set_index("case")["typewell_group"].to_dict()

rows = []
files = sorted(glob.glob(os.path.join(TRAIN, "*__horizontal_well.csv")))
for f in files:
    case = os.path.basename(f).split("__")[0]
    if case not in g:
        continue
    d = pd.read_csv(f, usecols=["MD", "X", "Y", "Z", "GR", "TVT", "TVT_input"])
    d = d.sort_values("MD").reset_index(drop=True)
    heel = d.iloc[0]
    toe = d.iloc[-1]
    mid = d.iloc[len(d) // 2]
    dx, dy = toe.X - heel.X, toe.Y - heel.Y
    lat_len = float(np.hypot(dx, dy))
    az = float(np.degrees(np.arctan2(dx, dy)) % 360.0)  # 北=0, 東=90 (compass)

    # PS(prediction start)点: TVT_input が NaN になり始める所
    is_eval = d.TVT_input.isna()
    if is_eval.any():
        ps_idx = int(np.argmax(is_eval.values))  # 最初の eval 行
        ps = d.iloc[ps_idx]
        ps_x, ps_y, ps_z, ps_md = float(ps.X), float(ps.Y), float(ps.Z), float(ps.MD)
        n_eval = int(is_eval.sum())
    else:
        ps_x = ps_y = ps_z = ps_md = np.nan
        n_eval = 0

    # typewell スライス窓
    tw = pd.read_csv(f.replace("horizontal_well", "typewell"), usecols=["TVT", "GR"])
    rows.append(dict(
        case=case, grp=g[case], n=len(d),
        x_heel=float(heel.X), y_heel=float(heel.Y), z_heel=float(heel.Z),
        x_toe=float(toe.X), y_toe=float(toe.Y), z_toe=float(toe.Z),
        x_mid=float(mid.X), y_mid=float(mid.Y), z_mid=float(mid.Z),
        lat_len=lat_len, azimuth=az,
        md_min=float(d.MD.min()), md_max=float(d.MD.max()),
        tvt_min=float(d.TVT.min()), tvt_max=float(d.TVT.max()),
        z_min=float(d.Z.min()), z_max=float(d.Z.max()),
        gr_mean=float(d.GR.mean()),
        ps_x=ps_x, ps_y=ps_y, ps_z=ps_z, ps_md=ps_md, n_eval=n_eval,
        tw_tvt_min=float(tw.TVT.min()), tw_tvt_max=float(tw.TVT.max()),
        tw_span=float(tw.TVT.max() - tw.TVT.min()), tw_n=len(tw),
        tw_gr_mean=float(tw.GR.mean()),
    ))

df = pd.DataFrame(rows)
df.to_csv(OUT, index=False)
print(f"wrote {OUT}: {len(df)} wells, {df.grp.nunique()} groups")
print(df.describe().T[["mean", "min", "max"]].to_string())
