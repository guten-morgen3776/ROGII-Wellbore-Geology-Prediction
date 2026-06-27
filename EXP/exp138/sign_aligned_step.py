import glob
import numpy as np
import pandas as pd

files = sorted(glob.glob('input/train/*__horizontal_well.csv'))
DZ, DT, KN = [], [], []
for f in files:
    df = pd.read_csv(f).sort_values('MD').reset_index(drop=True)
    dmd = np.diff(df['MD'].to_numpy())
    dz = np.diff(df['Z'].to_numpy()); dt = np.diff(df['TVT'].to_numpy())
    ok = np.isclose(dmd,1.0,atol=1e-6)&np.isfinite(dz)&np.isfinite(dt)
    kn = df['TVT_input'].notna().to_numpy()[1:]
    DZ.append(dz[ok]); DT.append(dt[ok]); KN.append(kn[ok])
dz=np.concatenate(DZ); dt=np.concatenate(DT); kn=np.concatenate(KN)

def stats(a):
    p=lambda q: np.percentile(a,q)
    return (f"mean={np.mean(a):+.4f} std={np.std(a):.4f} RMS={np.sqrt(np.mean(a**2)):.4f} "
            f"med|.|={np.median(np.abs(a)):.4f}  p50={p(50):+.3f} p90={p(90):+.3f} "
            f"p95={p(95):+.3f} p99={p(99):+.3f} p99.9={p(99.9):+.3f}")

print("符号を揃えた残差 r = ΔTVT − (−ΔZ) = ΔTVT + ΔZ  (= ΔEGFDL, ft/step)")
for nm, m in [("全体        ", np.ones_like(dz,bool)),
              ("既知 pre-PS ", kn),
              ("評価ゾーン  ", ~kn)]:
    r = dt[m]+dz[m]
    print(f"  [{nm}] n={m.sum():>9,}  {stats(r)}")

print("\n別読み: 変化幅の差 |ΔTVT| − |ΔZ|  (ft/step)")
for nm, m in [("全体        ", np.ones_like(dz,bool)),
              ("既知 pre-PS ", kn),
              ("評価ゾーン  ", ~kn)]:
    d = np.abs(dt[m])-np.abs(dz[m])
    print(f"  [{nm}] n={m.sum():>9,}  {stats(d)}")

# 符号を揃えた残差が ΔZ の大きさのどれくらいか（相対）
print("\n参考: 残差 |ΔTVT+ΔZ| の中央値 / |ΔZ|中央値（step移動量に対する割合）")
for nm, m in [("全体        ", np.ones_like(dz,bool)),
              ("既知 pre-PS ", kn),
              ("評価ゾーン  ", ~kn)]:
    r = np.median(np.abs(dt[m]+dz[m])); base=np.median(np.abs(dz[m]))
    print(f"  [{nm}] med|残差|={r:.4f}ft / med|ΔZ|={base:.4f}ft = {100*r/base:.1f}%")
