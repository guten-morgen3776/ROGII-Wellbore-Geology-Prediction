"""
exp220 Stage 2 — armC を exp207 の正準 recipe(EMA安定化 + raw/EMA両checkpoint)で full 5-fold honest OOF。

exp207 `train_ema.train_fold` を**そのまま流用**し、モデルだけ WARP_U2Net→WARP_SEGN に monkeypatch
(loss は segn_ds_loss=warp_ds_loss で bit 同一)。→ **harness は exp207 と bit 同一**なので:
  --no-bilinear → WARP_SEGN(use_bilinear=False)=WARP_U2Net wrap = exp207 の 11.309 を再現(対照健全性)
  (既定, bilinear ON) → armC(bilinear TCN×typewell 追加)の real full-773 standalone + PF×arm blend

出力は exp220/segn_{control|bilinear}/ に oof_raw.npz / oof_ema.npz / res_ema.json。
采否は exp207 と同じく **raw checkpoint**(exp210: EMA/best-over-N は checkpoint選択として anti-transfer、
EMA はここでは学習安定化目的のみ)。

  ../exp008/.venv/bin/python train_segn.py --all-folds --epochs 100 --patience 15            # armC bilinear
  ../exp008/.venv/bin/python train_segn.py --all-folds --epochs 100 --patience 15 --no-bilinear  # 対照
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "exp207"))
sys.path.insert(0, str(HERE.parent / "exp204"))

# 我々の追加フラグを取り出し、te.main() の argparse に渡さないよう除去
BILINEAR = "--no-bilinear" not in sys.argv
GATE = "--gate" in sys.argv
sys.argv = [a for a in sys.argv if a not in ("--no-bilinear", "--gate")]

import train_ema as te  # noqa: E402  (exp207 harness)
from warp_segn_model import WARP_SEGN, segn_ds_loss  # noqa: E402


def _make_model(in_ch, tw_T, use_typewell=True):
    # WARP_U2Net(in_ch, tw_T, use_typewell) と同一呼出し形にして monkeypatch 差込
    return WARP_SEGN(in_ch=in_ch, tw_T=tw_T, use_bilinear=BILINEAR, use_gate=GATE, use_typewell=use_typewell)


te.WARP_U2Net = _make_model          # train_fold 内の WARP_U2Net(...) を差替
te.warp_ds_loss = segn_ds_loss       # bit 同一(明示)
# 出力先を exp220 のサブディレクトリへ(exp207 を汚さない; CACHE/EXP201 は絶対パスで不変)
OUTDIR = HERE / ("segn_bilinear" if BILINEAR else "segn_control")
OUTDIR.mkdir(exist_ok=True)
te.HERE = OUTDIR

if __name__ == "__main__":
    print(f"[exp220 Stage2] model=WARP_SEGN(bilinear={BILINEAR}, gate={GATE}) "
          f"harness=exp207/train_ema (bit-identical) → out={OUTDIR.name}/")
    te.main()
