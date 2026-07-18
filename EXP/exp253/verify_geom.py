"""
exp253 健全性ゲート。

1) base アームが exp204 `WARP_U2Net` と state_dict key/shape 一致 + exp207 の重みで **出力 bit 一致**
2) **FiLM は初期化時に厳密な恒等写像**(film_e1 / film_e6 の初期出力が base と bit 一致)
3) GeomGate/GeomFiLM が **幾何chに実際に反応する**(幾何を変えると出力が変わる = 配線が生きている)
4) 幾何ピラミッド(AvgPool 5回)が e6 の解像度に一致する
5) 各アームのパラメータ数

  ../exp008/.venv/bin/python verify_geom.py
"""
import sys
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "exp204"))
from geom_model import GeomWARP, ARMS, GEOM_IDX      # noqa: E402
from warp_model import WARP_U2Net                     # noqa: E402

W207 = HERE.parent / "exp207" / "warp_raw_fold0.pt"


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def main():
    torch.manual_seed(0)
    ref = WARP_U2Net(in_ch=15, tw_T=192)
    new = GeomWARP(in_ch=15, tw_T=192)

    kr = {k: tuple(v.shape) for k, v in ref.state_dict().items()}
    kn = {k: tuple(v.shape) for k, v in new.state_dict().items()}
    assert kr.keys() == kn.keys(), (f"key mismatch\nonly ref: {sorted(kr.keys()-kn.keys())[:5]}\n"
                                    f"only new: {sorted(kn.keys()-kr.keys())[:5]}")
    assert not [k for k in kr if kr[k] != kn[k]], "shape mismatch"
    print(f"[1a] base: state_dict key/shape 一致 ({len(kr)} keys, params={n_params(ref):,})  OK")

    x = torch.randn(2, 15, 512); tw = torch.randn(2, 192, 2)
    if W207.exists():
        sd = torch.load(W207, map_location="cpu")
        ref.load_state_dict(sd); new.load_state_dict(sd)
        ref.eval(); new.eval()
        with torch.no_grad():
            fr, sr = ref(x, tw); fn, sn = new(x, tw)
        assert torch.equal(fr, fn), f"fuse mismatch max|d|={(fr-fn).abs().max():.3e}"
        for a, b in zip(sr, sn):
            assert torch.equal(a, b)
        print(f"[1b] base: exp207 warp_raw_fold0.pt で出力 **bit 一致**(max|d|=0)  OK")
        base_out = fr
    else:
        print(f"[1b] SKIP: {W207} が無い"); base_out = None

    # ---- 2a) GeomFiLM モジュール単体が初期化時に厳密な恒等写像か ----
    from geom_model import GeomFiLM, GeomGate
    film = GeomFiLM(64, 8, kernel_size=7).eval()
    y1 = torch.randn(2, 64, 128); g = torch.randn(2, 8, 128)
    with torch.no_grad():
        out = film(y1, g)
    assert torch.equal(out, y1), f"FiLM が恒等でない: max|Δ|={(out-y1).abs().max():.3e}"
    print(f"[2a] GeomFiLM: 初期化時に **厳密な恒等写像**(max|Δ|=0, 任意の geom に対して)  OK")
    gate = GeomGate(64, 8, kernel_size=7).eval()
    with torch.no_grad():
        og = gate(y1, torch.zeros(2, 8, 128))
    print(f"[2a'] GeomGate: 恒等でない(設計どおり)。geom=0 で gate=sigmoid(bias)≈0.5 → "
          f"出力/入力 の median 比 = {(og/y1).median():.4f}(SAM も同性質なので base と公平)")

    # ---- 2b) e6 系は SAM を残して「追加」なので、初期状態で base と(ほぼ)一致するはず ----
    #      (film_e1 は SAM を「置換」するので base とは一致しない = 比較対象にならない)
    #      ★gate_e6 は identity_init(bias=+4 → sigmoid=0.9820)なので厳密な恒等ではなく ~1.8% 減衰。
    #        既定の Gate(sigmoid(0)=0.5 = 50% 減衰)とは桁が違い、film_e6 との A/B が成立する。
    for arm, tol in (("film_e6", 0.0), ("gate_e6", None)):
        torch.manual_seed(123)
        b = GeomWARP(in_ch=15, tw_T=192)
        torch.manual_seed(123)
        f = GeomWARP(in_ch=15, tw_T=192, **ARMS[arm])
        missing, unexpected = f.load_state_dict(b.state_dict(), strict=False)
        assert not unexpected and all("e6_film" in k for k in missing), \
            f"{arm}: 想定外の差分 missing={missing} unexpected={unexpected}"
        b.eval(); f.eval()
        with torch.no_grad():
            fb, _ = b(x, tw); ff, _ = f(x, tw)
        d = (fb - ff).abs().max().item()
        if tol == 0.0:
            assert d == 0.0, f"{arm} が恒等初期化になっていない: max|Δ|={d:.3e}"
            print(f"[2b] {arm}: 初期状態で base と **bit 一致**(max|Δ|=0)= 追加が恒等  OK")
        else:
            import torch.nn.functional as _F
            g = f.unet.e6_film
            with torch.no_grad():
                ratio = torch.sigmoid(g.conv(torch.randn(1, 8, 32))).mean().item()
            assert 0.97 < ratio < 0.995, f"gate_e6 の初期ゲート値が恒等近傍でない: {ratio:.4f}"
            print(f"[2b] {arm}: 初期ゲート値 = {ratio:.4f}(≒恒等。既定 Gate の 0.5 とは桁違い)/ "
                  f"base との初期差 max|Δ|={d:.3e}  OK")

    # ---- 3) 幾何chに実際に反応するか(配線が生きているか) ----
    # ⚠persistence 初期化(outconv/side を std=1e-4)のままだと出力が ~0 に潰れて摂動が埋もれる。
    #   配線の検査が目的なので **出力ヘッドを感度のある値に戻してから**測る。
    #   また base(SAM)は幾何に反応しないはずなので、対照として一緒に測る。
    def wiring_delta(arm):
        torch.manual_seed(7)
        m = GeomWARP(in_ch=15, tw_T=192, **ARMS[arm])
        for mod in m.modules():
            if type(mod).__name__ in ("GeomFiLM", "GeomGate"):
                torch.nn.init.normal_(mod.conv.weight, std=0.05)   # FiLM は 0 初期化なので値を入れる
        torch.nn.init.normal_(m.unet.outconv.weight, std=1.0)      # 出力ヘッドの感度を戻す
        for i in range(1, 7):
            torch.nn.init.normal_(getattr(m.unet, f"side{i}").weight, std=1.0)
        m.eval()
        x2 = x.clone(); x2[:, GEOM_IDX, :] += 1.0                  # 幾何chだけ動かす
        with torch.no_grad():
            o1, _ = m(x, tw); o2, _ = m(x2, tw)
        return (o1 - o2).abs().max().item()

    for arm in ("gate_e1", "film_e1", "film_e6", "gate_e6"):
        d = wiring_delta(arm)
        assert d > 1e-4, f"{arm}: 幾何chを変えても出力が動かない = 配線が死んでいる (max|Δ|={d:.3e})"
        print(f"[3] {arm}: 幾何chの摂動に反応 (max|Δout|={d:.3f})  OK")
    print(f"[3'] 参考 base(SAM=content-blind): max|Δout|={wiring_delta('base'):.3f} "
          f"(★base も幾何chは U-Net 入力に入っているので 0 にはならない。"
          f"ここで見たいのは gate/film 経路が生きていること自体)")

    # ---- 4) 幾何ピラミッドの解像度整合 ----
    torch.manual_seed(7)
    m = GeomWARP(in_ch=15, tw_T=192, **ARMS["film_e6"])
    for L in (512, 500, 2560, 777):
        with torch.no_grad():
            o, _ = m(torch.randn(1, 15, L), torch.randn(1, 192, 2))
        assert o.shape == (1, L), f"L={L} で出力長が壊れた: {o.shape}"
    print(f"[4] film_e6: 幾何ピラミッド(AvgPool×5)が L=512/500/2560/777 で e6 と整合  OK")

    # ---- 4b) ★勾配一致(base は exp204 と backward まで一致するか) ----
    # 🔴これが本 exp で実際にバグを検出した項目。forward が bit 一致でも backward がズレると
    #   base の学習経路が exp207 と別物になり A/B が不公平になる(kv を2回呼んで grad が 1e-7 ズレ、
    #   1epoch で loss 147.696→141.258 に増幅した)。
    from warp_model import warp_ds_loss
    def build(cls):
        torch.manual_seed(49); return cls(in_ch=15, tw_T=192)
    a = build(WARP_U2Net); b = build(GeomWARP)
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters())), "init 不一致"
    assert [n for n, _ in a.named_parameters()] == [n for n, _ in b.named_parameters()], "param 順序不一致"
    torch.manual_seed(1)
    xx = torch.randn(4, 15, 600); tw2 = torch.randn(4, 192, 2)
    tgt = torch.randn(4, 600); msk = torch.ones(4, 600)
    for m in (a, b):
        m.train()
        f_, s_ = m(xx, tw2)
        warp_ds_loss(f_, s_, tgt, msk).backward()
    bad = [(n, (p.grad - q.grad).abs().max().item())
           for (n, p), q in zip(a.named_parameters(), b.parameters())
           if not torch.equal(p.grad, q.grad)]
    assert not bad, f"base の勾配が exp204 と不一致(A/B が不公平になる): {bad[:5]}"
    print(f"[4b] base: **勾配も exp204 と bit 一致**(488/488 param, backward まで同一)  OK")

    # ---- 5) パラメータ数 ----
    print("\n[5] アーム別パラメータ数:")
    b = None
    for name, kw in ARMS.items():
        p = n_params(GeomWARP(in_ch=15, tw_T=192, **kw))
        b = b or p
        print(f"    {name:8s} {p:>10,}  ({100*p/b:6.1f}% of base)  {kw}")
    print("\n[exp253] 全ゲート通過")


if __name__ == "__main__":
    main()
