"""
Cost-volume front-end for CNN-SDF wellbore TVT prediction.
================================================================

WHY (the one-paragraph version)
-------------------------------
The plain UNet-SDF that plateaus at persistence is asking ONE network to do TWO
non-transferable things at once:
  (1) learn, from ~54 typewells, what makes a typewell-GR window and a
      horizontal-GR window "match", AND
  (2) turn those matches into a clean, geologically plausible trajectory.
Learning (1) from so few wells does not transfer. On held-out wells the field
collapses to the conditional mean = flat = persistence. Changing the *loss*
(ranking/contrastive) does not help, because there is no explicit match to rank;
you are ranking the shadow.

PF never *learns* the match -- it *computes* an explicit GR similarity
(a gaussian on the GR residual) and only puts a hand-tuned prior on the dynamics.
This front-end moves the CNN the same way:
  - COMPUTE the match as an explicit cost volume from a shared (Siamese) GR
    descriptor + cosine correlation. The encoder learns a *transferable* notion
    of "GR-window similarity", not a per-well trajectory.
  - Let the downstream 2D UNet + Viterbi only DISAMBIGUATE (continuity, layer
    order, smoothness) -- priors that DO transfer across wells.
  - Optionally inject a dead-reckoning (dip-continuation) prior volume so the
    fallback under GR ambiguity is "continue the recent dip" (PF-like) instead
    of "stay flat".

DROP-IN
-------
    front = CostVolumeFront(dim=32, scales=(3, 9, 27))
    cost, match_logits = front(tw_gr_fine, hz_gr_fine, out_T=256, out_W=768)
    # cost: [B, S(+1 if prior), T, W]   match_logits: [B, T, W]
    x = torch.cat([cost, your_existing_21ch_panel], dim=1)
    sdf = your_existing_unet(x)                       # architecture unchanged
    loss = sdf_loss(sdf, sdf_target) \
         + 0.5 * column_match_ce(match_logits, true_row, col_mask)

Axis convention (matches the exp043 panel):
    T = typewell-depth axis (vertical, 0.5 ft/row, e.g. 256)
    W = horizontal-position axis (along the bore, e.g. 768)
    cell (i, j) compares typewell row i to horizontal column j.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------
# 1) Shared (Siamese) multi-scale GR descriptor
# ----------------------------------------------------------------------------
class GRDescriptor(nn.Module):
    """Turns a 1-D GR sequence into per-position L2-normalized descriptors.

    The SAME weights are applied to typewell-GR and horizontal-GR -- that weight
    sharing is the whole point: the encoder is forced to learn "what makes two GR
    windows look alike", which transfers across wells, rather than a per-well map.

    Multi-scale: several parallel stems with different kernel sizes, so the
    correlation can match on fine wiggles AND coarse envelope. (You do not have
    to commit to one physical window size up front -- see the resolution note in
    the chat.) Returns one [B, dim, L] descriptor per scale.
    """

    def __init__(self, in_ch: int = 1, dim: int = 32, scales=(3, 9, 27),
                 hidden: int = 48):
        super().__init__()
        self.stems = nn.ModuleList()
        for k in scales:
            pad = k // 2
            self.stems.append(nn.Sequential(
                nn.Conv1d(in_ch, hidden, k, padding=pad),
                nn.GELU(),
                nn.Conv1d(hidden, hidden, k, padding=pad),
                nn.GELU(),
                nn.Conv1d(hidden, dim, 1),       # project to descriptor dim
            ))

    def forward(self, x):                        # x: [B, in_ch, L]
        feats = []
        for stem in self.stems:
            f = stem(x)                          # [B, dim, L]
            f = F.normalize(f, dim=1, eps=1e-6)  # unit norm -> dot == cosine
            feats.append(f)
        return feats                             # list of [B, dim, L]


def _resample_descriptors(feats, out_len):
    """Pool a list of [B, dim, L] descriptors to a fixed length, re-normalizing.

    Use this to bring the horizontal descriptors (built at fine MD resolution)
    down to the W columns of the panel AFTER encoding -- so the encoder sees real
    waveform shape, not a pre-blurred 16 ft mean. (Moving the down-sampling to
    after the encoder is itself an improvement over averaging raw GR first.)
    """
    out = []
    for f in feats:
        f = F.adaptive_avg_pool1d(f, out_len)
        f = F.normalize(f, dim=1, eps=1e-6)
        out.append(f)
    return out


def build_cost_volume(ft_feats, fh_feats):
    """Cosine-similarity cost volume between typewell and horizontal descriptors.

    ft_feats: list of [B, dim, T]   (typewell)
    fh_feats: list of [B, dim, W]   (horizontal, already resampled to W)
    returns:  [B, S, T, W]          (S = number of scales)

    This is the explicit "rank all (typewell, horizontal) matches" object that
    the SDF is supposed to be the distance-form of. Within a column j, the T
    entries are exactly the candidates competing to be the match for that
    horizontal position -- which is what the auxiliary loss below scores directly.
    """
    vols = []
    for ft, fh in zip(ft_feats, fh_feats):
        # [B,dim,T] x [B,dim,W] -> [B,T,W]; cosine because both are L2-normalized
        v = torch.einsum('bdt,bdw->btw', ft, fh)
        vols.append(v)
    return torch.stack(vols, dim=1)              # [B, S, T, W]


# ----------------------------------------------------------------------------
# 2) Dead-reckoning (dip-continuation) prior volume  == the PF skeleton
# ----------------------------------------------------------------------------
def dead_reckoning_prior_volume(t_tvt, h_tvt_pred, scale: float = 40.0,
                                clip: float = 3.0):
    """A prior SDF volume from pure dip-continuation (no GR).

    t_tvt:      [B, T]  typewell TVT at each row.
    h_tvt_pred: [B, W]  TVT predicted by extrapolating the last-30 known dip-rate
                        across the future columns (see dip_extrapolate()).
    returns:    [B, 1, T, W]  prior_sdf[i,j] = (h_tvt_pred[j] - t_tvt[i]) / scale

    Concatenate this as one extra channel. It gives the net a non-flat fallback:
    where the cost volume is ambiguous, "continue the recent dip" is right there
    as a cheap default -- this is the part of PF (momentum dead-reckoning) that
    the discriminative model otherwise has to rediscover and cannot.
    """
    diff = h_tvt_pred[:, None, :] - t_tvt[:, :, None]        # [B, T, W]
    prior = (diff / scale).clamp(-clip, clip)
    return prior.unsqueeze(1)                                # [B, 1, T, W]


def dip_extrapolate(known_tvt, known_md, future_md, n_last: int = 30):
    """Linear dip extrapolation matching PF's `ir` initialization (MD-space reference impl).

    NOTE (exp060 wiring): the integrated pipeline does NOT call this. It computes `h_tvt_pred`
    inside dataset.py in PANEL-COLUMN space (leak-free, flipped with the augmentation), because the
    panel columns are ~uniform MD bins so a per-column slope is the same extrapolation without
    needing MD. This function is kept as the explicit MD-space reference / alt path.

    known_tvt, known_md: [B, K]  known TVT/MD up to the prediction-start point.
    future_md:           [B, W]  MD of each future column.
    returns h_tvt_pred:  [B, W]
    """
    last_tvt = known_tvt[:, -1:]                              # [B,1]
    last_md = known_md[:, -1:]                                # [B,1]
    dt = known_tvt[:, -n_last:] - known_tvt[:, -n_last - 1:-1]
    dm = (known_md[:, -n_last:] - known_md[:, -n_last - 1:-1]).clamp_min(1e-6)
    ir = (dt / dm).median(dim=1, keepdim=True).values         # [B,1] dip-rate
    return last_tvt + ir * (future_md - last_md)              # [B,W]


# ----------------------------------------------------------------------------
# 3) Front-end wrapper
# ----------------------------------------------------------------------------
class CostVolumeFront(nn.Module):
    """Builds the explicit cost volume (+ optional dead-reckoning prior) and a matching head.

    exp061: SEPARATE descriptors for GR VALUE and GR CHANGE-RATE (dGR). The GR value is aliased
    (exp050 corr +0.06); the discriminative signal is the change rate. Keeping them as separate
    channels lets the UNet weight value vs change-rate independently.

    Returns:
        cost:         [B, (len(scales)*n_modal)(+1 prior), T, W]   concat with the existing panel
        match_logits: [B, T, W]   per-column row-logits for the auxiliary matching loss.
    """

    def __init__(self, in_ch: int = 1, dim: int = 32, scales=(3, 9, 27),
                 use_prior: bool = True, hidden: int = 48,
                 use_val: bool = True, use_dgr: bool = False):
        super().__init__()
        self.use_prior, self.use_val, self.use_dgr = use_prior, use_val, use_dgr
        # Siamese descriptors (shared weights within a modality, applied to BOTH typewell & horizontal).
        self.desc_val = GRDescriptor(in_ch, dim, scales, hidden) if use_val else None
        self.desc_dgr = GRDescriptor(in_ch, dim, scales, hidden) if use_dgr else None
        n_modal = int(use_val) + int(use_dgr)
        self.match_head = nn.Conv2d(max(1, len(scales) * n_modal), 1, kernel_size=1)

    def forward(self, out_T, out_W, tw_gr=None, hz_gr=None, tw_dgr=None, hz_dgr=None,
                t_tvt=None, h_tvt_pred=None):
        vols = []
        if self.desc_val is not None:
            ft = _resample_descriptors(self.desc_val(tw_gr), out_T)
            fh = _resample_descriptors(self.desc_val(hz_gr), out_W)
            vols.append(build_cost_volume(ft, fh))                  # [B, S, T, W] value-cosine
        if self.desc_dgr is not None:
            gt = _resample_descriptors(self.desc_dgr(tw_dgr), out_T)
            gh = _resample_descriptors(self.desc_dgr(hz_dgr), out_W)
            vols.append(build_cost_volume(gt, gh))                  # [B, S, T, W] dGR-cosine
        cost = torch.cat(vols, dim=1)                              # [B, S*n_modal, T, W]

        match_logits = self.match_head(cost).squeeze(1)           # [B, T, W]

        if self.use_prior and t_tvt is not None and h_tvt_pred is not None:
            cost = torch.cat([cost, dead_reckoning_prior_volume(t_tvt, h_tvt_pred)], dim=1)
        return cost, match_logits


# ----------------------------------------------------------------------------
# 4) Auxiliary loss: score the per-column competition directly
# ----------------------------------------------------------------------------
def true_row_from_tvt(t_tvt, h_tvt):
    """For each horizontal column, the typewell row whose TVT matches it.

    t_tvt: [B, T], h_tvt: [B, W]  ->  row index [B, W] (long).
    This is the zero-crossing row; it is the supervision target for matching.
    """
    d = (t_tvt[:, :, None] - h_tvt[:, None, :]).abs()           # [B,T,W]
    return d.argmin(dim=1)                                       # [B,W]


def column_match_ce(match_logits, true_row, col_mask=None, row_valid=None,
                    sigma_rows: float = 2.0, neg_fill: float = -1.0e4):
    """Soft cross-entropy down each column: the true row should win.

    match_logits: [B, T, W]
    true_row:     [B, W]   (from true_row_from_tvt / dataset matched_idx)
    col_mask:     [B, W] bool/float or None   (e.g. supervise future columns only)
    row_valid:    [B, T] bool/float or None   (1 = real typewell row; padded crop rows are masked
                  OUT of BOTH the softmax normaliser and the soft target, so an edge-padded row can
                  never win nor be the target -- mirrors do_rank_loss in model.py)
    sigma_rows:   width (in rows) of the soft target; adjacent rows are almost as correct as the
                  exact one, so a delta target is too harsh.
    neg_fill:     finite fp16/log_softmax-safe "-inf" for masked rows (NEVER use -inf).

    KEY DIFFERENCE from a ranking loss applied to the SDF output (exp045): this scores the EXPLICIT
    cost volume, where a real match exists to be ranked. Ranking the regressed SDF (the shadow) has
    nothing to sharpen, which is why it did nothing.
    """
    B, T, W = match_logits.shape
    dev = match_logits.device
    logits = match_logits.float()

    rv = None
    if row_valid is not None:
        rv = (row_valid > 0.5).view(B, T, 1)                   # [B,T,1]
        logits = torch.where(rv, logits, logits.new_full((), neg_fill))
    logp = F.log_softmax(logits, dim=1)                        # over rows, stable [B,T,W]

    rows = torch.arange(T, device=dev, dtype=torch.float32).view(1, T, 1)
    center = true_row.view(B, 1, W).float()
    logq = -((rows - center) ** 2) / (2.0 * sigma_rows ** 2)   # [B,T,W]
    if rv is not None:
        logq = torch.where(rv, logq, logq.new_full((), neg_fill))
    soft_t = torch.softmax(logq, dim=1)                        # normalised over VALID rows [B,T,W]

    ce = -(soft_t * logp).sum(dim=1)                           # [B,W]
    if col_mask is not None:
        cw = col_mask.float() if col_mask.dtype != torch.bool else col_mask.float()
        denom = cw.sum()
        if float(denom) <= 0.0:
            return logits.sum() * 0.0                          # no valid column -> finite 0 (keeps graph)
        return (ce * cw).sum() / denom
    return ce.mean()


# ----------------------------------------------------------------------------
# 5) ★exp061 修正B — chain-rule (full-curve) consistency loss
# ----------------------------------------------------------------------------
def _batched_interp(curve_x, curve_y, q):
    """Differentiable 1-D linear interpolation, batched.

    curve_x: [B,T] ascending (typewell TVT, sorted)   curve_y: [B,T] (smoothed typewell GR)
    q:       [B,W] query TVT (the soft-argmin trajectory)   -> [B,W] interpolated GR.
    Differentiable wrt q (and curve_y). searchsorted picks the bracketing knots; the linear blend is smooth.
    """
    T = curve_x.shape[1]
    idx = torch.searchsorted(curve_x.detach(), q.detach()).clamp(1, T - 1)   # [B,W]
    x0 = curve_x.gather(1, idx - 1); x1 = curve_x.gather(1, idx)
    y0 = curve_y.gather(1, idx - 1); y1 = curve_y.gather(1, idx)
    w = (q - x0) / (x1 - x0 + 1e-6)
    return y0 + w * (y1 - y0)


def _huber(x, delta):
    a = x.abs()
    return torch.where(a <= delta, 0.5 * x * x, delta * (a - 0.5 * delta))


def chain_rule_consistency(sdf_pred, t_seg_tvt, t_mask, t_gr_chain, h_gr_chain,
                           eval_mask, cfg):
    """exp061 連修正B: penalize that the DECODED trajectory's implied GR change matches the observed GR change.

    For a (differentiable, soft-argmin) trajectory TVT_soft(j) = Σ_i softmax(-|sdf|/τ)_i · t_seg_tvt(i):
        ΔGR_pred(j) = GR_tw_smooth(TVT_soft(j+d)) − GR_tw_smooth(TVT_soft(j))   # FULL-CURVE integral (exp050 corr .37)
        ΔGR_obs(j)  = h_gr_chain(j+d)             − h_gr_chain(j)               # observed (leak-free)
        loss = mean_eval Huber( norm(ΔGR_pred) − norm(ΔGR_obs) )               # per-well MAD scale (offset cancels)
    NO true TVT is used -> leak-free self-consistency (attacks the generalization wall). Uses the FORWARD
    direction (does this trajectory produce the observed GR change?), NOT the inverse direction detection that
    exp050 showed is a runtime coin flip. Bounded by the ~4 GR noise floor / AUC~0.70 aliasing ceiling.

    Shapes: sdf_pred (B,1,T,W); t_seg_tvt (B,T) ascending; t_mask (B,T); t_gr_chain (B,T) smoothed typewell GR;
            h_gr_chain (B,W) smoothed observed horizontal GR per column; eval_mask (B,W).
    Returns scalar fp32 (UNWEIGHTED; caller multiplies by cfg.CHAIN_W).
    """
    B, _, T, W = sdf_pred.shape
    dev = sdf_pred.device
    NEG = float(getattr(cfg, "CHAIN_NEG_FILL", -1.0e4))
    tau = float(getattr(cfg, "CHAIN_TAU", 0.2))
    huber_d = float(getattr(cfg, "CHAIN_HUBER", 1.0))
    deltas = list(getattr(cfg, "CHAIN_DELTAS", (1, 2)))
    eval_only = bool(getattr(cfg, "CHAIN_EVAL_ONLY", True))

    s = sdf_pred[:, 0].float()                                   # (B,T,W)
    rv = (t_mask > 0.5).view(B, T, 1)
    logits = torch.where(rv, -s.abs() / tau, s.new_full((), NEG))
    p = torch.softmax(logits, dim=1)                            # (B,T,W) over rows
    tvt_soft = (p * t_seg_tvt.float().view(B, T, 1)).sum(dim=1)  # (B,W) differentiable trajectory

    gr_pred = _batched_interp(t_seg_tvt.float(), t_gr_chain.float(), tvt_soft)   # (B,W) GR_tw(TVT_soft), standardized
    h_obs = h_gr_chain.float()                                                   # (B,W) observed GR, standardized
    em = eval_mask.float() if (eval_only and eval_mask is not None) else torch.ones(B, W, device=dev)

    # ★FIX①: curves are per-well STANDARDIZED (zero-mean unit-std) in the dataset, so ΔGR_pred and ΔGR_obs are
    # already in the same unit-variance units -> compare DIRECTLY (Huber). No `dpred / mean|dpred|` self-
    # normalization (whose 1e-3 floor exploded the gradient ~1000-17000x when the trajectory was flat).
    # Gradient d(loss)/d(dpred) = huber'(.) <= 1 -> bounded.
    terms = []
    for d in deltas:
        if d >= W:
            continue
        dpred = gr_pred[:, d:] - gr_pred[:, :-d]                 # (B, W-d)  full-curve ΔGR_pred (std units)
        dobs = h_obs[:, d:] - h_obs[:, :-d]                      # (B, W-d)  observed ΔGR (std units)
        mm = em[:, d:] * em[:, :-d]                              # both endpoints scored
        r = _huber(dpred - dobs, huber_d) * mm
        terms.append(r.sum() / mm.sum().clamp_min(1.0))
    if not terms:
        return s.sum() * 0.0
    return torch.stack(terms).mean()


# ----------------------------------------------------------------------------
# self-test: shapes only
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    B, T, W = 4, 256, 768
    tw = torch.randn(B, 1, 1024)        # fine-res typewell GR
    hz = torch.randn(B, 1, 4096)        # fine-res horizontal GR
    t_tvt = torch.linspace(-64, 64, T).repeat(B, 1)
    h_tvt = torch.linspace(-10, 30, W).repeat(B, 1)

    front = CostVolumeFront(use_prior=False)
    cost, logits = front(tw, hz, out_T=T, out_W=W)
    print("cost", cost.shape, "logits", logits.shape)          # [4,3,256,768] [4,256,768]

    tr = true_row_from_tvt(t_tvt, h_tvt)
    print("true_row", tr.shape, "aux loss", column_match_ce(logits, tr).item())
