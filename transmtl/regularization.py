# Regularisation of the training loop: label smoothing on the final (copy-mixed) distribution of both
# decoders, and an exponential moving average (EMA) of the weights used for validation and checkpoints.
# Word dropout and attention dropout are in model.py.
import torch


def nll_lam_muot(log_probs, targets, pad_idx, ignore_index, eps):
    """(1 - eps) * NLL(target) + eps * mean_v(-log p_v), averaged over the non-pad tokens.
    log_probs: (B, T, V), log of the final distribution; targets: (B, T'), aligned, without <sos>.
    """
    T = min(log_probs.size(1), targets.size(1))
    lp = log_probs[:, :T, :]
    tgt = targets[:, :T].to(lp.device)
    mask = (tgt != pad_idx) & (tgt != ignore_index)
    if not mask.any():
        return lp.sum() * 0.0
    nll = -lp.gather(-1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    deu = -lp.mean(dim=-1)
    return ((1.0 - eps) * nll + eps * deu)[mask].mean()


class EMA:
    """EMA of the weights (weight_logits excluded). Effective decay = min(decay, (1+t)/(10+t))."""

    def __init__(self, model, decay=0.999, bo_qua=("weight_logits",)):
        self.decay = float(decay)
        self.t = 0
        self.ten = [n for n, p in model.named_parameters() if p.requires_grad or True]
        self.ten = [n for n in self.ten if not any(b in n for b in bo_qua)]
        ps = dict(model.named_parameters())
        self.bong = {n: ps[n].detach().clone().float() for n in self.ten}
        self._luu = None

    @torch.no_grad()
    def cap_nhat(self, model):
        self.t += 1
        d = min(self.decay, (1.0 + self.t) / (10.0 + self.t))
        ps = dict(model.named_parameters())
        for n in self.ten:
            self.bong[n].mul_(d).add_(ps[n].detach().float(), alpha=1.0 - d)

    @torch.no_grad()
    def ap_dung(self, model):
        ps = dict(model.named_parameters())
        self._luu = {n: ps[n].detach().clone() for n in self.ten}
        for n in self.ten:
            ps[n].copy_(self.bong[n].to(ps[n].dtype))

    @torch.no_grad()
    def khoi_phuc(self, model):
        ps = dict(model.named_parameters())
        for n in self.ten:
            ps[n].copy_(self._luu[n])
        self._luu = None
