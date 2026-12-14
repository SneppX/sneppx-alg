"""Tests for loss functions: correctness of forward values and gradients.

Covers the audit-flagged NLLLoss/KLDivLoss math fixes plus the new
torch.nn-compatible loss Module wrappers.
"""

import numpy as np
import sys

sys.path.insert(0, "bindings/python")

from SneppX_ALG.interface_bindings.tensor import Tensor
from SneppX_ALG.interface_bindings import nn
from SneppX_ALG.interface_bindings import nn_functional as F


def _fd_grad(f, x, eps=1e-5):
    """Central finite-difference gradient of scalar f(x) at x (ndarray)."""
    g = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index
        orig = x[idx]
        x[idx] = orig + eps
        fp = f(x)
        x[idx] = orig - eps
        fm = f(x)
        x[idx] = orig
        g[idx] = (fp - fm) / (2 * eps)
        it.iternext()
    return g


def test_nll_loss_index_targets():
    rng = np.random.default_rng(0)
    N, C = 5, 4
    logits = rng.standard_normal((N, C))
    # log-probabilities as PyTorch expects
    logp = logits - np.log(np.exp(logits).sum(-1, keepdims=True))
    t = rng.integers(0, C, size=N)

    pred = Tensor(logp.copy(), requires_grad=True, dtype="float64")
    tgt = Tensor(t.copy())
    loss = nn.NLLLoss()(pred, tgt)
    ref = float(-np.mean(logp[np.arange(N), t]))
    assert abs(float(loss.data) - ref) < 1e-10

    loss.backward()
    ref_grad = np.zeros((N, C))
    ref_grad[np.arange(N), t] = -1.0 / N
    assert np.max(np.abs(pred.grad.data - ref_grad)) < 1e-10


def test_kl_div_loss():
    rng = np.random.default_rng(1)
    N, C = 6, 3
    lp = rng.standard_normal((N, C))
    logp = lp - np.log(np.exp(lp).sum(-1, keepdims=True))  # log-prob input
    tp = rng.standard_normal((N, C))
    prob = tp - np.log(np.exp(tp).sum(-1, keepdims=True))
    prob = np.exp(prob)

    pred = Tensor(logp.copy(), requires_grad=True, dtype="float64")
    tgt = Tensor(prob.copy(), dtype="float64")
    loss = nn.KLDivLoss()(pred, tgt)
    ref = float(np.mean(prob * (np.log(prob + 1e-10) - logp)))
    assert abs(float(loss.data) - ref) < 1e-9

    loss.backward()
    ref_grad = -prob / (N * C)
    assert np.max(np.abs(pred.grad.data - ref_grad)) < 1e-7


def test_smooth_l1_and_huber():
    rng = np.random.default_rng(2)
    x = rng.standard_normal((4, 3))
    y = rng.standard_normal((4, 3))
    inp = Tensor(x.copy(), requires_grad=True, dtype="float64")
    tgt = Tensor(y.copy(), dtype="float64")

    for beta in (0.5, 1.0):
        loss = nn.SmoothL1Loss(beta=beta)(inp, tgt)
        diff = x - y
        ref = np.where(
            np.abs(diff) < beta,
            0.5 * diff**2 / beta,
            np.abs(diff) - 0.5 * beta,
        ).mean()
        assert abs(float(loss.data) - ref) < 1e-10

    inp2 = Tensor(x.copy(), requires_grad=True, dtype="float64")
    hl = nn.HuberLoss(delta=1.0)(inp2, tgt)
    refh = np.where(
        np.abs(diff) <= 1.0, 0.5 * diff**2, 1.0 * (np.abs(diff) - 0.5)
    ).mean()
    assert abs(float(hl.data) - refh) < 1e-10

    # FD gradient check on SmoothL1
    def f(v):
        t_ = Tensor(v, dtype="float64")
        return float(nn.SmoothL1Loss(beta=0.5)(t_, tgt).data)

    g = _fd_grad(f, x.copy())
    inp3 = Tensor(x.copy(), requires_grad=True, dtype="float64")
    nn.SmoothL1Loss(beta=0.5)(inp3, tgt).backward()
    assert np.max(np.abs(inp3.grad.data - g)) < 1e-5


def test_bce_with_logits():
    rng = np.random.default_rng(3)
    z = rng.standard_normal((5, 2))
    t = rng.integers(0, 2, size=(5, 2)).astype(float)
    inp = Tensor(z.copy(), requires_grad=True, dtype="float64")
    tgt = Tensor(t.copy(), dtype="float64")
    loss = nn.BCEWithLogitsLoss()(inp, tgt)
    sig = 1.0 / (1.0 + np.exp(-z))
    ref = -(t * np.log(sig + 1e-10) + (1 - t) * np.log(1 - sig + 1e-10)).mean()
    assert abs(float(loss.data) - ref) < 1e-9

    def f(v):
        return float(nn.BCEWithLogitsLoss()(Tensor(v, dtype="float64"), tgt).data)

    g = _fd_grad(f, z.copy())
    inp2 = Tensor(z.copy(), requires_grad=True, dtype="float64")
    nn.BCEWithLogitsLoss()(inp2, tgt).backward()
    assert np.max(np.abs(inp2.grad.data - g)) < 1e-5


def _t(a, grad=False):
    return Tensor(
        np.asarray(a, dtype=np.float64).copy(), dtype="float64", requires_grad=grad
    )


def _scalar(a):
    return float(np.asarray(a).reshape(-1)[0])


def test_functional_elementwise_loss_reductions():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((4, 3))
    y = rng.standard_normal((4, 3))
    cases = {
        "mse": (F.mse_loss, (x - y) ** 2, {}),
        "l1": (F.l1_loss, np.abs(x - y), {}),
        "smooth_l1": (
            F.smooth_l1_loss,
            np.where(
                np.abs(x - y) < 0.7, 0.5 * (x - y) ** 2 / 0.7, np.abs(x - y) - 0.35
            ),
            {"beta": 0.7},
        ),
        "huber": (
            F.huber_loss,
            np.where(
                np.abs(x - y) <= 0.9, 0.5 * (x - y) ** 2, 0.9 * (np.abs(x - y) - 0.45)
            ),
            {"delta": 0.9},
        ),
    }
    for name, (fn, per_element, kwargs) in cases.items():
        for reduction, ref in (
            ("mean", per_element.mean()),
            ("sum", per_element.sum()),
            ("none", per_element),
        ):
            got = np.asarray(fn(_t(x), _t(y), reduction=reduction, **kwargs).data)
            assert np.allclose(got, ref, atol=1e-9), (name, reduction, got, ref)


def test_functional_cross_entropy_reductions_and_options():
    rng = np.random.default_rng(2)
    logits = rng.standard_normal((5, 4))
    labels = rng.integers(0, 4, size=5)
    logp = logits - np.log(np.exp(logits).sum(-1, keepdims=True))
    per_sample = -logp[np.arange(5), labels]
    for reduction, ref in (
        ("mean", per_sample.mean()),
        ("sum", per_sample.sum()),
        ("none", per_sample),
    ):
        got = np.asarray(
            F.cross_entropy(_t(logits), _t(labels), reduction=reduction).data
        )
        assert np.allclose(got, ref, atol=1e-10), (reduction, got, ref)

    # ignore_index + class weight
    labels2 = labels.copy()
    labels2[1] = -100
    weight = np.array([1.0, 2.0, 0.5, 3.0])
    keep = labels2 != -100
    safe = np.where(keep, labels2, 0)
    weighted = -logp[np.arange(5), safe] * weight[safe]
    got = np.asarray(
        F.cross_entropy(
            _t(logits), _t(labels2), weight=_t(weight), reduction="mean"
        ).data
    )
    ref = weighted[keep].sum() / weight[labels2[keep]].sum()
    assert abs(_scalar(got) - float(ref)) < 1e-8

    # label smoothing
    eps = 0.1
    smoothed = (1 - eps) * per_sample + (-(eps / 4) * logp.sum(-1))
    got = np.asarray(
        F.cross_entropy(
            _t(logits), _t(labels), reduction="mean", label_smoothing=eps
        ).data
    )
    assert abs(_scalar(got) - float(smoothed.mean())) < 1e-8


def test_functional_margin_ranking_loss_no_name_error():
    # Regression: F.margin_ranking_loss used to raise NameError on `input`.
    a = np.array([0.5, -1.0, 2.0])
    b = np.array([0.0, 0.5, 1.0])
    target = np.array([1.0, -1.0, 1.0])
    per_sample = np.maximum(0.0, -target * (a - b) + 0.3)
    for reduction, ref in (
        ("mean", per_sample.mean()),
        ("sum", per_sample.sum()),
        ("none", per_sample),
    ):
        got = np.asarray(
            F.margin_ranking_loss(
                _t(a), _t(b), _t(target), margin=0.3, reduction=reduction
            ).data
        )
        assert np.allclose(got, ref, atol=1e-12), (reduction, got, ref)


def test_functional_triplet_and_cosine_losses():
    rng = np.random.default_rng(3)
    anchor = rng.standard_normal((4, 3))
    positive = rng.standard_normal((4, 3))
    negative = rng.standard_normal((4, 3))
    d_ap = np.linalg.norm(anchor - positive, axis=-1) + 1e-6
    d_an = np.linalg.norm(anchor - negative, axis=-1) + 1e-6
    per_sample = np.maximum(0.0, d_ap - d_an + 1.0)
    got = np.asarray(
        F.triplet_margin_loss(
            _t(anchor), _t(positive), _t(negative), reduction="mean"
        ).data
    )
    assert abs(_scalar(got) - float(per_sample.mean())) < 1e-12

    x1 = rng.standard_normal((4, 3))
    x2 = rng.standard_normal((4, 3))
    y = np.array([1.0, -1.0, 1.0, -1.0])
    cos = np.sum(x1 * x2, axis=-1) / (
        (np.linalg.norm(x1, axis=-1) + 1e-10) * (np.linalg.norm(x2, axis=-1) + 1e-10)
    )
    per_sample = np.where(y == 1, 1 - cos, np.maximum(0.0, cos - 0.2))
    got = np.asarray(
        F.cosine_embedding_loss(
            _t(x1), _t(x2), _t(y), margin=0.2, reduction="mean"
        ).data
    )
    assert abs(_scalar(got) - float(per_sample.mean())) < 1e-12


def test_functional_kl_div_and_nll_loss():
    rng = np.random.default_rng(4)
    logits = rng.standard_normal((5, 4))
    labels = rng.integers(0, 4, size=5)
    logp = logits - np.log(np.exp(logits).sum(-1, keepdims=True))
    nll = -logp[np.arange(5), labels]
    got = np.asarray(F.nll_loss(_t(logp), _t(labels), reduction="mean").data)
    assert abs(_scalar(got) - float(nll.mean())) < 1e-10

    target = rng.uniform(0.05, 0.95, (5, 4))
    target = target / target.sum(-1, keepdims=True)
    kl = target * (np.log(target + 1e-10) - logp)
    got = np.asarray(F.kl_div(_t(logp), _t(target), reduction="mean").data)
    assert abs(_scalar(got) - float(kl.mean())) < 1e-10
    kl_log = np.exp(target) * (target - logp)
    got = np.asarray(
        F.kl_div(_t(logp), _t(target), reduction="sum", log_target=True).data
    )
    assert abs(_scalar(got) - float(kl_log.sum())) < 1e-10


def test_functional_losses_reject_invalid_arguments():
    x = np.ones((2, 3))
    for fn in (
        F.mse_loss,
        F.l1_loss,
        F.smooth_l1_loss,
        F.huber_loss,
        F.cross_entropy,
        F.nll_loss,
        F.kl_div,
        F.binary_cross_entropy,
        F.binary_cross_entropy_with_logits,
        F.margin_ranking_loss,
        F.triplet_margin_loss,
        F.cosine_embedding_loss,
    ):
        try:
            fn(_t(x), _t(x), _t(x), reduction="bad")
        except (ValueError, TypeError):
            continue
        raise AssertionError(f"{fn.__name__} did not reject reduction='bad'")

    try:
        F.binary_cross_entropy(_t(x), _t(x), weight=_t(np.ones_like(x)))
    except NotImplementedError:
        pass
    else:
        raise AssertionError(
            "binary_cross_entropy weight should raise NotImplementedError"
        )


def test_loss_module_wrappers_exist():
    assert callable(nn.MSELoss())
    assert callable(nn.L1Loss())
    assert callable(nn.CrossEntropyLoss())
    assert callable(nn.NLLLoss())
    assert callable(nn.KLDivLoss())
    assert callable(nn.BCELoss())
    assert callable(nn.BCEWithLogitsLoss())
    assert callable(nn.SmoothL1Loss())
    assert callable(nn.HuberLoss())
    assert callable(nn.FocalLoss())
    assert callable(nn.TripletMarginLoss())
    assert callable(nn.ContrastiveLoss())
    assert callable(nn.MarginRankingLoss())
    assert callable(nn.CosineEmbeddingLoss())


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"{name}: OK")
