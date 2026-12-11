"""The iterative fits of SiLo's subproblem solver, on one loss, in torch.

GIAnT-MATLAB's extractSources fits the activity (fitS), the
footprints (objfun_Hs) and the debias refit on one loss,

    sum((Z - T)^2 / (F (T + 1))),    T = H (S * k) + B,

the squared residual over a variance that follows the model (or, in the
debias refit, a variance held at F s0). :func:`variance_loss` is that
loss with its first and second derivatives in T; the activity and the
footprint problems put their own linear maps around it, and
:func:`projected_newton` minimizes either within bounds.

Both problems are convex, so they have one optimum, which the solver
reaches (MATLAB's fmincon runs stop at iteration caps before it). All
tensors carry a leading batch dimension, so that subproblems padded to a
common size are fitted together on the CPU or a GPU: padded pixels have
weight 0, padded sources are held at 0.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from threading import get_ident
from typing import Any

import torch
import torch.nn.functional as tnf


def variance_loss(
    z: torch.Tensor,
    t: torch.Tensor,
    w: torch.Tensor,
    s0: torch.Tensor | None = None,
    order: int = 2,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Return the solver's loss and its derivatives in the model T.

    Parameters
    ----------
    z, t : Tensor of shape (batch, pixels, frames)
        Data and model.
    w : Tensor of the same shape
        Weights 1 / F (the freshness); 0 for padding.
    s0 : Tensor of the same shape, optional
        If given, the variance term T + 1 is held at s0.
    order : {0, 1, 2}
        Highest derivative to return.

    Returns
    -------
    f : Tensor of shape (batch,)
        sum(w (z - t)^2 / (t + 1)), summed in float64.
    g, c : Tensor or None
        First and second derivative of each sample's term in t.
    """
    e = z - t
    if s0 is None:
        s = t + 1
        r = e / s
        f = (w * e * r).sum((-2, -1), dtype=torch.float64)
        if order == 0:
            return f, None, None
        g = -w * r * (2 + r)
        if order == 1:
            return f, g, None
        return f, g, 2 * w * (r + 1) ** 2 / s
    ws = w / s0
    f = (ws * e * e).sum((-2, -1), dtype=torch.float64)
    if order == 0:
        return f, None, None
    g = -2 * ws * e
    return f, g, (2 * ws if order == 2 else None)


class _LossWork:
    """:func:`variance_loss` for the repeated evaluations of one fit.

    The same operations in the same order on the same values, so the same
    results to the last bit, but the factors that do not change during the
    fit (-w, 2 w; with s0: w / s0, -2 w / s0,
    2 w / s0) are formed once, and the arrays of the data's shape are
    written into buffers kept for the next evaluation instead of new
    tensors each time. The derivatives returned are those buffers (or, for
    the curvature with s0, a tensor kept for the whole fit): use them
    before the next evaluation and do not change them.
    """

    def __init__(self, w: torch.Tensor, s0: torch.Tensor | None = None) -> None:
        """Form the fit's constant factors."""
        self.w, self.s0 = w, s0
        self._buf = {}
        if s0 is None:
            self.neg_w = -w
            self.two_w = 2 * w
        else:
            self.ws = w / s0
            self.neg_2ws = -2 * self.ws
            self.two_ws = 2 * self.ws

    def buffer(self, name: str, like: torch.Tensor) -> torch.Tensor:
        """Return a scratch tensor laid out as torch.empty_like(like).

        Returns
        -------
        torch.Tensor
            The buffer kept under name, made anew if its shape or
            stride differs from like.
        """
        b = self._buf.get(name)
        if b is None or b.shape != like.shape or b.stride() != like.stride():
            b = self._buf[name] = torch.empty_like(like)
        return b

    def loss(
        self, z: torch.Tensor, t: torch.Tensor, order: int
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Return variance_loss(z, t, w, s0, order); t is overwritten.

        Returns
        -------
        f : Tensor of shape (batch,)
            The loss, summed in float64.
        g, c : Tensor or None
            First and second derivative of each sample's term in t
            (kept buffers; None beyond order).
        """
        e = torch.sub(z, t, out=self.buffer("e", t))
        if self.s0 is None:
            s = t.add_(1)
            r = torch.div(e, s, out=self.buffer("r", t))
            f = e.mul_(self.w).mul_(r).sum((-2, -1), dtype=torch.float64)
            if order == 0:
                return f, None, None
            g = torch.mul(self.neg_w, r, out=self.buffer("g", t))
            g.mul_(torch.add(r, 2, out=e))
            if order == 1:
                return f, g, None
            c = torch.add(r, 1, out=self.buffer("c", t))
            return f, g, c.pow_(2).mul_(self.two_w).div_(s)
        f = torch.mul(self.ws, e, out=t).mul_(e)
        f = f.sum((-2, -1), dtype=torch.float64)
        if order == 0:
            return f, None, None
        g = torch.mul(self.neg_2ws, e, out=self.buffer("g", t))
        return f, g, (self.two_ws if order == 2 else None)


def _autocast(device_type: str) -> bool:
    """Return whether torch's autocast is on for tensors of device_type.

    Autocast changes the type operations compute in.

    Returns
    -------
    bool
        True if autocast is enabled for device_type.
    """
    try:
        return torch.is_autocast_enabled(device_type)
    except TypeError:  # torch before 2.4: no argument, and CUDA only
        return torch.is_autocast_enabled() or (
            device_type == "cpu" and torch.is_autocast_cpu_enabled()
        )


def _plain(z: torch.Tensor, b: torch.Tensor, w: torch.Tensor, s0: torch.Tensor | None) -> bool:
    """Return whether a fit's arrays suit :class:`_LossWork`.

    That is: no autograd, and z, b, w (and s0) contiguous, of one shape
    and type, as the solver makes them (the buffers then have the layout
    and type that the operations would give).

    Returns
    -------
    bool
        True if the arrays suit :class:`_LossWork`.
    """
    arrays = [a for a in (z, b, w, s0) if a is not None]
    return all(
        not a.requires_grad and a.is_contiguous() and a.shape == z.shape and a.dtype == z.dtype
        for a in arrays
    )


def _geometric_sum(x: torch.Tensor, a: float, taps: int, back: bool) -> torch.Tensor:
    """Return sum_d a^d x[t - d] over d < taps (x[t + d] if not back).

    By doubling: the sum over 2m taps is the sum over m plus a^m times
    itself shifted by m, so a kernel of n taps costs about 2 log2(n)
    shifted additions instead of n.

    Returns
    -------
    torch.Tensor
        The sum, of the shape of x.
    """

    def shifted_add(y: torch.Tensor, z: torch.Tensor, m: int, c: float) -> torch.Tensor:
        """Return y + c * (z shifted by m frames, zero-filled).

        Returns
        -------
        torch.Tensor
            The sum (y itself if m reaches past the frames).
        """
        if m >= y.shape[-1]:
            return y
        if y.requires_grad or z.requires_grad:
            # out= below is not differentiable; this is, and slower
            pad = (m, 0) if back else (0, m)
            cut = z[..., :-m] if back else z[..., m:]
            return y + c * tnf.pad(cut, pad)
        out = torch.empty_like(y)
        if back:
            out[..., :m] = y[..., :m]
            torch.add(y[..., m:], z[..., :-m], alpha=c, out=out[..., m:])
        else:
            out[..., -m:] = y[..., -m:]
            torch.add(y[..., :-m], z[..., m:], alpha=c, out=out[..., :-m])
        return out

    y, m = x, 1
    for bit in bin(taps)[3:]:
        y = shifted_add(y, y, m, a**m)
        m *= 2
        if bit == "1":
            y = shifted_add(x, y, 1, a)
            m += 1
    return y


class _KeptSum:
    """:func:`_geometric_sum` for inputs of one layout, into kept tensors.

    The same copies and additions on the same values in the same order,
    so the same sums to the last bit, but the additions alternate between
    two tensors made once (by torch.empty_like, as before) instead of
    a new tensor each, and the slices of those tensors are made once too:
    a call makes only three slices, of its input. The result is one of
    the kept tensors (or the input itself): use it before the next call.
    """

    def __init__(self, like: torch.Tensor, a: float, taps: int, back: bool) -> None:
        """Lay out the doubling schedule of :func:`_geometric_sum`."""
        n = like.shape[-1]
        bufs = (torch.empty_like(like), torch.empty_like(like))
        self.back = back
        self.steps = []
        inp = -1  # the input, as opposed to kept tensor 0 or 1

        def shifted_add(y: int, z: int, m: int, c: float) -> int:
            """Record y + c * (z shifted by m frames) into a kept tensor.

            The kept tensor is neither y nor z; the input only ever comes
            with m=1.

            Returns
            -------
            int
                The index (0 or 1) of the kept tensor written, or y
                itself if m reaches past the frames.
            """
            if m >= n:
                return y
            o = 1 if 0 in (y, z) else 0
            out = bufs[o]
            if back:
                cut = (out[..., :m], out[..., m:])
                ys = None if y == inp else (bufs[y][..., :m], bufs[y][..., m:])
                zs = None if z == inp else bufs[z][..., :-m]
            else:
                cut = (out[..., -m:], out[..., :-m])
                ys = None if y == inp else (bufs[y][..., -m:], bufs[y][..., :-m])
                zs = None if z == inp else bufs[z][..., m:]
            self.steps.append((cut, ys, zs, c))
            return o

        y, m = inp, 1
        for bit in bin(taps)[3:]:
            y = shifted_add(y, y, m, a**m)
            m *= 2
            if bit == "1":
                y = shifted_add(inp, y, 1, a)
                m += 1
        self.result = None if y == inp else bufs[y]

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Return the sum for x.

        Returns
        -------
        torch.Tensor
            One of the kept tensors, or x itself if no addition is needed.
        """
        if self.result is None:
            return x
        if self.back:
            head, body, shifted = x[..., :1], x[..., 1:], x[..., :-1]
        else:
            head, body, shifted = x[..., -1:], x[..., :-1], x[..., 1:]
        for (out_head, out_body), ys, zs, c in self.steps:
            if ys is None:
                out_head.copy_(head)
                torch.add(body, shifted if zs is None else zs, alpha=c, out=out_body)
            else:
                out_head.copy_(ys[0])
                torch.add(ys[1], zs, alpha=c, out=out_body)
        return self.result


class TimeKernel:
    """MATLAB convn(x, k, 'same') along the last axis, and its adjoint.

    k has an odd length, as the solver's kernels do. Only its nonzero
    stretch is applied (the kernels are causal: their first half is zero).
    A causal exponential (gain * decay^d from the centre on, as
    setParamsExtractTrial builds them) is applied by shifted
    additions (:func:`_geometric_sum`), other kernels by conv1d.
    """

    def __init__(self, k: torch.Tensor) -> None:
        """Find the kernel's nonzero stretch and whether it is exponential.

        Raises
        ------
        ValueError
            If the kernel does not have an odd length.
        """
        self._sums = {}
        k = k.flatten()
        if k.numel() % 2 != 1:
            raise ValueError("the kernel must have an odd length")
        c = k.numel() // 2
        nz = torch.nonzero(k).flatten()
        first, last = int(nz[0]), int(nz[-1])
        m = last - first + 1
        if m - 1 - c + first < 0 or c - first < 0:
            first, last, m = 0, k.numel() - 1, k.numel()
        ks = k[first : last + 1]
        self.fwd = ks.flip(0).reshape(1, 1, -1).contiguous()
        self.adj = ks.reshape(1, 1, -1).contiguous()
        self.pad_fwd = (m - 1 - c + first, c - first)
        self.pad_adj = (c - first, m - 1 - c + first)
        # a causal exponential, gain * decay^(0..lag) from the centre on
        self.gain, self.decay, self.lag = float(ks[0]), None, m - 1
        if first == c and m > 1:
            ratio = ks[1:] / ks[:-1]
            a = float(ratio[0])
            if 0 < a < 1 and bool(((ratio - a).abs() <= 1e-6 * a).all()):
                self.decay = a

    def _convolve_exponential(self, x: torch.Tensor, back: bool) -> torch.Tensor:
        """Return gain times :func:`_geometric_sum` of x, a new tensor.

        The sum is made in kept tensors (:class:`_KeptSum`, one per input
        layout) on the thread that first called this kernel, outside
        autograd and inference mode; any other call makes it in new
        tensors, as before there were kept ones (two threads would
        overwrite each other's kept tensors, and tensors made in
        inference mode cannot be written outside it).

        Returns
        -------
        torch.Tensor
            gain times the geometric sum of x.
        """
        a, taps = self.decay, self.lag + 1
        thread = get_ident()
        # setdefault: one thread owns the kept tensors, also when two
        # threads make the first call at once
        if (
            x.requires_grad
            or torch.is_inference_mode_enabled()
            or self.__dict__.setdefault("_sum_thread", thread) != thread
        ):
            return self.gain * _geometric_sum(x, a, taps, back)
        key = (x.shape, x.stride(), x.dtype, x.device, back)
        kept = self._sums.get(key)
        if kept is None:
            kept = self._sums[key] = _KeptSum(x, a, taps, back)
        return self.gain * kept(x)

    def conv(self, x: torch.Tensor) -> torch.Tensor:
        """Return convn(x, k, 'same') along the last axis.

        Returns
        -------
        torch.Tensor
            The convolution, of the shape of x.
        """
        if self.decay is not None:
            return self._convolve_exponential(x, True)
        y = tnf.conv1d(tnf.pad(x.reshape(-1, 1, x.shape[-1]), self.pad_fwd), self.fwd)
        return y.reshape(x.shape)

    def conv_adj(self, x: torch.Tensor) -> torch.Tensor:
        """Return convn(x, flip(k), 'same'): the adjoint of :meth:`conv`.

        Returns
        -------
        torch.Tensor
            The adjoint convolution, of the shape of x.
        """
        if self.decay is not None:
            return self._convolve_exponential(x, False)
        y = tnf.conv1d(tnf.pad(x.reshape(-1, 1, x.shape[-1]), self.pad_adj), self.adj)
        return y.reshape(x.shape)


def _overlap_pairs(o: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Index pairs (j <= l) of a batch of symmetric overlap matrices.

    Pairs whose overlap is above 1e-12 of the geometric mean of their own
    (in any batch member), and every (j, j).

    Returns
    -------
    jj, ll : Tensor of int
        The first and second index of each pair, jj <= ll.
    """
    d = torch.sqrt(torch.diagonal(o, dim1=-2, dim2=-1))
    keep = (o > 1e-12 * d[:, :, None] * d[:, None, :]).any(0)
    keep = keep | torch.eye(o.shape[-1], dtype=torch.bool, device=o.device)
    jj, ll = torch.nonzero(torch.triu(keep), as_tuple=True)
    return jj, ll


class _PairSum:
    """Sums over source pairs: y_j = sum_l M_jl x_l, M stored for j <= l."""

    def __init__(self, jj: torch.Tensor, ll: torch.Tensor) -> None:
        """Index lists for the pairs and for their mirror images."""
        self.jj, self.ll = jj, ll
        self.off = torch.nonzero(jj != ll).flatten()
        self.jo, self.lo = jj[self.off], ll[self.off]
        self.self_idx = torch.nonzero(jj == ll).flatten()

    def apply(self, m: torch.Tensor, x: torch.Tensor, dim: int = -1) -> torch.Tensor:
        """Apply the pair sums: m holds the pairs along dim, x the sources.

        Returns
        -------
        torch.Tensor
            The sums y_j, of the shape of x.
        """
        y = torch.zeros_like(x)
        y.index_add_(dim, self.jj, m * x.index_select(dim, self.ll))
        if self.off.numel():
            y.index_add_(
                dim,
                self.lo,
                m.index_select(dim, self.off) * x.index_select(dim, self.jo),
            )
        return y


class ActivityProblem:
    """The activity fit: events S given footprints H and baseline B.

    Minimizes sum(w (Z - T)^2 / (T + 1)) + lam sum(S) with
    T = H (S * k) + B (MATLAB's fitS); with s0 the variance
    term is held at s0 (the debias refit).

    Parameters
    ----------
    z, b, w : Tensor of shape (batch, pixels, frames)
        Data, baseline and weights 1 / F.
    h : Tensor of shape (batch, pixels, sources)
        Footprints.
    k : Tensor of shape (length,)
        Temporal kernel.
    lam : float or Tensor
        L1 penalty on the events: a float for all, ``(batch, sources, 1)``
        for one per source, or ``(batch, sources, frames)`` per source and
        frame.
    s0 : Tensor of shape (batch, pixels, frames), optional
        Fixed variance term.
    """

    def __init__(
        self,
        z: torch.Tensor,
        h: torch.Tensor,
        b: torch.Tensor,
        k: torch.Tensor,
        w: torch.Tensor,
        lam: float,
        s0: torch.Tensor | None = None,
    ) -> None:
        """Keep the data and find the source pairs that overlap."""
        self.z, self.h, self.b, self.w = z, h, b, w
        self.ht = h.transpose(1, 2).contiguous()
        # a penalty tensor in the data's type and on its device (one of
        # another type would promote the gradient and the step)
        self.lam = (
            lam.to(dtype=z.dtype, device=z.device)
            if torch.is_tensor(lam)
            else float(lam)
        )
        self.s0 = s0
        self.kernel = TimeKernel(k)
        self.kernel_sq = TimeKernel(k * k)
        a = h.abs()
        self.pairs = _PairSum(*_overlap_pairs(a.transpose(1, 2) @ a))
        hh = h[:, :, self.pairs.jj] * h[:, :, self.pairs.ll]
        self.hht = hh.transpose(1, 2).contiguous()
        self.q = None
        self._tail = None
        self._work = _LossWork(w, s0)
        self._plain = _plain(z, b, w, s0) and h.dtype == z.dtype and not h.requires_grad

    def model(self, s: torch.Tensor) -> torch.Tensor:
        """Return T = H (S * k) + B.

        Returns
        -------
        torch.Tensor
            The model, of shape (batch, pixels, frames).
        """
        return self.h @ self.kernel.conv(s) + self.b

    def _loss(
        self, s: torch.Tensor, order: int
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Return variance_loss at T(S).

        It goes through :class:`_LossWork` (its buffers) for the solver's
        own tensors; with the plain expressions when autograd follows an
        array, the types differ, or autocast or inference mode is on.

        Returns
        -------
        f : Tensor of shape (batch,)
            The loss.
        g, c : Tensor or None
            First and second derivative in T (None beyond order).
        """
        x = self.kernel.conv(s)
        if (
            not self._plain
            or x.requires_grad
            or x.dtype != self.z.dtype
            or _autocast(x.device.type)
            or torch.is_inference_mode_enabled()
        ):
            t = self.h @ x + self.b
            return variance_loss(self.z, t, self.w, self.s0, order)
        t = self._work.buffer("t", self.z)
        torch.matmul(self.h, x, out=t).add_(self.b)
        return self._work.loss(self.z, t, order)

    def _penalty(self, s: torch.Tensor) -> torch.Tensor:
        """The L1 term at S, per batch member."""
        if torch.is_tensor(self.lam):
            return (self.lam * s).sum((-2, -1), dtype=torch.float64)
        return self.lam * s.sum((-2, -1), dtype=torch.float64)

    def value(self, s: torch.Tensor) -> torch.Tensor:
        """Return the loss at S, per batch member.

        Returns
        -------
        torch.Tensor
            The loss plus the L1 penalty, of shape (batch,).
        """
        f, _, _ = self._loss(s, 0)
        return f + self._penalty(s)

    def value_grad(self, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return loss and gradient at S; keeps the curvature for the products.

        Returns
        -------
        f : Tensor of shape (batch,)
            The loss plus the L1 penalty.
        grad : Tensor
            The gradient, in S's layout.
        """
        fixed_q = self.s0 is not None and self.q is not None
        f, g, c = self._loss(s, 1 if fixed_q else 2)
        if not fixed_q:
            # curvature summed over pixels: source pairs x frames
            self.q = self.hht @ c
            self._tail = None
        grad = self.kernel.conv_adj(self.ht @ g) + self.lam
        return f + self._penalty(s), grad

    def hess_mult(self, v: torch.Tensor) -> torch.Tensor:
        """Return the Hessian product at the point of the last :meth:`value_grad`.

        Returns
        -------
        torch.Tensor
            The product of the Hessian with v, in S's layout.
        """
        y = self.pairs.apply(self.q, self.kernel.conv(v), dim=1)
        return self.kernel.conv_adj(y)

    def hess_diag(self) -> torch.Tensor:
        """Return the Hessian's diagonal, in S's layout.

        Returns
        -------
        torch.Tensor
            The diagonal, in S's layout.
        """
        return self.kernel_sq.conv_adj(self.q[:, self.pairs.self_idx])

    def _tail_curvature(self) -> torch.Tensor:
        """Return each source's curvature summed over the decay that follows.

        sum_v m[v] decay^(2 (v - u)) over v >= u, for every frame u,
        with m the curvature of the source's own activity; from a
        cumulative sum in the log domain, which neither overflows nor
        cancels.

        Returns
        -------
        torch.Tensor
            The sums, with one more frame than the activity (a zero last frame).
        """
        if self._tail is None:
            m = self.q[:, self.pairs.self_idx]
            floor = m.flatten(1).amax(1).clamp_min(1e-300) * 1e-12
            m = torch.maximum(m, _per_member(floor, m)).to(torch.float64)
            n_t = m.shape[-1]
            ramp = (
                2
                * math.log(self.kernel.decay)
                * torch.arange(n_t, dtype=torch.float64, device=m.device)
            )
            log_tail = torch.logcumsumexp((m.log() + ramp).flip(-1), -1)
            tail = torch.exp(log_tail.flip(-1) - ramp)
            self._tail = torch.cat([tail, torch.zeros_like(tail[..., :1])], -1)
        return self._tail

    def preconditioner(
        self, free: torch.Tensor, diag: torch.Tensor
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        """Return an approximate inverse of the Hessian on the free events.

        With an exponential kernel the activity follows a first-order
        recursion, x[t] = decay x[t-1] + gain s[t]. Between two free
        events it only decays, so one source's Hessian on its free events
        factors as D^-T M D^-1, with D the recursion between consecutive
        free events and M diagonal (the curvature summed over the decay
        up to the next free event). Its inverse, D M^-1 D^T, costs a few
        passes over the frames. It is exact for one source up to the
        kernel's truncation; the coupling between sources is left to the
        conjugate gradients. Other kernels get the Hessian's diagonal.

        Returns
        -------
        Callable
            A function that applies the approximate inverse to a tensor
            of the layout of free.
        """
        fm = free.to(diag.dtype)
        a = self.kernel.decay
        if a is None:
            return lambda r: fm / diag * r
        n_t = free.shape[-1]
        lag = self.kernel.lag
        idx = torch.arange(n_t, device=free.device).expand(free.shape)
        last = torch.where(free, idx, -1).cummax(-1).values
        prv = torch.cat([torch.full_like(last[..., :1], -1), last[..., :-1]], -1)
        nxt = torch.where(free, idx, n_t).flip(-1).cummin(-1).values.flip(-1)
        nxt = torch.cat([nxt[..., 1:], torch.full_like(nxt[..., :1], n_t)], -1)
        gap_p, gap_n = idx - prv, nxt - idx
        dt = torch.float64
        cp = torch.where((prv >= 0) & (gap_p <= lag), a ** gap_p.to(dt), 0.0)
        cn = torch.where((nxt < n_t) & (gap_n <= lag), a ** gap_n.to(dt), 0.0)
        reach = gap_n.clamp(max=lag + 1)
        tail = self._tail_curvature()
        m = tail[..., :-1] - a ** (2 * reach.to(dt)) * tail.gather(-1, idx + reach)
        scale = fm.to(dt) / (self.kernel.gain**2 * m)
        prv, nxt = prv.clamp(min=0), nxt.clamp(max=n_t - 1)
        cp, cn = cp.to(diag.dtype), cn.to(diag.dtype)
        scale = scale.to(diag.dtype)

        def apply(r: torch.Tensor) -> torch.Tensor:
            """Return D M^-1 D^T on the free events.

            Returns
            -------
            torch.Tensor
                The product, of the layout of r.
            """
            u = (r - cn * r.gather(-1, nxt)) * scale
            return fm * (u - cp * u.gather(-1, prv))

        return apply


class FootprintProblem:
    """The footprint fit: super-resolved footprints Hs given the activity.

    Minimizes sum(w (Z - T)^2 / (T + 1)) with T = (G Hs) X + B,
    where G applies the footprint filter on the selected pixels (MATLAB's
    objfun_Hs and hessmult_Hs); with s0 the variance term is
    held at s0.

    Parameters
    ----------
    z, b, w : Tensor of shape (batch, pixels, frames)
    x : Tensor of shape (batch, sources, frames)
        Activity.
    g : Tensor of shape (batch, pixels, pixels)
        The footprint filter as a matrix.
    support : Tensor of bool, shape (batch, pixels, sources)
        Where Hs may be nonzero; it decides which source pairs interact.
    s0 : Tensor of shape (batch, pixels, frames), optional
        Fixed variance term.
    """

    def __init__(
        self,
        z: torch.Tensor,
        x: torch.Tensor,
        b: torch.Tensor,
        g: torch.Tensor,
        w: torch.Tensor,
        support: torch.Tensor,
        s0: torch.Tensor | None = None,
    ) -> None:
        """Keep the data and find the source pairs that interact."""
        self.z, self.x, self.b, self.w, self.g = z, x, b, w, g
        self.s0 = s0
        self.xt = x.transpose(1, 2).contiguous()
        act_mask = support.any(dim=2).any(dim=0)
        n_act = int(act_mask.sum())
        if 0 < n_act < g.shape[-1]:
            self._act_idx = (
                torch.nonzero(act_mask, as_tuple=False).flatten().to(g.device)
            )
            self._g_act = g[:, :, self._act_idx].contiguous()
            self._gt_act = self._g_act.transpose(1, 2).contiguous()
            self._g2t_act = (
                (self._g_act * self._g_act).transpose(1, 2).contiguous()
            )
            sup_act = support.index_select(1, self._act_idx).to(g.dtype)
            reach = self._g_act.abs() @ sup_act
        else:
            self._act_idx = None
            self.gt = g.transpose(1, 2).contiguous()
            self.g2t = (g * g).transpose(1, 2).contiguous()
            reach = g.abs() @ support.to(g.dtype)
        self.pairs = _PairSum(*_overlap_pairs(reach.transpose(1, 2) @ reach))
        self.xx = (x[:, self.pairs.jj] * x[:, self.pairs.ll]).transpose(1, 2)
        self.p = None
        self._work = _LossWork(w, s0)
        self._plain = (
            _plain(z, b, w, s0)
            and x.dtype == g.dtype == z.dtype
            and not (x.requires_grad or g.requires_grad)
        )

    def _scatter_act(self, part: torch.Tensor) -> torch.Tensor:
        """Scatter active-pixel rows ``part`` into full ``pixels`` layout."""
        out = part.new_zeros((part.shape[0], self.g.shape[-1], part.shape[2]))
        if part.requires_grad:
            return out.index_copy(1, self._act_idx, part)
        out.index_copy_(1, self._act_idx, part)
        return out

    def footprints(self, hs: torch.Tensor) -> torch.Tensor:
        """Return H = G Hs.

        Returns
        -------
        torch.Tensor
            The footprints, of shape (batch, pixels, sources).
        """
        if self._act_idx is not None:
            return self._g_act @ hs.index_select(1, self._act_idx)
        return self.g @ hs

    def _loss(
        self, hs: torch.Tensor, order: int
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Return variance_loss at T(Hs).

        It goes through :class:`_LossWork` (its buffers) for the solver's
        own tensors; with the plain expressions when autograd follows an
        array, the types differ, or autocast or inference mode is on.

        Returns
        -------
        f : Tensor of shape (batch,)
            The loss.
        g, c : Tensor or None
            First and second derivative in T (None beyond order).
        """
        h = self.footprints(hs)
        if (
            not self._plain
            or h.requires_grad
            or h.dtype != self.z.dtype
            or _autocast(h.device.type)
            or torch.is_inference_mode_enabled()
        ):
            t = h @ self.x + self.b
            return variance_loss(self.z, t, self.w, self.s0, order)
        t = self._work.buffer("t", self.z)
        torch.matmul(h, self.x, out=t).add_(self.b)
        return self._work.loss(self.z, t, order)

    def value(self, hs: torch.Tensor) -> torch.Tensor:
        """Return the loss at Hs, per batch member.

        Returns
        -------
        torch.Tensor
            The loss, of shape (batch,).
        """
        return self._loss(hs, 0)[0]

    def value_grad(self, hs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return loss and gradient at Hs; keeps the curvature for the products.

        Returns
        -------
        f : Tensor of shape (batch,)
            The loss.
        grad : Tensor
            The gradient, in Hs's layout.
        """
        f, g, c = self._loss(hs, 2)
        # curvature summed over frames: pixels x source pairs; with s0
        # and the buffered loss it does not change during the fit (c is
        # then the same kept tensor), so the product is made once
        if (
            self.p is None
            or self.s0 is None
            or c is not self._work.two_ws
            or self.p.dtype != c.dtype
            or self.p.is_inference()
        ):
            self.p = c @ self.xx
        rhs = g @ self.xt
        if self._act_idx is None:
            return f, self.gt @ rhs
        return f, self._scatter_act(self._gt_act @ rhs)

    def hess_mult(self, v: torch.Tensor) -> torch.Tensor:
        """Return the Hessian product at the point of the last :meth:`value_grad`.

        Returns
        -------
        torch.Tensor
            The product of the Hessian with v, in Hs's layout.
        """
        if self._act_idx is None:
            return self.gt @ self.pairs.apply(self.p, self.g @ v)
        gv = self._g_act @ v.index_select(1, self._act_idx)
        return self._scatter_act(self._gt_act @ self.pairs.apply(self.p, gv))

    def hess_diag(self) -> torch.Tensor:
        """Return the Hessian's diagonal, in Hs's layout.

        Returns
        -------
        torch.Tensor
            The diagonal, in Hs's layout.
        """
        p_self = self.p[:, :, self.pairs.self_idx]
        if self._act_idx is None:
            return self.g2t @ p_self
        return self._scatter_act(self._g2t_act @ p_self)

    def preconditioner(
        self, free: torch.Tensor, diag: torch.Tensor
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        """Return the inverse of the Hessian's diagonal on the free entries.

        Returns
        -------
        Callable
            A function that multiplies a tensor of the layout of free
            by that inverse.
        """
        safe = torch.where(free, diag, torch.ones_like(diag))
        minv = free.to(diag.dtype) / safe
        return lambda r: minv * r


@dataclass
class FitInfo:
    """How a fit ended, per batch member.

    Attributes
    ----------
    loss : Tensor of shape (batch,)
        Final loss.
    optimality : Tensor of shape (batch,)
        Largest projected-gradient component at the end.
    predicted : Tensor of shape (batch,)
        Decrease of the loss that the last quadratic model predicted.
    iterations : Tensor of int, shape (batch,)
        Newton iterations used.
    converged : Tensor of bool, shape (batch,)
        Ended on the tolerance (False: iteration cap, or a line search
        that failed above it).
    evaluations : int
        Loss evaluations, for the batch.
    hess_products : int
        Hessian products, for the batch.
    history : list of Tensor
        Loss after each iteration, if requested.
    """

    loss: torch.Tensor
    optimality: torch.Tensor
    predicted: torch.Tensor
    iterations: torch.Tensor
    converged: torch.Tensor
    evaluations: int = 0
    hess_products: int = 0
    history: list = field(default_factory=list)


def _dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Inner product of each batch member, in float64.

    Returns
    -------
    torch.Tensor
        The inner products, of shape (batch,).
    """
    return (a * b).flatten(1).sum(1, dtype=torch.float64)


def _per_member(v: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Return a per-member vector shaped to broadcast against like.

    Returns
    -------
    torch.Tensor
        v reshaped to (batch, 1, ..., 1), with as many dimensions as like.
    """
    return v.reshape(-1, *([1] * (like.dim() - 1)))


def _scale(s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """Each batch member of a times its own scalar.

    Returns
    -------
    torch.Tensor
        The scaled tensor, of the shape and type of a.
    """
    return _per_member(s.to(a.dtype), a) * a


def _pcg(
    amul: Callable[[torch.Tensor], torch.Tensor],
    rhs: torch.Tensor,
    precond: Callable[[torch.Tensor], torch.Tensor],
    tol: torch.Tensor,
    max_iter: int,
) -> tuple[torch.Tensor, int]:
    """Preconditioned conjugate gradients for a batch of systems.

    Returns
    -------
    x : Tensor
        The solution, of the shape of rhs.
    n : int
        The number of iterations made.
    """
    x = torch.zeros_like(rhs)
    r = rhs.clone()
    zv = precond(r)
    p = zv.clone()
    rz = _dot(r, zv)
    bnorm = torch.sqrt(_dot(rhs, rhs))
    active = bnorm > 0
    n = 0
    if not active.any():
        return x, n
    for n in range(1, max_iter + 1):
        ap = amul(p)
        pap = _dot(p, ap)
        ok = active & (pap > 0)
        alpha = torch.where(ok, rz / pap.clamp_min(1e-300), 0.0)
        x += _scale(alpha, p)
        r -= _scale(alpha, ap)
        active = ok & (torch.sqrt(_dot(r, r)) > tol * bnorm)
        if not active.any():
            break
        zv = precond(r)
        rz_new = _dot(r, zv)
        beta = torch.where(active, rz_new / rz.clamp_min(1e-300), 0.0)
        p = zv + _scale(beta, p)
        rz = rz_new
    return x, n


def _arc_search(
    problem: ActivityProblem | FootprintProblem,
    g: torch.Tensor,
    d: torch.Tensor,
    hd: torch.Tensor,
    q: torch.Tensor,
    delta: torch.Tensor,
    t: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
    search: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Backtracking search on the model along a projected step.

    From the step d (model value q, hd = H d), tries
    clamp(d + t delta) for the members in search, halving t
    until the model decreases enough.

    Returns
    -------
    d : Tensor
        The new step.
    hd : Tensor
        The new H d.
    q : Tensor
        The new model value.
    raw : Tensor
        The unprojected step taken.
    t : Tensor
        The step lengths.
    n_prod : int
        The number of Hessian products used.
    """
    grad_q = g + hd
    d_old, raw = d, d
    n_prod = 0
    for _ in range(40):
        raw_try = d_old + _scale(t, delta)
        d_try = torch.maximum(torch.minimum(raw_try, hi), lo)
        hd_try = problem.hess_mult(d_try)
        n_prod += 1
        q_try = _dot(g, d_try) + 0.5 * _dot(d_try, hd_try)
        ok = search & (q_try <= q + 1e-4 * _dot(grad_q, d_try - d_old))
        okb = _per_member(ok, d)
        d = torch.where(okb, d_try, d)
        raw = torch.where(okb, raw_try, raw)
        hd = torch.where(okb, hd_try, hd)
        q = torch.where(ok, q_try, q)
        search = search & ~ok
        if not search.any():
            break
        t = torch.where(search, t / 2, t)
    return d, hd, q, raw, t, n_prod


def _model_step(
    problem: ActivityProblem | FootprintProblem,
    g: torch.Tensor,
    diag: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
    alive: torch.Tensor,
    tol: torch.Tensor,
    cg_iter: int,
    rounds: int,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Find a step that lowers the quadratic model within the bounds.

    Minimizes q(d) = g.d + d.Hd / 2 over lo <= d <= hi
    approximately, as trust-region Newton methods for bound constraints
    do: a projected, diagonally scaled gradient step picks the variables
    that no bound holds; then conjugate gradients on those, a backtracking
    search along the projected step, and again with the variables that
    reached a bound held there, until none does. Each search starts from
    twice the step length that the round before accepted.

    Returns
    -------
    d : Tensor
        The step.
    q : Tensor
        The model's value there (per member).
    n_prod : int
        The number of Hessian products.
    """
    zero = torch.zeros_like(g)
    q = torch.zeros(g.shape[0], dtype=torch.float64, device=g.device)
    # projected gradient step, from the exact step length along it
    delta = torch.maximum(torch.minimum(-g / diag, hi), lo)
    h_delta = problem.hess_mult(delta)
    curv = _dot(delta, h_delta)
    t = torch.where(curv > 0, -_dot(g, delta) / curv.clamp_min(1e-300), 1.0)
    d, hd, q, _, _, n_prod = _arc_search(
        problem, g, zero, zero, q, delta, t.clamp(max=1.0), lo, hi, alive
    )
    n_prod += 1
    free = (d > lo) & (d < hi)
    todo = alive
    t = torch.ones_like(q)
    for _ in range(rounds):
        fm = free.to(g.dtype)
        delta, n = _pcg(
            lambda v: fm * problem.hess_mult(fm * v),
            -(g + hd) * fm,
            problem.preconditioner(free, diag),
            tol,
            cg_iter,
        )
        n_prod += n
        search = todo & (_dot(delta, delta) > 0)
        if not search.any():
            break
        d, hd, q, raw, t, n = _arc_search(problem, g, d, hd, q, delta, t, lo, hi, search)
        n_prod += n
        t = (2 * t).clamp(max=1.0)
        # the variables that the bounds cut are held there from now on;
        # a member that none cut is done (whatever the others need)
        clipped = free & ((raw < lo) | (raw > hi)) & _per_member(search, d)
        todo = clipped.flatten(1).any(1)
        if not todo.any():
            break
        free = free & ~clipped
    return d, q, n_prod


def projected_newton(
    problem: ActivityProblem | FootprintProblem,
    x0: torch.Tensor,
    lb: torch.Tensor | float,
    ub: torch.Tensor | float,
    *,
    max_iter: int = 100,
    ftol: float | None = None,
    cg_iter: int = 100,
    cg_tol: float = 0.1,
    rounds: int = 10,
    history: bool = False,
) -> tuple[torch.Tensor, FitInfo]:
    """Minimize a convex function within bounds, for a batch of problems.

    A projected Newton method. Each iteration builds the quadratic model
    of the loss at the current point and lowers it within the bounds
    (:func:`_model_step`: a projected gradient step picks the variables
    that no bound holds; preconditioned conjugate gradients on the
    Hessian products solve for those; the variables that reach a bound
    are held there and the rest solved again). A backtracking search
    along that step enforces a sufficient decrease of the loss.

    Parameters
    ----------
    problem : object
        With value(x), value_grad(x) (which keeps the curvature),
        hess_mult(v), hess_diag() and preconditioner(free,
        diag); values are per batch member.
    x0 : Tensor of shape (batch, ...)
        Start; it is projected into the bounds.
    lb, ub : Tensor or float
        Bounds, broadcastable to x0. Variables with lb == ub stay
        there.
    max_iter : int
        Cap on the Newton iterations.
    ftol : float, optional
        A member has converged when its model predicts a decrease of the
        loss below ``ftol * (1 + |f|)``. Default 1e-12 in float64 and 1e-7
        in float32 (about the rounding of the loss).
    cg_iter, cg_tol : int, float
        Cap and largest relative residual of the conjugate gradients (the
        tolerance tightens as the fit converges).
    rounds : int
        Cap on the rounds of :func:`_model_step`.
    history : bool
        Keep the loss after each iteration.

    Returns
    -------
    x : Tensor
    info : FitInfo
    """
    dt = x0.dtype
    if ftol is None:
        ftol = 1e-12 if dt == torch.float64 else 1e-7
    lb = torch.as_tensor(lb, dtype=dt, device=x0.device)
    ub = torch.as_tensor(ub, dtype=dt, device=x0.device)
    x = torch.maximum(torch.minimum(x0, ub), lb)
    batch = x.shape[0]
    f, g = problem.value_grad(x)
    n_eval, n_prod = 1, 0
    alive = torch.ones(batch, dtype=torch.bool, device=x.device)
    converged = torch.zeros_like(alive)
    iters = torch.zeros(batch, dtype=torch.long, device=x.device)
    pred = torch.full_like(f, float("inf"))
    hist = [f.clone()] if history else []
    opt0 = None
    for _ in range(max_iter):
        lo, hi = lb - x, ub - x
        opt = torch.maximum(torch.minimum(-g, hi), lo).abs()
        opt = opt.flatten(1).amax(1).to(torch.float64)
        if opt0 is None:
            opt0 = opt.clamp_min(1e-300)
        diag = problem.hess_diag()
        floor = diag.flatten(1).amax(1).clamp_min(1e-300) * 1e-12
        diag = torch.maximum(diag, _per_member(floor, diag))
        tol = torch.sqrt(opt / opt0).clamp(1e-8, cg_tol)
        d, q, n = _model_step(problem, g, diag, lo, hi, alive, tol, cg_iter, rounds)
        n_prod += n
        pred = torch.where(alive, -q, pred)
        done = alive & (-q <= ftol * (1 + f.abs()))
        converged |= done
        alive &= ~done
        if not alive.any():
            break
        d = d * _per_member(alive, d)
        slope = _dot(g, d)
        # backtracking search on the loss along the step
        t = torch.ones_like(f)
        x_new, f_new, g_new = x, f.clone(), None
        search = alive.clone()
        for trial_no in range(40):
            trial = torch.maximum(torch.minimum(x + _scale(t, d), ub), lb)
            if trial_no == 0:
                ft, g_trial = problem.value_grad(trial)
            else:
                ft = problem.value(trial)
            n_eval += 1
            ok = search & (ft <= f + 1e-4 * t * slope)
            x_new = torch.where(_per_member(ok, x), trial, x_new)
            f_new = torch.where(ok, ft, f_new)
            search &= ~ok
            if trial_no == 0 and not search.any():
                g_new = g_trial
            if not search.any():
                break
            t = torch.where(search, t / 2, t)
        # a member whose search failed stays where it is; below the
        # rounding of the loss that counts as converged
        converged |= search & (pred <= 1e3 * ftol * (1 + f.abs()))
        alive &= ~search
        iters += alive.long()
        x = x_new
        if g_new is None:
            f, g = problem.value_grad(x)
            n_eval += 1
        else:
            f, g = f_new, g_new
        if history:
            hist.append(f.clone())
        if not alive.any():
            break
    lo, hi = lb - x, ub - x
    opt = torch.maximum(torch.minimum(-g, hi), lo).abs().flatten(1).amax(1)
    info = FitInfo(
        loss=f,
        optimality=opt,
        predicted=pred,
        iterations=iters,
        converged=converged,
        evaluations=n_eval,
        hess_products=n_prod,
        history=hist,
    )
    return x, info


def fit_activity(
    z: torch.Tensor,
    h: torch.Tensor,
    b: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    lam: float,
    s_start: torch.Tensor,
    *,
    s0: torch.Tensor | None = None,
    free: torch.Tensor | None = None,
    **options: Any,  # noqa: ANN401
) -> tuple[torch.Tensor, FitInfo]:
    """Fit the events S >= 0 (MATLAB's fitS), to convergence.

    Parameters
    ----------
    z, b, w : Tensor of shape (batch, pixels, frames)
        Data, baseline and weights 1 / F.
    h : Tensor of shape (batch, pixels, sources)
    k : Tensor
        Temporal kernel.
    lam : float or Tensor
        L1 penalty: float, ``(batch, sources, 1)``, or
        ``(batch, sources, frames)``.
    s_start : Tensor of shape (batch, sources, frames)
        Start (projected to >= 0).
    s0 : Tensor, optional
        Fixed variance term (the debias refit; see
        :class:`ActivityProblem`).
    free : Tensor of bool, optional
        Entries of S to fit; the others are held at 0.
    **options
        Passed to :func:`projected_newton`.

    Returns
    -------
    s : Tensor of shape (batch, sources, frames)
        The fitted events.
    info : FitInfo
        How the fit ended.
    """
    problem = ActivityProblem(z, h, b, k, w, lam, s0)
    ub = torch.full_like(s_start, float("inf"))
    if free is not None:
        ub = torch.where(free, ub, torch.zeros_like(ub))
        s_start = torch.where(free, s_start, torch.zeros_like(s_start))
    return projected_newton(problem, s_start, 0.0, ub, **options)


def fit_footprints(
    z: torch.Tensor,
    x: torch.Tensor,
    b: torch.Tensor,
    g: torch.Tensor,
    w: torch.Tensor,
    hs_start: torch.Tensor,
    valid: torch.Tensor,
    *,
    s0: torch.Tensor | None = None,
    **options: Any,  # noqa: ANN401
) -> tuple[torch.Tensor, FitInfo]:
    """Fit the super-resolved footprints Hs >= 0 on their support.

    MATLAB's footprint fit (objfun_Hs), to convergence.

    Parameters
    ----------
    z, b, w : Tensor of shape (batch, pixels, frames)
    x : Tensor of shape (batch, sources, frames)
        Activity.
    g : Tensor of shape (batch, pixels, pixels)
        The footprint filter as a matrix.
    hs_start : Tensor of shape (batch, pixels, sources)
        Start.
    valid : Tensor of bool, shape (batch, pixels, sources)
        Where Hs may be nonzero.
    s0 : Tensor, optional
        Fixed variance term (see :class:`FootprintProblem`).
    **options
        Passed to :func:`projected_newton`.

    Returns
    -------
    hs : Tensor of shape (batch, pixels, sources)
        The fitted footprints.
    info : FitInfo
        How the fit ended.
    """
    problem = FootprintProblem(z, x, b, g, w, valid, s0)
    ub = torch.where(
        valid,
        torch.full_like(hs_start, float("inf")),
        torch.zeros_like(hs_start),
    )
    return projected_newton(problem, hs_start, 0.0, ub, **options)
