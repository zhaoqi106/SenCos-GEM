"""
KAN (Kolmogorov-Arnold Network) modules (lightweight, dependency-free).

This file provides a small KAN implementation intended for *prediction heads*,
so you can swap an MLP head with a spline-based KAN head without adding extra
third-party dependencies.

Design notes:
- `KANLinear` implements a base linear path plus a spline path.
- The spline path uses B-spline basis functions per input dimension.
- `KANHead` stacks multiple `KANLinear` layers similarly to an MLP.
"""

from __future__ import annotations

from typing import Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


def _build_activation(act: str) -> nn.Module:
    act = (act or "silu").lower()
    if act in {"silu", "swish"}:
        return nn.SiLU()
    if act == "relu":
        return nn.ReLU()
    if act == "gelu":
        return nn.GELU()
    if act == "leaky_relu":
        return nn.LeakyReLU()
    if act in {"identity", "none", "linear"}:
        return nn.Identity()
    raise ValueError(f"Unsupported activation: {act}")


class KANLinear(nn.Module):
    """
    A single KAN layer: base linear path + spline path (B-spline basis).

    Args:
        in_features: input dimension.
        out_features: output dimension.
        grid_size: number of intervals in the knot grid.
        spline_order: B-spline order (e.g. 3 for cubic).
        grid_range: (low, high) for the core grid range.
        base_activation: activation applied to the base path input.
        enable_spline_scaler: whether to use a learnable per-(out,in) scale for spline weights.
        bias: bias for the base linear path.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        grid_size: int = 5,
        spline_order: int = 3,
        grid_range: Union[Sequence[float], Tuple[float, float]] = (-1.0, 1.0),
        base_activation: str = "silu",
        enable_spline_scaler: bool = True,
        bias: bool = True,
        grid_update_mix: float = 0.5,
        grid_update_margin: float = 0.01,
    ):
        super().__init__()

        if in_features <= 0 or out_features <= 0:
            raise ValueError(f"in/out must be positive, got {in_features}/{out_features}")
        if grid_size <= 0:
            raise ValueError(f"grid_size must be positive, got {grid_size}")
        if spline_order < 0:
            raise ValueError(f"spline_order must be >= 0, got {spline_order}")
        if len(grid_range) != 2:
            raise ValueError(f"grid_range must be length-2, got {grid_range}")

        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.grid_size = int(grid_size)
        self.spline_order = int(spline_order)
        self.grid_update_mix = float(grid_update_mix)
        self.grid_update_margin = float(grid_update_margin)

        low, high = float(grid_range[0]), float(grid_range[1])
        if not (high > low):
            raise ValueError(f"grid_range must satisfy high > low, got {grid_range}")

        # Knot grid (uniform), extended by `spline_order` intervals on both sides.
        # n_knots = grid_size + 2*spline_order + 1
        h = (high - low) / self.grid_size
        knots = (torch.arange(-self.spline_order, self.grid_size + self.spline_order + 1) * h + low)
        grid = knots.unsqueeze(0).repeat(self.in_features, 1).contiguous()  # [in_features, n_knots]
        self.register_buffer("grid", grid)

        self.base_activation = _build_activation(base_activation)
        self.base_linear = nn.Linear(self.in_features, self.out_features, bias=bias)

        # Number of B-spline basis functions after recursion:
        # n_basis = grid_size + spline_order
        n_basis = self.grid_size + self.spline_order
        self.spline_weight = nn.Parameter(torch.zeros(self.out_features, self.in_features, n_basis))
        self.enable_spline_scaler = bool(enable_spline_scaler)
        if self.enable_spline_scaler:
            self.spline_scaler = nn.Parameter(torch.ones(self.out_features, self.in_features))

        self.reset_parameters()

    @torch.no_grad()
    def update_grid(self, x: torch.Tensor, *, mix: float | None = None, margin: float | None = None) -> None:
        """
        Update knot grid based on the current input distribution (data-adaptive grid).

        This is a lightweight approximation of the grid-adaptation used in many KAN implementations:
        - compute per-dimension quantiles to form an "adaptive" core grid
        - blend with a uniform core grid using `mix` for stability
        - extend by `spline_order` intervals on both sides

        Args:
            x: [B, in_features]
            mix: in [0,1], where 1 => purely uniform grid, 0 => purely adaptive grid.
            margin: expand the min/max range by this ratio (e.g. 0.01 means +1% on each side).
        """
        if x is None or (not torch.is_tensor(x)):
            return
        if x.dim() != 2 or x.size(-1) != self.in_features:
            return
        if x.size(0) < 2:
            return

        mix = self.grid_update_mix if mix is None else float(mix)
        margin = self.grid_update_margin if margin is None else float(margin)
        mix = max(0.0, min(1.0, mix))
        margin = max(0.0, margin)

        x = x.detach()
        # Core grid has (grid_size + 1) knot positions per dimension.
        qs = torch.linspace(
            0.0,
            1.0,
            self.grid_size + 1,
            device=x.device,
            dtype=x.dtype,
        )
        # adaptive_core: [in_features, grid_size+1]
        adaptive_core = torch.quantile(x, qs, dim=0).transpose(0, 1).contiguous()

        x_min = adaptive_core[:, 0]
        x_max = adaptive_core[:, -1]
        span = (x_max - x_min).clamp_min(1e-6)
        x_min = x_min - margin * span
        x_max = x_max + margin * span

        # uniform_core: [in_features, grid_size+1]
        t = torch.linspace(0.0, 1.0, self.grid_size + 1, device=x.device, dtype=x.dtype)
        uniform_core = x_min.unsqueeze(1) + (x_max - x_min).unsqueeze(1) * t.unsqueeze(0)

        core = mix * uniform_core + (1.0 - mix) * adaptive_core

        if self.spline_order > 0:
            left_step = (core[:, 1] - core[:, 0]).clamp_min(1e-6)
            right_step = (core[:, -1] - core[:, -2]).clamp_min(1e-6)
            left_ext = core[:, 0:1] - torch.arange(
                self.spline_order, 0, -1, device=x.device, dtype=x.dtype
            ).unsqueeze(0) * left_step.unsqueeze(1)
            right_ext = core[:, -1:] + torch.arange(
                1, self.spline_order + 1, device=x.device, dtype=x.dtype
            ).unsqueeze(0) * right_step.unsqueeze(1)
            new_grid = torch.cat([left_ext, core, right_ext], dim=1)
        else:
            new_grid = core

        if new_grid.shape == self.grid.shape:
            self.grid.copy_(new_grid)

    def reset_parameters(self) -> None:
        # Base linear uses PyTorch default init via nn.Linear.reset_parameters()
        self.base_linear.reset_parameters()
        # Start spline part near zero so the layer behaves like a stable MLP initially.
        nn.init.zeros_(self.spline_weight)
        if self.enable_spline_scaler:
            nn.init.ones_(self.spline_scaler)

    def b_splines(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute B-spline bases for each input dimension.

        Args:
            x: [B, in_features]
        Returns:
            bases: [B, in_features, grid_size + spline_order]
        """
        if x.dim() != 2 or x.size(-1) != self.in_features:
            raise ValueError(f"Expected x of shape [B, {self.in_features}], got {tuple(x.shape)}")

        x = x.unsqueeze(-1)  # [B, in_features, 1]
        grid = self.grid.unsqueeze(0).to(dtype=x.dtype)  # [1, in_features, n_knots]

        # Order-0 bases (piecewise constant)
        bases = ((x >= grid[..., :-1]) & (x < grid[..., 1:])).to(dtype=x.dtype)  # [B, in, n_knots-1]

        # Cox–de Boor recursion up to `spline_order`
        for k in range(1, self.spline_order + 1):
            left_num = x - grid[..., : -(k + 1)]
            left_den = (grid[..., k:-1] - grid[..., : -(k + 1)]).clamp_min(1e-12)
            right_num = grid[..., (k + 1) :] - x
            right_den = (grid[..., (k + 1) :] - grid[..., 1:-k]).clamp_min(1e-12)

            bases = (left_num / left_den) * bases[..., :-1] + (right_num / right_den) * bases[..., 1:]

        # Now bases shape is [B, in_features, grid_size + spline_order]
        return bases

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, in_features]
        Returns:
            y: [B, out_features]
        """
        base_out = self.base_linear(self.base_activation(x))

        bases = self.b_splines(x)  # [B, in, n_basis]
        bases_flat = bases.reshape(x.size(0), -1)  # [B, in*n_basis]

        spline_w = self.spline_weight
        if self.enable_spline_scaler:
            spline_w = spline_w * self.spline_scaler.unsqueeze(-1)
        spline_out = F.linear(bases_flat, spline_w.reshape(self.out_features, -1))

        return base_out + spline_out


class KANHead(nn.Module):
    """
    Stack of KANLinear layers to mimic an MLP prediction head API.
    """

    def __init__(
        self,
        layer_num: int,
        *,
        in_size: int,
        hidden_size: int,
        out_size: int,
        grid_size: int = 5,
        spline_order: int = 3,
        grid_range: Union[Sequence[float], Tuple[float, float]] = (-1.0, 1.0),
        dropout_rate: float = 0.0,
        base_activation: str = "silu",
        grid_update_mix: float = 0.5,
        grid_update_margin: float = 0.01,
    ):
        super().__init__()
        self.grid_update_mix = float(grid_update_mix)
        self.grid_update_margin = float(grid_update_margin)


        if layer_num < 1:
            raise ValueError(f"layer_num must be >= 1, got {layer_num}")

        dims = []
        if layer_num == 1:
            dims.append((in_size, out_size))
        else:
            dims.append((in_size, hidden_size))
            for _ in range(layer_num - 2):
                dims.append((hidden_size, hidden_size))
            dims.append((hidden_size, out_size))

        layers = []
        for i, (din, dout) in enumerate(dims):
            layers.append(
                KANLinear(
                    din,
                    dout,
                    grid_size=grid_size,
                    spline_order=spline_order,
                    grid_range=grid_range,
                    base_activation=base_activation,
                    grid_update_mix=grid_update_mix,
                    grid_update_margin=grid_update_margin,
                )
            )
            # Optional dropout between layers (not typical in original KAN, but useful for heads)
            if dropout_rate and dropout_rate > 0 and i < (len(dims) - 1):
                layers.append(nn.Dropout(dropout_rate))

        self.net = nn.Sequential(*layers)

    @torch.no_grad()
    def update_grid(self, x: torch.Tensor, *, mix: float | None = None, margin: float | None = None) -> None:
        """
        Update grids of all KANLinear layers using the distribution of their inputs.

        This will run a forward-like pass (without gradients) so that each subsequent layer's
        grid adapts to the transformed activations.
        """
        h = x
        for layer in self.net:
            if isinstance(layer, KANLinear):
                layer.update_grid(h, mix=mix, margin=margin)
                h = layer(h)
            else:
                h = layer(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


