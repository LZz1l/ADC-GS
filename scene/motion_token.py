import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class MotionTokenGenerator(nn.Module):
    """
    Produces J motion tokens from a time embedding.

    Output:
        tokens: (J, token_dim) — reusable motion patterns at time t.
    """

    def __init__(self, time_emb_dim, num_tokens, token_dim, hidden_dim=128):
        super().__init__()
        self.num_tokens = num_tokens
        self.token_dim = token_dim
        self.net = nn.Sequential(
            nn.Linear(time_emb_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_tokens * token_dim),
        )

    def forward(self, time_emb):
        # time_emb: (D_t,)
        flat = self.net(time_emb)
        return flat.view(self.num_tokens, self.token_dim)


class SparseGate(nn.Module):
    """
    Maps each anchor feature f_v to a non-negative sparse assignment vector s_v ∈ R^J.

    ReLU output + L1 regularization (handled in the loss) gives soft sparsity that
    is stable to train. Most entries naturally collapse to 0.
    """

    def __init__(self, feat_dim, num_tokens, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_tokens),
        )

    def forward(self, anchor_feat):
        # anchor_feat: (N, feat_dim)
        return F.relu(self.net(anchor_feat))


class ResidualDeformHead(nn.Module):
    """
    Lightweight per-anchor residual ε_v(t) for motion that shared tokens cannot
    explain. Kept narrow and shallow on purpose: regularized by L_res.

    Outputs deltas for (xyz, scale, rotation, opacity, sh_color).
    """

    def __init__(self, feat_dim, time_emb_dim, hidden_dim=32):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(feat_dim + time_emb_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.head_xyz = nn.Linear(hidden_dim, 3)
        self.head_scale = nn.Linear(hidden_dim, 3)
        self.head_rot = nn.Linear(hidden_dim, 4)
        self.head_op = nn.Linear(hidden_dim, 1)
        self.head_rgb = nn.Linear(hidden_dim, 3)
        for m in [self.head_xyz, self.head_scale, self.head_rot, self.head_op, self.head_rgb]:
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, anchor_feat, time_emb_per_anchor):
        h = self.trunk(torch.cat([anchor_feat, time_emb_per_anchor], dim=-1))
        return (
            self.head_xyz(h),
            self.head_scale(h),
            self.head_rot(h),
            self.head_op(h),
            self.head_rgb(h),
        )


class MotionCausalTokenModule(nn.Module):
    """
    Motion-Causal Token Compression module.

    Replaces the coarse anchor-wise deformation with:

        ΔA_v(t) = Σ_{j=1..J} s_{v,j} · M_j(t, X_v) + ε_v(t)

    where M_j(t, X_v) is realized as a token feature T_j(t) projected onto
    deformation deltas via shared per-token heads, optionally modulated by the
    anchor feature. ε_v(t) is a small residual head.
    """

    def __init__(
        self,
        feat_dim,
        time_emb_dim,
        num_tokens=32,
        token_dim=64,
        hidden_dim=128,
        residual_hidden=32,
    ):
        super().__init__()
        self.num_tokens = num_tokens
        self.token_dim = token_dim

        self.token_gen = MotionTokenGenerator(
            time_emb_dim=time_emb_dim,
            num_tokens=num_tokens,
            token_dim=token_dim,
            hidden_dim=hidden_dim,
        )
        self.gate = SparseGate(feat_dim=feat_dim, num_tokens=num_tokens)

        self.token_head_xyz = nn.Linear(token_dim, 3)
        self.token_head_scale = nn.Linear(token_dim, 3)
        self.token_head_rot = nn.Linear(token_dim, 4)
        self.token_head_op = nn.Linear(token_dim, 1)
        self.token_head_rgb = nn.Linear(token_dim, 3)

        self.residual = ResidualDeformHead(
            feat_dim=feat_dim,
            time_emb_dim=time_emb_dim,
            hidden_dim=residual_hidden,
        )

        self.last_assignments = None
        self.last_residuals = None

    def forward(self, anchor_feat, time_emb):
        """
        anchor_feat: (N, feat_dim) — per-(coupled-)anchor feature f_v
        time_emb:    (D_t,) or (1, D_t) — shared time embedding for the frame

        Returns deltas: (dx, ds, dr, do, dc), each (N, *).
        """
        if time_emb.dim() == 2:
            time_emb_flat = time_emb[0]
        else:
            time_emb_flat = time_emb

        tokens = self.token_gen(time_emb_flat)  # (J, token_dim)

        s = self.gate(anchor_feat)  # (N, J)

        mixed = s @ tokens  # (N, token_dim)

        dx = self.token_head_xyz(mixed)
        ds = self.token_head_scale(mixed)
        dr = self.token_head_rot(mixed)
        do = self.token_head_op(mixed)
        dc = self.token_head_rgb(mixed)

        N = anchor_feat.shape[0]
        time_per = time_emb_flat.unsqueeze(0).expand(N, -1)
        rx, rs, rr, ro, rc = self.residual(anchor_feat, time_per)

        self.last_assignments = s
        self.last_residuals = (rx, rs, rr, ro, rc)

        return dx + rx, ds + rs, dr + rr, do + ro, dc + rc

    def sparse_loss(self):
        if self.last_assignments is None:
            return torch.tensor(0.0, device=next(self.parameters()).device)
        return self.last_assignments.abs().mean()

    def residual_loss(self):
        if self.last_residuals is None:
            return torch.tensor(0.0, device=next(self.parameters()).device)
        total = 0.0
        for r in self.last_residuals:
            total = total + r.pow(2).mean()
        return total / len(self.last_residuals)
