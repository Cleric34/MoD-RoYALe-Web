"""Compact (<10M params) Recurrent Actor-Critic network initialized from blank weights."""

import torch
import torch.nn as nn
from typing import Optional, Tuple


class ClashRoyaleAgent(nn.Module):
    """Spatial CNN + Card Embeddings + Scalar MLP -> GRU(256) -> Card-Conditioned FCN."""

    def __init__(
        self,
        in_channels: int = 12,
        num_cards: int = 16,
        card_emb_dim: int = 16,
        scalar_dim: int = 12,
        hidden_size: int = 256,
        arena_h: int = 32,
        arena_w: int = 18,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.arena_h = arena_h
        self.arena_w = arena_w

        # Spatial encoder (preserves spatial map for FCN tile head, pools for GRU)
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.spatial_pool = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 3)),  # [B, 64, 4, 3] -> 768
        )

        # Card embeddings (4 hand slots + next card = 5)
        self.card_emb = nn.Embedding(num_cards, card_emb_dim)
        self.scalar_mlp = nn.Sequential(
            nn.Linear(scalar_dim + 5 * card_emb_dim, 128),
            nn.ReLU(),
        )

        # Temporal memory
        self.gru = nn.GRU(768 + 128, hidden_size, batch_first=True)

        # Policy & Value heads
        self.card_head = nn.Linear(hidden_size, 5)  # 4 hand cards + Wait
        self.value_head = nn.Linear(hidden_size, 1)

        # Card-conditioned FCN tile head: [B, 64 + hidden_size, 32, 18] -> [B, 4, 32, 18]
        self.tile_head = nn.Sequential(
            nn.Conv2d(64 + hidden_size, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 4, kernel_size=1),
        )

        self._init_blank_weights()

    def _init_blank_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.orthogonal_(m.weight, gain=1.0)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        grid: torch.Tensor,
        hand_ids: torch.Tensor,
        scalars: torch.Tensor,
        hx: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = grid.size(0)
        feat_map = self.spatial_conv(grid)  # [B, 64, 32, 18]
        pooled = self.spatial_pool(feat_map).flatten(1)  # [B, 768]

        embs = self.card_emb(hand_ids).flatten(1)  # [B, 5 * card_emb_dim]
        sc = self.scalar_mlp(torch.cat([scalars, embs], dim=-1))  # [B, 128]

        gru_in = torch.cat([pooled, sc], dim=-1).unsqueeze(1)  # [B, 1, 896]
        gru_out, next_hx = self.gru(gru_in, hx)
        h = gru_out.squeeze(1)  # [B, 256]

        card_logits = self.card_head(h)  # [B, 5]
        value = self.value_head(h).squeeze(-1)  # [B]

        h_map = h.view(B, self.hidden_size, 1, 1).expand(-1, -1, self.arena_h, self.arena_w)
        tile_logits = self.tile_head(torch.cat([feat_map, h_map], dim=1))  # [B, 4, 32, 18]
        return card_logits, tile_logits, value, next_hx

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    agent = ClashRoyaleAgent()
    params = agent.count_parameters()
    print(f"ClashRoyaleAgent trainable parameters: {params:,} (limit: 10,000,000)")
    assert params < 10_000_000

    # Smoke test forward pass
    g = torch.zeros(1, 12, 32, 18)
    ids = torch.zeros(1, 5, dtype=torch.long)
    s = torch.zeros(1, 12)
    c_log, t_log, val, hx = agent(g, ids, s)
    print(f"Output shapes -> card: {tuple(c_log.shape)}, tile: {tuple(t_log.shape)}, value: {tuple(val.shape)}")
