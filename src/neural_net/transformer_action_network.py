"""
Transformer Action Network — Actor-Critic with attention over WM state.

Instead of flattening the entire WM state into an MLP, this network
restructures it into a sequence of tokens (context + per-option) and
applies self-attention. This lets the network compare options against
each other and against the context simultaneously.

Sequence layout: [context_token, option_0, option_1, ..., option_N]
- context_token: context embeddings (2×32d) + meta (4d) + coverage (1d) = 69d
- option_i: per-option signals (6 channels × 1d each) = 6d

Same API as ActionNetwork: forward(state) -> (logits, value)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class TransformerActionNetwork(nn.Module):
    """
    Transformer-based Actor-Critic: world_model_state -> (action_logits, state_value).

    Parses the flat WM state tensor into structured tokens using component_splits,
    then applies self-attention across context + option tokens.
    """

    def __init__(self, input_size: int, num_actions: int, hidden_size: int = 64,
                 num_layers: int = 2, num_heads: int = 4,
                 component_splits: list[int] | None = None):
        super().__init__()
        self.num_actions = num_actions
        self.d_model = hidden_size
        self.component_splits = component_splits or [32, 32, 4] + [num_actions] * 9 + [1]

        # Parse splits to determine dimensions
        # Layout: [emb_plain(32), emb_weighted(32), meta(4),
        #          blended(N), outside(N), match(N), edge_aff(N),
        #          unpositioned(N), neighbor(N), coverage(1)]
        self.ctx_dims = self.component_splits[:3]  # emb_plain, emb_weighted, meta
        self.num_signal_groups = len(self.component_splits) - 4  # everything between meta and coverage
        self.coverage_dim = self.component_splits[-1]  # 1

        # Number of options in WM state (may differ from num_actions)
        self.num_options = self.component_splits[3] if len(self.component_splits) > 3 else num_actions
        self.num_extra_actions = max(0, num_actions - self.num_options)

        # Context token: emb_plain + emb_weighted + meta + coverage
        ctx_input_dim = sum(self.ctx_dims) + self.coverage_dim
        # Option token: one value from each signal group
        opt_input_dim = self.num_signal_groups

        self.context_proj = nn.Linear(ctx_input_dim, self.d_model)
        self.option_proj = nn.Linear(opt_input_dim, self.d_model)

        # Learned token type embeddings (context vs option)
        self.type_embedding = nn.Embedding(2, self.d_model)

        # Positional embedding for options (so AN can learn option-position patterns)
        self.option_pos_embedding = nn.Embedding(self.num_options, self.d_model)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=num_heads,
            dim_feedforward=self.d_model * 4,
            dropout=0.0,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Policy head: per-option logit from each option token
        self.policy_head = nn.Linear(self.d_model, 1)

        # Extra action heads (e.g., focus): logit from context token
        if self.num_extra_actions > 0:
            self.extra_action_head = nn.Linear(self.d_model, self.num_extra_actions)

        # Value head: from context token
        self.value_head = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.ReLU(),
            nn.Linear(self.d_model, 1),
        )

    def _parse_state(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Parse flat state into context token and option tokens."""
        parts = torch.split(state, self.component_splits, dim=-1)

        # Context: emb_plain + emb_weighted + meta + coverage
        context = torch.cat([parts[0], parts[1], parts[2], parts[-1]], dim=-1)

        # Signal groups: everything between meta and coverage
        signal_groups = parts[3:-1]

        # Option tokens: for each option i, gather signal_i from each group
        option_list = []
        for i in range(self.num_options):
            signals = [sg[..., i:i+1] for sg in signal_groups]
            opt_token = torch.cat(signals, dim=-1)
            option_list.append(opt_token)

        is_batched = state.dim() > 1
        if is_batched:
            options = torch.stack(option_list, dim=1)
        else:
            options = torch.stack(option_list, dim=0)

        return context, options

    def forward(self, world_state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (action_logits, state_value)."""
        is_batched = world_state.dim() > 1
        if not is_batched:
            world_state = world_state.unsqueeze(0)

        context, options = self._parse_state(world_state)
        batch_size = world_state.shape[0]
        device = world_state.device

        # Project to d_model
        ctx_token = self.context_proj(context).unsqueeze(1)
        opt_tokens = self.option_proj(options)

        # Add type embeddings
        ctx_token = ctx_token + self.type_embedding(
            torch.zeros(batch_size, 1, dtype=torch.long, device=device))
        opt_tokens = opt_tokens + self.type_embedding(
            torch.ones(batch_size, self.num_options, dtype=torch.long, device=device))

        # Add option positional embeddings
        pos_ids = torch.arange(self.num_options, device=device).unsqueeze(0).expand(batch_size, -1)
        opt_tokens = opt_tokens + self.option_pos_embedding(pos_ids)

        # Concatenate: [context, opt0, opt1, ..., optN]
        sequence = torch.cat([ctx_token, opt_tokens], dim=1)

        # Transformer
        output = self.transformer(sequence)

        # Policy: logit per option token
        opt_output = output[:, 1:, :]
        option_logits = self.policy_head(opt_output).squeeze(-1)

        # Extra actions (e.g., focus): logit from context token
        if self.num_extra_actions > 0:
            ctx_output_for_extra = output[:, 0, :]
            extra_logits = self.extra_action_head(ctx_output_for_extra)
            logits = torch.cat([option_logits, extra_logits], dim=-1)
        else:
            logits = option_logits

        # Value: from context token
        ctx_output = output[:, 0, :]
        value = self.value_head(ctx_output).squeeze(-1)

        if not is_batched:
            logits = logits.squeeze(0)
            value = value.squeeze(0)

        return logits, value

    def select_action(self, world_state: torch.Tensor, epsilon: float = 0.1) -> int:
        """Epsilon-greedy action selection."""
        if torch.rand(1).item() < epsilon:
            return torch.randint(0, self.num_actions, (1,)).item()
        with torch.no_grad():
            logits, _ = self.forward(world_state)
            return logits.argmax().item()
