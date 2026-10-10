"""
Transformer Action Network — Actor-Critic with attention over WM state.

Instead of flattening the entire WM state into an MLP, this network
restructures it into a sequence of tokens (context + per-option) and
applies self-attention. This lets the network compare options against
each other and against the context simultaneously.

Sequence layout: [context_token, option_0, option_1, ..., option_N]
- context_token: context embedding (32d) + meta (4d) + coverage (1d) = 37d
- option_i: option embedding (32d) + 4 relevance signals (4d) = 36d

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
        self.component_splits = component_splits or [32, 32, 4] + [num_actions] * 4 + [1]

        # Compute input dimensions from splits
        ctx_emb_dim = self.component_splits[0]   # 32
        opt_emb_dim = self.component_splits[1]    # 32
        meta_dim = self.component_splits[2]       # 4
        # Remaining splits are per-option signals (4 of them) + coverage (1)
        num_option_signals = len(self.component_splits) - 4  # blended, outside, match, edge
        coverage_dim = self.component_splits[-1]  # 1

        # Context token: ctx_embedding + meta + coverage
        self.context_dim = ctx_emb_dim + meta_dim + coverage_dim
        # Option token: opt_embedding + one score from each signal group
        self.option_dim = opt_emb_dim + num_option_signals

        # Project context and options into d_model
        self.context_proj = nn.Linear(self.context_dim, self.d_model)
        self.option_proj = nn.Linear(self.option_dim, self.d_model)

        # Learned token type embeddings (context vs option)
        self.type_embedding = nn.Embedding(2, self.d_model)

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

        # Value head: from context token
        self.value_head = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.ReLU(),
            nn.Linear(self.d_model, 1),
        )

    def _parse_state(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Parse flat state into context token and option tokens.

        Returns:
            context: (batch, context_dim) or (context_dim,)
            options: (batch, num_actions, option_dim) or (num_actions, option_dim)
        """
        parts = torch.split(state, self.component_splits, dim=-1)
        # parts[0]: ctx_embedding (32d)
        # parts[1]: opt_embedding (32d)
        # parts[2]: meta (4d)
        # parts[3]: blended relevance (num_actions,)
        # parts[4]: outside relevance (num_actions,)
        # parts[5]: match confidence (num_actions,)
        # parts[6]: edge affinity (num_actions,)
        # parts[7]: coverage (1d)

        ctx_emb = parts[0]    # (32,) or (batch, 32)
        opt_emb = parts[1]    # (32,) or (batch, 32)
        meta = parts[2]       # (4,) or (batch, 4)
        coverage = parts[-1]  # (1,) or (batch, 1)

        # Signal groups: everything between meta and coverage
        signal_groups = parts[3:-1]  # each is (num_actions,) or (batch, num_actions)

        # Context token: concat ctx_emb + meta + coverage
        is_batched = state.dim() > 1
        context = torch.cat([ctx_emb, meta, coverage], dim=-1)

        # Option tokens: for each option i, concat opt_emb + signal_i from each group
        option_list = []
        for i in range(self.num_actions):
            signals = [sg[..., i:i+1] for sg in signal_groups]  # each (1,) or (batch, 1)
            opt_token = torch.cat([opt_emb] + signals, dim=-1)
            option_list.append(opt_token)

        if is_batched:
            options = torch.stack(option_list, dim=1)  # (batch, num_actions, option_dim)
        else:
            options = torch.stack(option_list, dim=0)  # (num_actions, option_dim)

        return context, options

    def forward(self, world_state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (action_logits, state_value)."""
        is_batched = world_state.dim() > 1
        if not is_batched:
            world_state = world_state.unsqueeze(0)

        context, options = self._parse_state(world_state)
        batch_size = world_state.shape[0]

        # Project to d_model
        ctx_token = self.context_proj(context).unsqueeze(1)  # (batch, 1, d_model)
        opt_tokens = self.option_proj(options)  # (batch, num_actions, d_model)

        # Add type embeddings
        type_ids_ctx = torch.zeros(batch_size, 1, dtype=torch.long,
                                   device=world_state.device)
        type_ids_opt = torch.ones(batch_size, self.num_actions, dtype=torch.long,
                                  device=world_state.device)
        ctx_token = ctx_token + self.type_embedding(type_ids_ctx)
        opt_tokens = opt_tokens + self.type_embedding(type_ids_opt)

        # Concatenate: [context, opt0, opt1, ..., optN]
        sequence = torch.cat([ctx_token, opt_tokens], dim=1)  # (batch, 1+num_actions, d_model)

        # Transformer
        output = self.transformer(sequence)  # (batch, 1+num_actions, d_model)

        # Policy: logit per option token
        opt_output = output[:, 1:, :]  # (batch, num_actions, d_model)
        logits = self.policy_head(opt_output).squeeze(-1)  # (batch, num_actions)

        # Value: from context token
        ctx_output = output[:, 0, :]  # (batch, d_model)
        value = self.value_head(ctx_output).squeeze(-1)  # (batch,)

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
