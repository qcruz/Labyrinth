"""
Transformer Action Network — Actor-Critic with attention over WM state.

Instead of flattening the entire WM state into an MLP, this network
restructures it into a sequence of tokens (context + per-option) and
applies self-attention. This lets the network compare options against
each other and against the context simultaneously.

Supports VARIABLE option counts: the same trained network handles 2, 5, 10+
options by inferring N from structured input. Uses sinusoidal positional
encoding so option count doesn't need to be fixed at init time.

Input formats:
  Structured (preferred): tuple of (context_tensor, option_tensor)
    - context_tensor: shape (ctx_dim,) or (B, ctx_dim)
    - option_tensor:  shape (N, num_signals) or (B, N, num_signals)
  Flat (backward compat): single tensor parsed via component_splits

Sequence layout: [context_token, option_0, option_1, ..., option_N]
- context_token: context embeddings (2x32d) + meta (4d) + coverage (1d) = 69d
- option_i: per-option signals (12 channels x 1d each) = 12d

Outputs: forward(state) -> (logits, value) or (logits, value, confidence)
  - logits: per-option action scores
  - value: estimated return (PPO critic)
  - confidence: P(correct) estimate, trained via BCE against ground truth
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math




def _sinusoidal_pe(n_positions: int, d_model: int, device: torch.device) -> torch.Tensor:
    """Generate sinusoidal positional encoding for n_positions."""
    pe = torch.zeros(n_positions, d_model, device=device)
    position = torch.arange(0, n_positions, dtype=torch.float32, device=device).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32, device=device)
                         * -(math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe


class TransformerActionNetwork(nn.Module):
    """
    Transformer-based Actor-Critic with confidence head.

    forward(state) -> (logits, value)           — backward compatible
    forward_with_confidence(state) -> (logits, value, confidence)
    an.last_confidence                          — cached from last forward()

    Confidence head: P(correct) trained via BCE against ground truth.
    Supports variable option counts via structured (context, options) input.
    """

    def __init__(self, input_size: int, num_actions: int, hidden_size: int = 64,
                 num_layers: int = 2, num_heads: int = 4,
                 component_splits: list[int] | None = None,
                 context_size: int | None = None,
                 num_signals: int | None = None):
        super().__init__()
        self.num_actions = num_actions
        self.d_model = hidden_size

        # New structured format params
        self._context_size = context_size
        self._num_signals = num_signals or 12

        # Legacy flat format params
        self.component_splits = component_splits or [32, 32, 4] + [num_actions] * 12 + [1]
        self.ctx_dims = self.component_splits[:3]
        self.num_signal_groups = len(self.component_splits) - 4
        self.coverage_dim = self.component_splits[-1]
        self.num_options = self.component_splits[3] if len(self.component_splits) > 3 else num_actions
        self.num_extra_actions = max(0, num_actions - self.num_options)

        # Context projection — handles both structured and flat
        ctx_input_dim = (context_size if context_size
                         else sum(self.ctx_dims) + self.coverage_dim)
        self.context_proj = nn.Linear(ctx_input_dim, self.d_model)

        # Option projection — handles both structured and flat
        opt_input_dim = self._num_signals if context_size else self.num_signal_groups
        self.option_proj = nn.Linear(opt_input_dim, self.d_model)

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

        # Extra action heads (e.g., focus): logit from context token
        if self.num_extra_actions > 0:
            self.extra_action_head = nn.Linear(self.d_model, self.num_extra_actions)

        # Value head: from context token + per-head landscape stats
        # (mean, max, std) for confidence, novelty, reward = 9 values
        self.value_head = nn.Sequential(
            nn.Linear(self.d_model + 9, self.d_model),
            nn.ReLU(),
            nn.Linear(self.d_model, 1),
        )

        # Confidence head: per-option P(correct) from each option token output.
        # Each option attends to context + all other options via transformer,
        # so its output carries contrastive information for discrimination.
        self.confidence_head = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.ReLU(),
            nn.Linear(self.d_model, 1),
            nn.Sigmoid(),
        )

        # Novelty head: per-option P(new_tokens) from each option token output.
        # Predicts how likely selecting this option is to surface rare/new tokens
        # in the world model. Trained on actual discovery outcomes.
        self.novelty_head = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.ReLU(),
            nn.Linear(self.d_model, 1),
            nn.Sigmoid(),
        )

        # Reward prediction head: predicts immediate step reward conditioned on
        # (context, action, confidence, novelty). Takes detached inputs so gradients
        # don't flow back to shared transformer or upstream heads.
        # Per-option output: each option gets its own reward prediction.
        self.reward_head = nn.Sequential(
            nn.Linear(2 * self.d_model + 2, self.d_model),
            nn.ReLU(),
            nn.Linear(self.d_model, 1),
        )

        # Scoring head: per-option WM channel scorer for submit answer selection.
        # Takes normalized WM data channels per option (excluding ctrl_id),
        # outputs scalar score. Shared weights across options — learns nonlinear
        # channel→score function. Trained via CE loss with separate optimizer.
        self.num_wm_channels = self._num_signals - 1  # exclude ctrl_id channel
        self.scoring_head = nn.Sequential(
            nn.Linear(self.num_wm_channels, 192),
            nn.ReLU(),
            nn.Linear(192, 96),
            nn.ReLU(),
            nn.Linear(96, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def _parse_flat_state(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Parse flat state into context token and option tokens (legacy format)."""
        parts = torch.split(state, self.component_splits, dim=-1)
        context = torch.cat([parts[0], parts[1], parts[2], parts[-1]], dim=-1)
        signal_groups = parts[3:-1]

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

    def forward(self, world_state, option_tensor=None):
        """
        Returns (action_logits, state_value).

        Accepts either:
          - world_state: flat tensor (backward compat, parsed via component_splits)
          - world_state: context tensor, option_tensor: option signals tensor
          - world_state: tuple of (context_tensor, option_tensor)
        """
        # Handle tuple input
        if isinstance(world_state, tuple):
            context_raw, options_raw = world_state
        elif option_tensor is not None:
            context_raw, options_raw = world_state, option_tensor
        else:
            # Legacy flat format
            is_batched = world_state.dim() > 1
            if not is_batched:
                world_state = world_state.unsqueeze(0)
            context_raw, options_raw = self._parse_flat_state(world_state)
            return self._forward_from_parsed(context_raw, options_raw, is_batched)

        # Structured format
        is_batched = context_raw.dim() > 1
        if not is_batched:
            context_raw = context_raw.unsqueeze(0)
            options_raw = options_raw.unsqueeze(0)

        return self._forward_from_parsed(context_raw, options_raw, is_batched)

    def _forward_from_parsed(self, context: torch.Tensor, options: torch.Tensor,
                             is_batched_original: bool) -> tuple[torch.Tensor, torch.Tensor]:
        """Core forward pass from parsed context and option tensors.

        Returns (logits, value). Confidence cached in self.last_confidence.
        """
        batch_size = context.shape[0]
        num_options = options.shape[1]
        device = context.device

        # Project to d_model
        ctx_token = self.context_proj(context).unsqueeze(1)
        opt_tokens = self.option_proj(options)

        # Save pre-transformer option representations for residual connection
        opt_tokens_residual = opt_tokens.clone()

        # Add type embeddings
        ctx_token = ctx_token + self.type_embedding(
            torch.zeros(batch_size, 1, dtype=torch.long, device=device))
        opt_tokens = opt_tokens + self.type_embedding(
            torch.ones(batch_size, num_options, dtype=torch.long, device=device))

        # Add sinusoidal positional encoding for options (variable-width safe)
        pos_enc = _sinusoidal_pe(num_options, self.d_model, device)
        opt_tokens = opt_tokens + pos_enc.unsqueeze(0)

        # Concatenate: [context, opt0, opt1, ..., optN]
        sequence = torch.cat([ctx_token, opt_tokens], dim=1)

        # Transformer
        output = self.transformer(sequence)

        # Policy: logit per option token
        # Residual: add back pre-transformer option_proj output so the
        # transformer can't erase per-option discriminating signal.
        opt_output = output[:, 1:, :] + opt_tokens_residual
        option_logits = self.policy_head(opt_output).squeeze(-1)

        # Extra actions (e.g., focus): logit from context token
        if self.num_extra_actions > 0:
            ctx_output_for_extra = output[:, 0, :]
            extra_logits = self.extra_action_head(ctx_output_for_extra)
            logits = torch.cat([option_logits, extra_logits], dim=-1)
        else:
            logits = option_logits

        # Context token output (used by value head below, after other heads compute)
        ctx_output = output[:, 0, :]

        # Per-option confidence: P(correct) from each option token output.
        # Each option token has attended to context + all other options,
        # giving contrastive signal for discrimination.
        opt_confidence = self.confidence_head(opt_output).squeeze(-1)

        # Per-option novelty: P(new_tokens) from each option token output.
        opt_novelty = self.novelty_head(opt_output).squeeze(-1)

        # Reward prediction: per-option, conditioned on (detached_ctx, option, conf, nov).
        # All inputs detached so reward head trains independently.
        ctx_detached = ctx_output.detach()  # [batch, d_model]
        ctx_expanded = ctx_detached.unsqueeze(1).expand_as(opt_output)  # [batch, n_opts, d_model]
        rew_input = torch.cat([
            ctx_expanded,
            opt_output.detach(),
            opt_confidence.detach().unsqueeze(-1),  # [batch, n_opts, 1]
            opt_novelty.detach().unsqueeze(-1),      # [batch, n_opts, 1]
        ], dim=-1)  # [batch, n_opts, 2*d_model + 2]
        reward_pred = self.reward_head(rew_input).squeeze(-1)  # [batch, n_opts]

        # Value head: ctx + per-head landscape stats (mean, max, std) — all detached.
        def _head_stats(t):
            """Compute (mean, max, std) across options dim for value head input."""
            return torch.cat([
                t.detach().mean(dim=-1, keepdim=True),
                t.detach().max(dim=-1, keepdim=True)[0],
                t.detach().std(dim=-1, keepdim=True).clamp(min=1e-6),
            ], dim=-1)  # [batch, 3]

        val_input = torch.cat([
            ctx_output,
            _head_stats(opt_confidence),  # [batch, 3]
            _head_stats(opt_novelty),     # [batch, 3]
            _head_stats(reward_pred),     # [batch, 3]
        ], dim=-1)  # [batch, d_model + 9]
        value = self.value_head(val_input).squeeze(-1)

        if not is_batched_original:
            logits = logits.squeeze(0)
            value = value.squeeze(0)
            opt_confidence = opt_confidence.squeeze(0)
            opt_novelty = opt_novelty.squeeze(0)
            reward_pred = reward_pred.squeeze(0)

        self.last_confidence = opt_confidence
        self.last_novelty = opt_novelty
        self.last_reward_pred = reward_pred
        return logits, value

    def forward_with_confidence(self, world_state, option_tensor=None
                                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (logits, value, confidence) — explicit 3-tuple version."""
        logits, value = self.forward(world_state, option_tensor)
        return logits, value, self.last_confidence

    def select_action(self, world_state, epsilon: float = 0.1,
                      option_tensor=None) -> int:
        """Epsilon-greedy action selection."""
        if isinstance(world_state, tuple):
            _, opts = world_state
            n_actions = opts.shape[0] if opts.dim() == 2 else opts.shape[1]
        elif option_tensor is not None:
            n_actions = option_tensor.shape[0] if option_tensor.dim() == 2 else option_tensor.shape[1]
        else:
            n_actions = self.num_actions

        if torch.rand(1).item() < epsilon:
            return torch.randint(0, n_actions, (1,)).item()
        with torch.no_grad():
            logits, _ = self.forward(world_state, option_tensor)
            return logits.argmax().item()
