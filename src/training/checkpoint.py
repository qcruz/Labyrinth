"""
Save/load checkpoints for WM + AN pairs.

Bundles world model state, action network weights, optimizer state,
and training metadata into a single file for multi-session training.
"""

import os
import torch

from src.world_model.token_graph_world_model import TokenGraphWorldModel
from src.neural_net import ActionNetwork


def save_checkpoint(
    path: str,
    wm: TokenGraphWorldModel,
    an: ActionNetwork,
    optimizer: torch.optim.Optimizer | None = None,
    metadata: dict | None = None,
) -> None:
    """Save WM + AN checkpoint to disk."""
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    ckpt = {
        "world_model": wm.state_dict(),
        "action_net": an.state_dict(),
        "an_config": {
            "input_size": an.fc1.in_features,
            "num_actions": an.action_head.out_features,
            "hidden_size": an.fc1.out_features,
        },
        "wm_config": {
            "node_dim": wm.node_dim,
            "max_window_nodes": wm.max_window_nodes,
        },
    }
    if optimizer is not None:
        ckpt["optimizer"] = optimizer.state_dict()
    if metadata is not None:
        ckpt["metadata"] = metadata
    torch.save(ckpt, path)


def load_checkpoint(
    path: str,
    wm: TokenGraphWorldModel | None = None,
    an: ActionNetwork | None = None,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict:
    """
    Load checkpoint from disk.

    If wm/an/optimizer are provided, their state is restored in-place.
    If not provided, new instances are created from saved config.

    Returns dict with 'wm', 'an', 'optimizer_state', 'metadata'.
    """
    ckpt = torch.load(path, weights_only=False, map_location="cpu")

    # Restore or create WM
    if wm is None:
        cfg = ckpt["wm_config"]
        wm = TokenGraphWorldModel(
            node_dim=cfg["node_dim"],
            max_window_nodes=cfg["max_window_nodes"],
        )
    wm.load_state_dict(ckpt["world_model"])

    # Restore or create AN
    if an is None:
        cfg = ckpt["an_config"]
        an = ActionNetwork(
            input_size=cfg["input_size"],
            num_actions=cfg["num_actions"],
            hidden_size=cfg["hidden_size"],
        )
    an.load_state_dict(ckpt["action_net"])

    # Restore optimizer if provided and saved
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])

    return {
        "wm": wm,
        "an": an,
        "optimizer_state": ckpt.get("optimizer"),
        "metadata": ckpt.get("metadata", {}),
    }
