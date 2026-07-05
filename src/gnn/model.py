"""
Financial Contagion Monitor — src/gnn/model.py
M.S. Ramaiah Institute of Technology | AIP67 | 2026

FinancialGCN — Graph Convolutional Network for bank vulnerability classification.

Architecture:
  Input:  Node feature matrix X of shape [33, 14]
  Layer 1: GCNConv(14  → 64)  + ReLU + Dropout(0.3)
  Layer 2: GCNConv(64  → 32)  + ReLU + Dropout(0.3)
  Layer 3: GCNConv(32  →  2)  + LogSoftmax
  Output: Log-probabilities [33, 2] — class 0=safe, class 1=vulnerable

Training:
  Loss:       NLLLoss (paired with LogSoftmax output)
  Optimizer:  Adam (lr=0.01, weight_decay=5e-4)
  Target AUC: >= 0.80 on 20% held-out validation set
  Early stopping: patience=20 epochs

Why GCNConv and not GAT?
  GCNConv is sufficient for AUC >= 0.80 with 33 nodes and structured edges.
  GAT (Graph Attention) would use edge_attr for attention weights — an upgrade
  path if higher accuracy is needed, but not required for this project.
"""

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch_geometric.nn import GCNConv
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class FinancialGCN(nn.Module if TORCH_AVAILABLE else object):
    """
    3-layer Graph Convolutional Network for bank vulnerability classification.

    Input:  x [33, 14]  — node features
    Output: log_probs [33, 2]  — log-softmax vulnerabilty probabilities
            col 0 = P(safe), col 1 = P(vulnerable)

    Usage:
        model = FinancialGCN()
        log_probs = model(graph.x, graph.edge_index)
        probs = torch.exp(log_probs)          # convert to actual probabilities
        vuln_prob = probs[:, 1]               # vulnerability probability per bank
    """

    def __init__(
        self,
        in_channels: int = 14,
        hidden1: int = 64,
        hidden2: int = 32,
        out_channels: int = 2,
        dropout_p: float = 0.3,
    ):
        """
        Args:
            in_channels:  Number of input node features (14 for this project)
            hidden1:      First hidden layer width (64)
            hidden2:      Second hidden layer width (32)
            out_channels: Number of output classes (2: safe/vulnerable)
            dropout_p:    Dropout probability — regularization for 33-node graph
        """
        if not TORCH_AVAILABLE:
            raise ImportError(
                "PyTorch and torch_geometric are required. "
                "Install: pip install torch torch_geometric"
            )

        super(FinancialGCN, self).__init__()

        # Graph convolution layers
        self.conv1 = GCNConv(in_channels, hidden1)   # 14 → 64
        self.conv2 = GCNConv(hidden1, hidden2)        # 64 → 32
        self.conv3 = GCNConv(hidden2, out_channels)   # 32 → 2

        # Dropout for regularization
        # With only 33 nodes, overfitting is a real risk after ~150 epochs
        self.dropout = nn.Dropout(p=dropout_p)
        self.dropout_p = dropout_p

        # Track architecture params for serialization
        self.in_channels = in_channels
        self.hidden1 = hidden1
        self.hidden2 = hidden2
        self.out_channels = out_channels

    def forward(self, x: "torch.Tensor", edge_index: "torch.Tensor") -> "torch.Tensor":
        """
        Forward pass through 3 GCN layers.

        Args:
            x:          Node feature matrix [num_nodes, in_channels]
            edge_index: Graph connectivity [2, num_edges]

        Returns:
            log_probs:  Log-softmax output [num_nodes, out_channels]
                        Use torch.exp(log_probs) to get actual probabilities.
        """
        # Layer 1: 14 → 64
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)

        # Layer 2: 64 → 32
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)

        # Layer 3: 32 → 2 (no activation before log_softmax)
        x = self.conv3(x, edge_index)

        return F.log_softmax(x, dim=1)

    def get_embeddings(self, x: "torch.Tensor", edge_index: "torch.Tensor") -> "torch.Tensor":
        """
        Returns the 32-dimensional embeddings from layer 2 (before final conv).
        Used by GNNBankExplainer for feature importance computation.

        Returns:
            embeddings: [num_nodes, 32] tensor
        """
        x = F.relu(self.conv1(x, edge_index))
        x = self.dropout(x)
        x = F.relu(self.conv2(x, edge_index))
        # Note: dropout NOT applied here — we want deterministic embeddings
        return x

    def get_config(self) -> dict:
        """Returns architecture config for saving alongside model weights."""
        return {
            "in_channels": self.in_channels,
            "hidden1": self.hidden1,
            "hidden2": self.hidden2,
            "out_channels": self.out_channels,
            "dropout_p": self.dropout_p,
            "architecture": "FinancialGCN",
            "version": "2.0",
        }

    def __repr__(self) -> str:
        return (
            f"FinancialGCN("
            f"in={self.in_channels}, "
            f"h1={self.hidden1}, "
            f"h2={self.hidden2}, "
            f"out={self.out_channels}, "
            f"dropout={self.dropout_p}"
            f")"
        )


def count_parameters(model: "FinancialGCN") -> int:
    """Returns total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_model(
    model_path: str = "data/raw/gnn_model.pt",
    config: dict = None
) -> "FinancialGCN":
    """
    Loads a saved FinancialGCN from disk.
    Used by GNNInferenceEngine and GNNBankExplainer.

    Args:
        model_path: Path to saved state_dict (.pt file)
        config:     Architecture config dict. If None, uses defaults (14,64,32,2).

    Returns:
        FinancialGCN in eval() mode, loaded on CPU.
    """
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch required to load model.")

    import os
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"{model_path} not found. Run python main.py first to train the GNN."
        )

    if config:
        model = FinancialGCN(
            in_channels=config.get("in_channels", 14),
            hidden1=config.get("hidden1", 64),
            hidden2=config.get("hidden2", 32),
            out_channels=config.get("out_channels", 2),
            dropout_p=config.get("dropout_p", 0.3),
        )
    else:
        model = FinancialGCN()  # default architecture

    state_dict = torch.load(model_path, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()

    return model
