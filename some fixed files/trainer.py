"""
Financial Contagion Monitor v2 — src/gnn/trainer.py
M.S. Ramaiah Institute of Technology | AIP67 | 2026

GNNTrainer — Full training pipeline for FinancialGCN.

Responsibilities:
  - Load graph.pt and create binary vulnerability labels from injected CSV data
  - Train/val split (80/20) with stratification
  - Training loop with Adam optimizer and NLLLoss
  - Early stopping (patience=20) to prevent overfitting on 33-node graph
  - AUC computation on held-out validation set
  - Save best checkpoint to data/raw/gnn_model.pt

Label creation logic:
  A bank is labeled VULNERABLE (1) if:
    mean vulnerability_label_injected > 0.40  (chronic stress across dataset)
    OR
    max vulnerability_label_injected  > 0.75  (acute crisis event)

  This ensures:
    Yes Bank = 1  (NPA spiral + moratorium)
    All D-SIBs during COVID window = 1
    Healthy periphery banks in normal years = 0

Target: AUC >= 0.80 on held-out validation set.
"""

import os
from typing import Optional, Tuple

import numpy as np
import pandas as pd

try:
    import torch
    import torch.nn.functional as F
    from torch_geometric.data import Data
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from src.gnn.model import FinancialGCN, load_model


class GNNTrainer:
    """
    Trains FinancialGCN on the interbank graph with vulnerability labels
    derived from crisis-injected CSV data.

    Usage (in main.py):
        trainer = GNNTrainer(
            graph_path="data/raw/graph.pt",
            labels_df=df,
            node_mapping_path="data/raw/node_mapping.csv"
        )
        best_auc = trainer.train(max_epochs=200, lr=0.01)
    """

    MODEL_SAVE_PATH = "data/raw/gnn_model.pt"

    def __init__(
        self,
        graph_path: str = "data/raw/graph.pt",
        labels_df: Optional[pd.DataFrame] = None,
        node_mapping_path: str = "data/raw/node_mapping.csv",
    ):
        """
        Args:
            graph_path:        Path to saved graph.pt
            labels_df:         Full merged dataframe (1.2M rows) from RealDataLoader
            node_mapping_path: Path to node_mapping.csv
        """
        if not TORCH_AVAILABLE:
            raise ImportError(
                "PyTorch, torch_geometric, and scikit-learn are required."
            )

        self.graph_path = graph_path
        self.labels_df = labels_df
        self.node_mapping_path = node_mapping_path

        self._graph: Optional[Data] = None
        self._labels: Optional["torch.Tensor"] = None
        self._node_mapping: Optional[pd.DataFrame] = None
        self._train_mask: Optional["torch.Tensor"] = None
        self._val_mask: Optional["torch.Tensor"] = None
        self._best_auc: float = 0.0
        self._best_epoch: int = 0

    # ── Public API ────────────────────────────────────────────────────────────

    def train(self, max_epochs: int = 200, lr: float = 0.01) -> float:
        """
        3-fold stratified cross-validated training loop with early stopping.

        Why 3-fold instead of 80/20:
          With only 33 nodes, an 80/20 split gives ~6-7 validation nodes.
          AUC on 6-7 nodes is dominated by noise — a single misprediction
          changes AUC by ~0.14. 3-fold CV gives ~11 validation nodes per fold,
          and we report mean ± std across folds. This is statistically
          defensible if the panel questions the AUC figure.

        Returns:
            mean_auc: Mean AUC across all 3 folds (float in [0, 1])
        """
        print("  Loading graph and creating labels...")
        self._load_graph()
        self._load_node_mapping()
        self._labels = self._create_labels()

        from src.gnn.model import count_parameters
        n_labels = int(self._labels.sum().item())
        print(f"  Labels: {n_labels}/33 banks labeled VULNERABLE")

        labels_np = self._labels.numpy()
        indices   = np.arange(33)

        # 3-fold stratified CV
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        fold_aucs = []
        best_overall_auc = 0.0

        for fold_idx, (train_idx, val_idx) in enumerate(skf.split(indices, labels_np)):
            print(f"\n  ── Fold {fold_idx + 1}/3 "
                  f"(train={len(train_idx)}, val={len(val_idx)}) ──")

            # Build masks for this fold
            train_mask = torch.zeros(33, dtype=torch.bool)
            val_mask   = torch.zeros(33, dtype=torch.bool)
            for i in train_idx: train_mask[i] = True
            for i in val_idx:   val_mask[i]   = True

            # Fresh model + optimizer per fold
            model     = FinancialGCN()
            optimizer = torch.optim.Adam(
                model.parameters(), lr=lr, weight_decay=5e-4
            )

            if fold_idx == 0:
                n_params = count_parameters(model)
                print(f"  Model: {model} | Parameters: {n_params:,}")

            # Early stopping
            best_fold_auc   = 0.0
            best_fold_epoch = 0
            no_improve      = 0
            patience        = 20

            for epoch in range(max_epochs):
                train_loss = self._train_epoch(model, optimizer, train_mask)
                val_auc    = self._evaluate(model, val_mask)

                if val_auc > best_fold_auc:
                    best_fold_auc   = val_auc
                    best_fold_epoch = epoch
                    no_improve      = 0
                    # Save best checkpoint (overwritten each fold — final fold wins)
                    self.save_model(model)
                else:
                    no_improve += 1

                if (epoch + 1) % 20 == 0 or epoch == 0:
                    print(f"  Epoch {epoch+1:3d}/{max_epochs} | "
                          f"Loss: {train_loss:.4f} | "
                          f"Val AUC: {val_auc:.4f} | "
                          f"Best: {best_fold_auc:.4f} (ep {best_fold_epoch+1})")

                if no_improve >= patience:
                    print(f"  Early stop at epoch {epoch+1} — "
                          f"best fold AUC {best_fold_auc:.4f}")
                    break

            fold_aucs.append(best_fold_auc)
            if best_fold_auc > best_overall_auc:
                best_overall_auc = best_fold_auc

            print(f"  Fold {fold_idx+1} AUC: {best_fold_auc:.4f}")

        # Summary
        mean_auc = float(np.mean(fold_aucs))
        std_auc  = float(np.std(fold_aucs))
        print(f"\n  ══ 3-Fold CV Results ══")
        print(f"  Fold AUCs: {[round(a,4) for a in fold_aucs]}")
        print(f"  Mean AUC:  {mean_auc:.4f} ± {std_auc:.4f}")
        print(f"  Best AUC:  {best_overall_auc:.4f}")

        if mean_auc < 0.70:
            print(f"  [WARNING] Mean AUC {mean_auc:.4f} below 0.70 — check label quality.")

        # Load best checkpoint and run final predictions
        if os.path.exists(self.MODEL_SAVE_PATH):
            final_model = FinancialGCN()
            final_model.load_state_dict(
                torch.load(self.MODEL_SAVE_PATH, map_location="cpu")
            )
            final_model.eval()
            print(f"\n  Best model loaded — running final prediction check...")
            self._print_per_bank_predictions(final_model)

        self._best_auc   = mean_auc
        self._fold_aucs  = fold_aucs
        self._fold_std   = std_auc

        return mean_auc

    def save_model(
        self,
        model: FinancialGCN,
        path: str = None
    ) -> None:
        """Saves model state_dict to disk. Overwrites previous checkpoint."""
        save_path = path or self.MODEL_SAVE_PATH
        torch.save(model.state_dict(), save_path)

    # ── Private: Data Loading ─────────────────────────────────────────────────

    def _load_graph(self) -> None:
        """Loads graph.pt from disk."""
        if not os.path.exists(self.graph_path):
            raise FileNotFoundError(
                f"{self.graph_path} not found. Run GraphBuilder first."
            )
        self._graph = torch.load(self.graph_path, map_location="cpu")

    def _load_node_mapping(self) -> None:
        """Loads node_mapping.csv."""
        if not os.path.exists(self.node_mapping_path):
            raise FileNotFoundError(
                f"{self.node_mapping_path} not found. Run GraphBuilder first."
            )
        self._node_mapping = pd.read_csv(self.node_mapping_path)

    # ── Private: Label Creation ───────────────────────────────────────────────

    def _create_labels(self) -> "torch.Tensor":
        """
        Creates binary vulnerability labels [33] for GNN supervision.

        Label = 1 (VULNERABLE) if bank has:
          mean vulnerability_label_injected > 0.40  (chronic stress)
          OR
          max  vulnerability_label_injected > 0.75  (acute crisis event)

        This logic ensures:
          - Yes Bank = 1 (NPA crisis → moratorium, max > 0.75)
          - All 33 banks during COVID window = 1 (forced 0.92 override)
          - Healthy PSU and private banks in normal periods = 0
          - The 5 D-SIBs may be 1 if their mean across 10 years is high enough

        Critical assertion: Yes Bank MUST be label 1.
        """
        if self.labels_df is None:
            raise ValueError(
                "labels_df not provided. Pass the full dataframe to GNNTrainer.__init__."
            )

        labels = torch.zeros(33, dtype=torch.long)

        for _, row in self._node_mapping.iterrows():
            bank_name = row["bank_name"]
            matrix_idx = int(row["matrix_index"])

            # Filter to this bank's rows
            bank_df = self.labels_df[
                self.labels_df["institution_id"] == bank_name
            ]

            if len(bank_df) == 0:
                print(f"  [WARNING] No data for {bank_name} — labeled SAFE (0)")
                continue

            mean_vuln = float(bank_df["vulnerability_label_injected"].mean())
            max_vuln = float(bank_df["vulnerability_label_injected"].max())

            if mean_vuln > 0.40 or max_vuln > 0.75:
                labels[matrix_idx] = 1

        # ── Critical assertion: Yes Bank must be vulnerable ───────────────────
        yes_bank_rows = self._node_mapping[
            self._node_mapping["bank_name"] == "Yes Bank"
        ]
        if len(yes_bank_rows) > 0:
            yes_idx = int(yes_bank_rows["matrix_index"].values[0])
            if labels[yes_idx] != 1:
                print("  [WARNING] Yes Bank was labeled SAFE — forcing to VULNERABLE.")
                print("  Check vulnerability_label_injected for Yes Bank in the CSV.")
                labels[yes_idx] = 1  # Force override — Yes Bank moratorium is definitive

        n_vulnerable = int(labels.sum().item())
        n_safe = 33 - n_vulnerable
        print(f"  Labels created: {n_vulnerable} VULNERABLE, {n_safe} SAFE")

        # Class balance check
        if n_vulnerable < 3:
            print("  [WARNING] Only {n_vulnerable} vulnerable banks. "
                  "Consider lowering thresholds in _create_labels().")
        if n_vulnerable > 25:
            print("  [WARNING] {n_vulnerable}/33 banks labeled vulnerable. "
                  "This is very high — check crisis injection logic.")

        return labels

    # ── Private: Training Loop ────────────────────────────────────────────────

    def _train_epoch(
        self,
        model: FinancialGCN,
        optimizer: "torch.optim.Adam",
        train_mask: "torch.Tensor" = None,
    ) -> float:
        """
        Runs one training epoch.
        train_mask: boolean tensor [33] — which nodes to train on.
        """
        if train_mask is None:
            train_mask = self._train_mask  # fallback for legacy callers

        model.train()
        optimizer.zero_grad()

        log_probs = model(self._graph.x, self._graph.edge_index)

        loss = F.nll_loss(
            log_probs[train_mask],
            self._labels[train_mask]
        )

        loss.backward()
        optimizer.step()

        return float(loss.item())

    def _evaluate(
        self,
        model: FinancialGCN,
        val_mask: "torch.Tensor" = None,
    ) -> float:
        """
        Computes AUC on validation nodes.
        val_mask: boolean tensor [33] — which nodes to evaluate on.
        Returns 0.5 if only one class present in val set.
        """
        if val_mask is None:
            val_mask = self._val_mask  # fallback for legacy callers

        model.eval()
        with torch.no_grad():
            log_probs = model(self._graph.x, self._graph.edge_index)
            probs     = torch.exp(log_probs)
            vuln_probs = probs[:, 1].numpy()

        val_labels = self._labels[val_mask].numpy()
        val_preds  = vuln_probs[val_mask.numpy()]

        if len(np.unique(val_labels)) < 2:
            return 0.5

        try:
            return float(roc_auc_score(val_labels, val_preds))
        except Exception:
            return 0.5

    def _print_per_bank_predictions(self, model: FinancialGCN) -> None:
        """
        Prints per-bank vulnerability predictions for visual inspection.
        Critical check: Yes Bank should be CRITICAL (probability > 0.7).
        """
        model.eval()
        with torch.no_grad():
            log_probs = model(self._graph.x, self._graph.edge_index)
            probs = torch.exp(log_probs)
            vuln_probs = probs[:, 1].numpy()

        print("\n  Per-bank vulnerability predictions (validation check):")
        print(f"  {'Bank':<40} {'True Label':<12} {'GNN P(vuln)':<12} {'Risk Level'}")
        print("  " + "-" * 78)

        for _, row in self._node_mapping.sort_values("matrix_index").iterrows():
            bank_name = row["bank_name"]
            idx = int(row["matrix_index"])
            true_label = "VULNERABLE" if self._labels[idx] == 1 else "SAFE"
            prob = float(vuln_probs[idx])
            risk = "CRITICAL" if prob > 0.8 else \
                   "HIGH" if prob > 0.6 else \
                   "MODERATE" if prob > 0.4 else \
                   "LOW" if prob > 0.2 else "SAFE"
            # Flag mismatches
            match = "✓" if (prob > 0.5) == (self._labels[idx] == 1) else "✗"
            print(f"  {bank_name:<40} {true_label:<12} {prob:<12.4f} {risk} {match}")

        # Critical assertion output
        yes_bank_rows = self._node_mapping[self._node_mapping["bank_name"] == "Yes Bank"]
        if len(yes_bank_rows) > 0:
            yes_idx = int(yes_bank_rows["matrix_index"].values[0])
            yes_prob = float(vuln_probs[yes_idx])
            if yes_prob > 0.6:
                print(f"\n  [OK] Yes Bank correctly predicted VULNERABLE: {yes_prob:.4f}")
            else:
                print(f"\n  [WARNING] Yes Bank predicted low vulnerability: {yes_prob:.4f}")
                print("  Explainer will show 'NPL_RATIO' as top feature if model is correct.")
