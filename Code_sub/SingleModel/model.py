import sys
import torch
import torch.nn as nn
import dgl
from FinalEdition.ABIDE.opt import *
opt = OptInit().initialize()
from FinalEdition.ABIDE.SingleModel.GNN import MyGATNodeClassifier


def _is_single_graph_A_base(A_base):

    if not isinstance(A_base, (list, tuple)) or len(A_base) == 0:
        return False
    item0 = A_base[0]
    if not isinstance(item0, (list, tuple)) or len(item0) != 2:
        return False
    return torch.is_tensor(item0[0])


def _is_batched_A_base(A_base):
    if not isinstance(A_base, (list, tuple)) or len(A_base) == 0:
        return False
    g0 = A_base[0]
    if not isinstance(g0, (list, tuple)) or len(g0) == 0:
        return False
    item00 = g0[0]
    if not isinstance(item00, (list, tuple)) or len(item00) != 2:
        return False
    return torch.is_tensor(item00[0])


def build_dgl_graph_from_A_base(A_base, num_nodes: int, device: torch.device):
    src_all = []
    dst_all = []
    etype_all = []

    for rel_id, (ei, ev) in enumerate(A_base):
        if ei is None:
            continue
        if not torch.is_tensor(ei):
            ei = torch.as_tensor(ei)

        if ei.numel() == 0:
            continue

        ei = ei.to(device)
        dst = ei[0].long()
        src = ei[1].long()
        src_all.append(src)
        dst_all.append(dst)
        etype_all.append(torch.full((src.numel(),), rel_id, dtype=torch.long, device=device))

    if len(src_all) == 0:
        g = dgl.graph(
            (torch.empty(0, dtype=torch.long, device=device),
             torch.empty(0, dtype=torch.long, device=device)),
            num_nodes=num_nodes,
            device=device
        )
        e_type = torch.empty((0,), dtype=torch.long, device=device)
        return g, e_type

    src_all = torch.cat(src_all, dim=0)
    dst_all = torch.cat(dst_all, dim=0)
    e_type = torch.cat(etype_all, dim=0)

    g = dgl.graph((src_all, dst_all), num_nodes=num_nodes, device=device)
    return g, e_type


def build_batched_dgl_graph_from_A_base(A_base_batched, num_nodes_per_graph: int, device: torch.device):
    graphs = []
    etypes = []
    for A_base_g in A_base_batched:
        g, e_type = build_dgl_graph_from_A_base(A_base_g, num_nodes=num_nodes_per_graph, device=device)
        graphs.append(g)
        etypes.append(e_type)

    g_batch = dgl.batch(graphs)
    g_batch = g_batch.to(device)

    if len(etypes) == 0:
        e_type_batch = torch.empty((0,), dtype=torch.long, device=device)
    else:
        e_type_batch = torch.cat(etypes, dim=0).to(device)

    return g_batch, e_type_batch


class SimpleModel(nn.Module):
    def __init__(
            self,
            num_nodes: int,
            num_node_types: int,
            num_base_edge_types: int,
            in_dim: int,
            hidden_dim: int,
            out_dim: int,
            num_layers: int,
            heads=4,
            dropout: float = 0.1,
            residual: bool = True,
            type_emb_dim: int = 64,
            edge_emb_dim: int = 64,
            learnable_type_code: bool = False,
            alpha: float = 0.1,
            node_types_array: np.ndarray = None,
            **kwargs,
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.in_dim = in_dim
        self.num_node_types = num_node_types
        if isinstance(heads, int):
            heads_list = [heads] * num_layers + [1]
        else:
            heads_list = list(heads)
            if len(heads_list) != num_layers + 1:
                raise ValueError(
                    f"heads length must be num_layers+2026-01-17 18_08_51.txt, got {len(heads_list)} vs {num_layers + 1}")
        self.use_type = bool(learnable_type_code)
        if self.use_type:
            self.type_emb = nn.Embedding(num_node_types, type_emb_dim)
            nn.init.xavier_uniform_(self.type_emb.weight)
            self.type_proj = nn.Linear(type_emb_dim, in_dim, bias=False)
        self.encoder = MyGATNodeClassifier(
            num_nodes=num_nodes,
            num_etypes=num_base_edge_types,  
            edge_dim=edge_emb_dim,  
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            num_classes=out_dim,  
            num_layers=num_layers,
            heads=heads_list,
            activation=nn.ELU(),
            feat_drop=dropout,
            attn_drop=dropout,
            negative_slope=0.2,
            residual=residual,
            alpha=alpha,
            use_learnable_node_emb=False,  
            node_types_array=node_types_array
        )
        self.out_dim = out_dim

    def forward(self, A_base, X, node_types):
        device = X.device
        if _is_single_graph_A_base(A_base):
            if X.dim() != 2:
                raise ValueError(f"Single-graph mode expects X dim=2 [N,F], got {tuple(X.shape)}")
            N = X.size(0)

            if self.use_type:
                node_types_1d = node_types.view(-1).to(device)
                X = X + self.type_proj(self.type_emb(node_types_1d))

            g, e_type = build_dgl_graph_from_A_base(A_base, num_nodes=N, device=device)
            h = self.encoder(g, e_type, x=X)  
            return h.view(1, -1)

        elif _is_batched_A_base(A_base):
            A_base_batched = A_base

            if X.dim() == 3:
                
                B, N, F = X.shape
                X_flat = X.reshape(B * N, F)
                node_types_flat = node_types.reshape(B * N) if node_types is not None else None
                num_nodes_per_graph = N
            elif X.dim() == 2:
                N = self.num_nodes
                if X.size(0) % N != 0:
                    raise ValueError(
                        f"Batch-flat mode expects total_nodes divisible by self.num_nodes={N}, "
                        f"got total_nodes={X.size(0)}"
                    )
                B = X.size(0) // N
                X_flat = X
                node_types_flat = node_types.view(-1) if node_types is not None else None
                num_nodes_per_graph = N
            else:
                raise ValueError(f"Batch mode expects X dim=2 or 3, got {tuple(X.shape)}")

            if len(A_base_batched) != B:
                raise ValueError(f"A_base batch size mismatch: len(A_base)={len(A_base_batched)} vs B={B}")

            if self.use_type:
                node_types_flat = node_types_flat.to(device)
                X_flat = X_flat + self.type_proj(self.type_emb(node_types_flat))

            g_batch, e_type_batch = build_batched_dgl_graph_from_A_base(
                A_base_batched, num_nodes_per_graph=num_nodes_per_graph, device=device
            )

            h = self.encoder(g_batch, e_type_batch, x=X_flat)
            return h.view(B, -1)

        else:
            raise ValueError(
                "Unsupported A_base format. "
                "Expect single-graph: list[(edge_index, edge_value)] "
                "or batched: list[ list[(edge_index, edge_value)] ]."
            )