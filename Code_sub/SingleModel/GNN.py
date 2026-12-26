import torch
import torch.nn as nn
from FinalEdition.ABIDE.SingleModel.conv import myGATConv


class MyGATNodeClassifier(nn.Module):
    def __init__(
        self,
        num_nodes: int,
        num_etypes: int,
        edge_dim: int,
        in_dim: int,
        hidden_dim: int,
        num_classes: int,
        num_layers: int,
        heads,
        activation=nn.ELU(),
        feat_drop: float = 0.0,
        attn_drop: float = 0.0,
        negative_slope: float = 0.2,
        residual: bool = True,
        alpha: float = 0.0,
        use_learnable_node_emb: bool = True,
        node_types_array = None
    ):
        super().__init__()

        if isinstance(heads, (list, tuple)):
            heads = list(heads)
        else:
            raise ValueError("heads must be a list/tuple, e.g., [4,4,2026-01-17 18_08_51.txt]")

        if len(heads) != num_layers + 1:
            raise ValueError(f"heads length must be num_layers+2026-01-17 18_08_51.txt, got len(heads)={len(heads)} vs {num_layers+1}")

        self.num_layers = num_layers
        self.gat_layers = nn.ModuleList()
        self.activation = activation
        self.use_learnable_node_emb = use_learnable_node_emb
        self.base_num_nodes = num_nodes  

        if use_learnable_node_emb:
            self.embed = nn.Parameter(torch.zeros((num_nodes, in_dim)))
            nn.init.xavier_normal_(self.embed, gain=1.414)
        else:
            self.embed = None

        self.gat_layers.append(
            myGATConv(
                edge_dim, num_etypes,
                in_dim, hidden_dim, heads[0],
                feat_drop=feat_drop,
                attn_drop=attn_drop,
                negative_slope=negative_slope,
                residual=False,
                activation=self.activation,
                bias=True,
                alpha=alpha,
                node_types_array=node_types_array
            )
        )

        for l in range(1, num_layers):
            self.gat_layers.append(
                myGATConv(
                    edge_dim, num_etypes,
                    hidden_dim * heads[l - 1],
                    hidden_dim,
                    heads[l],
                    feat_drop=feat_drop,
                    attn_drop=attn_drop,
                    negative_slope=negative_slope,
                    residual=residual,
                    activation=self.activation,
                    bias=True,
                    alpha=alpha,
                    node_types_array=node_types_array
                )
            )

        self.gat_layers.append(
            myGATConv(
                edge_dim, num_etypes,
                hidden_dim * heads[-2],
                num_classes,
                heads[-1],
                feat_drop=feat_drop,
                attn_drop=attn_drop,
                negative_slope=negative_slope,
                residual=residual,
                activation=None,
                bias=True,
                alpha=alpha,
                node_types_array=node_types_array
            )
        )

    def forward(self, g, e_feat, x=None):

        if e_feat is not None and e_feat.dim() != 1:
            e_feat = e_feat.view(-1)

        
        if x is not None and x.dim() == 3:
            x = x.reshape(-1, x.size(-1))

        if x is None:
            if self.embed is None:
                raise ValueError("x is None but use_learnable_node_emb=False; please provide x.")

            total_nodes = g.num_nodes()
            if total_nodes == self.embed.size(0):
                h = self.embed
            elif total_nodes % self.embed.size(0) == 0:
                rep = total_nodes // self.embed.size(0)
                h = self.embed.repeat(rep, 1)
            else:
                raise ValueError(
                    f"Cannot auto-repeat learnable embed: total_nodes={total_nodes}, "
                    f"embed_nodes={self.embed.size(0)}"
                )
        else:
            h = x

        res_attn = None

        for l in range(self.num_layers):
            h = self.gat_layers[l](g, h, e_feat, res_attn=res_attn)  
            res_attn = self.gat_layers[l].last_attn
            h = h.flatten(1)  

        out = self.gat_layers[-1](g, h, e_feat, res_attn=res_attn)   
        logits = out.mean(1)  
        return logits
