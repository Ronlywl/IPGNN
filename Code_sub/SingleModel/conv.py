import torch as th
from torch import nn

from dgl import function as fn
from dgl.nn.pytorch import edge_softmax
from dgl._ffi.base import DGLError
from dgl.nn.pytorch.utils import Identity
from dgl.utils import expand_as_pair


class myGATConv(nn.Module):
    def __init__(
        self,
        edge_feats,
        num_etypes,
        in_feats,
        out_feats,
        num_heads,
        feat_drop=0.0,
        attn_drop=0.0,
        negative_slope=0.2,
        residual=False,
        activation=None,
        allow_zero_in_degree=False,
        bias=False,
        alpha=0.0,
        node_types_array=None
    ):
        super(myGATConv, self).__init__()
        self._edge_feats = edge_feats
        self._num_heads = num_heads
        self._in_src_feats, self._in_dst_feats = expand_as_pair(in_feats)
        self._out_feats = out_feats
        self._allow_zero_in_degree = allow_zero_in_degree
        self.alpha = alpha
        self.activation = activation
        self.bias = bias

        
        self.edge_emb = nn.Embedding(num_etypes, edge_feats)
        self.num_node_types = 6
        self.type_W = nn.Parameter(th.FloatTensor(
            self.num_node_types, self._in_src_feats, self._out_feats * self._num_heads
        ))
        self.fc_e = nn.Linear(edge_feats, edge_feats * num_heads, bias=False)

        
        self.attn_l = nn.Parameter(th.FloatTensor(size=(1, num_heads, out_feats)))
        self.attn_r = nn.Parameter(th.FloatTensor(size=(1, num_heads, out_feats)))
        self.attn_e = nn.Parameter(th.FloatTensor(size=(1, num_heads, edge_feats)))

        self.feat_drop = nn.Dropout(feat_drop)
        self.attn_drop = nn.Dropout(attn_drop)
        self.leaky_relu = nn.LeakyReLU(negative_slope)

        
        if residual:
            if self._in_dst_feats != out_feats:
                self.res_fc = nn.Linear(self._in_dst_feats, num_heads * out_feats, bias=False)
            else:
                self.res_fc = Identity()
        else:
            self.register_buffer("res_fc", None)

        if bias:
            self.bias_param = nn.Parameter(th.zeros((1, num_heads, out_feats)))

        
        self.last_attn = None
        self.node_type_ids = node_types_array
        self.reset_parameters()

    def reset_parameters(self):
        gain = nn.init.calculate_gain("relu")
        nn.init.xavier_normal_(self.attn_l, gain=gain)
        nn.init.xavier_normal_(self.attn_r, gain=gain)
        nn.init.xavier_normal_(self.attn_e, gain=gain)
        nn.init.xavier_normal_(self.fc_e.weight, gain=gain)
        nn.init.xavier_normal_(self.type_W, gain=gain)
        if isinstance(self.res_fc, nn.Linear):
            nn.init.xavier_normal_(self.res_fc.weight, gain=gain)

        nn.init.xavier_normal_(self.edge_emb.weight, gain=gain)

    def set_allow_zero_in_degree(self, set_value: bool):
        self._allow_zero_in_degree = set_value
    def set_node_types(self, node_type_ids):
        self.node_type_ids = th.tensor(node_type_ids, dtype=th.long)
    def forward(self, graph, feat, e_feat, res_attn=None):
        with graph.local_scope():
            if e_feat is not None and e_feat.dim() != 1:
                e_feat = e_feat.view(-1)

            if not self._allow_zero_in_degree:
                if (graph.in_degrees() == 0).any():
                    raise DGLError(
                        "There are 0-in-degree nodes in the graph. "
                        "Add self-loop with dgl.add_self_loop(g) or set allow_zero_in_degree=True."
                    )

            
            if isinstance(feat, tuple):
                h_src = self.feat_drop(feat[0])
                h_dst = self.feat_drop(feat[1])
                feat_src = self.fc_src(h_src).view(-1, self._num_heads, self._out_feats)
                feat_dst = self.fc_dst(h_dst).view(-1, self._num_heads, self._out_feats)
            else:
                h_src = h_dst = self.feat_drop(feat)
                N = h_src.shape[0]
                W = self.type_W[self.node_type_ids[:N]]
                feat_src = th.bmm(h_src.unsqueeze(1), W).squeeze(1)
                feat_src = feat_src.view(-1, self._num_heads, self._out_feats)
                feat_dst = feat_src
                if graph.is_block:
                    feat_dst = feat_src[: graph.number_of_dst_nodes()]

            e_feat = self.edge_emb(e_feat)  
            e_feat = self.fc_e(e_feat).view(-1, self._num_heads, self._edge_feats)  

            ee = (e_feat * self.attn_e).sum(dim=-1).unsqueeze(-1)      
            el = (feat_src * self.attn_l).sum(dim=-1).unsqueeze(-1)    
            er = (feat_dst * self.attn_r).sum(dim=-1).unsqueeze(-1)    

            graph.srcdata.update({"ft": feat_src, "el": el})
            graph.dstdata.update({"er": er})
            graph.edata.update({"ee": ee})

            graph.apply_edges(fn.u_add_v("el", "er", "e"))
            e = self.leaky_relu(graph.edata.pop("e") + graph.edata.pop("ee"))  
            a = edge_softmax(graph, e)  
            a = self.attn_drop(a)

            if res_attn is not None:
                if res_attn.dim() == 2:
                    res_attn = res_attn.unsqueeze(-1)
                a = a * (1 - self.alpha) + res_attn * self.alpha

            graph.edata["a"] = a

            graph.update_all(fn.u_mul_e("ft", "a", "m"), fn.sum("m", "ft"))
            rst = graph.dstdata["ft"]  

            if self.res_fc is not None:
                resval = self.res_fc(h_dst).view(h_dst.shape[0], -1, self._out_feats)
                rst = rst + resval

            if self.bias:
                rst = rst + self.bias_param

            if self.activation:
                rst = self.activation(rst)

            self.last_attn = graph.edata["a"]  

            return rst
