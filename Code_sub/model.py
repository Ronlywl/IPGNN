from torch_geometric.nn import TransformerConv
from ABIDE_Phenotype.dataload import build_base_adjs_from_dense_adj, node_types_cpu_build, dataloader
from ABIDE_Phenotype.dataload import get_ids, get_subject_score
from ABIDE_Phenotype.opt import *
from ABIDE_Phenotype.SingleModel.model import SimpleModel
import torch.nn.functional as F
from torch import nn
import torch
opt = OptInit().initialize()

class HPG(nn.Module):
    def __init__(self,norming):
        super(HPG, self).__init__()
        self.norming=norming
        self.num_layers = 4
        self.convs1 = nn.ModuleList()
        self.convs2 = nn.ModuleList()
        self.convs3 = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.convs1.append(TransformerConv(in_channels=2320,out_channels=20,heads=1))
        self.convs2.append(TransformerConv(in_channels=2320,out_channels=20,heads=1))
        self.convs3.append(TransformerConv(in_channels=2320,out_channels=20,heads=1))
        self.bns.append(nn.BatchNorm1d(20))
        self.convs1.append(TransformerConv(in_channels=20,out_channels=20, heads=1))
        self.convs2.append(TransformerConv(in_channels=20,out_channels=20, heads=1))
        self.convs3.append(TransformerConv(in_channels=20,out_channels=20, heads=1))
        self.bns.append(nn.BatchNorm1d(20))
        self.convs1.append(TransformerConv(in_channels=20, out_channels=20, heads=1))
        self.convs2.append(TransformerConv(in_channels=20, out_channels=20, heads=1))
        self.convs3.append(TransformerConv(in_channels=20, out_channels=20,heads=1))
        self.bns.append(nn.BatchNorm1d(20))
        self.convs1.append(TransformerConv(in_channels=20, out_channels= 20, heads=1))
        self.convs2.append(TransformerConv(in_channels=20, out_channels=20, heads=1))
        self.convs3.append(TransformerConv(in_channels=20,out_channels=20,heads=1))
        self.bns.append(nn.BatchNorm1d(20))
        self.out_fc = nn.Linear(80, 2)

        self.weights1 = torch.nn.Parameter(torch.empty(4).fill_(0.3))
        self.weights2 = torch.nn.Parameter(torch.empty(4).fill_(0.3))
        self.weights3 = torch.nn.Parameter(torch.empty(4).fill_(0.3))

        self.att_mlp = nn.Sequential(
            nn.Linear(60, 120),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(120, 60)
        )
        self.proj_w = nn.Linear(60, 20, bias=True)
        sex = self.norming[:, 0]
        sex = sex[(sex == 1) | (sex == 2)]
        if sex.size == 0:
            raise ValueError("SEX has no valid subjects.")
        p_sex = (sex == 1).mean()
        subject_IDs = get_ids()
        sites = get_subject_score(subject_IDs, score='SITE_ID')
        site = np.array([str(sites.get(subject_ID, '')).strip() for subject_ID in subject_IDs])
        site = site[~np.isin(np.char.lower(site), ['', '-9999', '-9999.0', '-1', '-1.0', 'nan', 'na', 'n/a', 'none', 'null', 'missing', 'unknown'])]
        if site.size == 0:
            raise ValueError("SITE has no valid subjects.")
        _, site_counts = np.unique(site, return_counts=True)
        p_site = site_counts / site.size
        age = self.norming[:, 1]
        age = age[np.isfinite(age) & (age > 0)]
        fiq = self.norming[:, 2]
        fiq = fiq[np.isfinite(fiq) & (fiq > 0)]
        if age.size == 0:
            raise ValueError("AGE has no valid subjects.")
        if fiq.size == 0:
            raise ValueError("FIQ has no valid subjects.")
        p_age = 0.0 if age.max() == age.min() else (age.mean() - age.min()) / (age.max() - age.min())
        p_fiq = 0.0 if fiq.max() == fiq.min() else (fiq.mean() - fiq.min()) / (fiq.max() - fiq.min())
        self.P = np.concatenate(([p_sex], p_site, [p_age, p_fiq]))
        self.beta_mlp = nn.Sequential(
            nn.Linear(len(self.P), 8),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(8, 2)
        )
        self.cls_mlp = nn.Sequential(
            nn.Linear(20, 10),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(10, 2)
        )

        self.a = torch.nn.Parameter(torch.Tensor(20, 1))

    def reset_parameters(self):
        for conv in self.convs1:
            conv.reset_parameters()
        for conv in self.convs2:
            conv.reset_parameters()
        for bn in self.bns:
            bn.reset_parameters()
        self.out_fc.reset_parameters()
        self.a.reset_parameters()
        torch.nn.init.normal_(self.weights)

    def forward(self, features, same_index,diff_index,edge_index):
        x = features
        x = F.dropout(x, p=opt.dropout, training=self.training)
        x1 = self.convs1[0](x,same_index)
        x2 = self.convs2[0](x,diff_index)
        xg = self.convs3[0](x,edge_index)
        weight1 = self.weights1[0] / (self.weights1[0]+self.weights2[0]+self.weights3[0])
        weight2 = self.weights2[0] / (self.weights1[0]+self.weights2[0]+self.weights3[0])
        weight3 = self.weights3[0] / (self.weights1[0]+self.weights2[0]+self.weights3[0])
        x=weight1*x1 + weight2*x2 + weight3*xg
        x = self.bns[0](x)
        x = F.leaky_relu(x, inplace=True)
        fc = x

        x = F.dropout(x, p=opt.dropout, training=self.training)
        x1 = self.convs1[1](x, same_index)
        x2 = self.convs2[1](x, diff_index)
        xg = self.convs3[1](x, edge_index)
        weight1 = self.weights1[1] / (self.weights1[1]+self.weights2[1]+self.weights3[1])
        weight2 = self.weights2[1] / (self.weights1[1]+self.weights2[1]+self.weights3[1])
        weight3 = self.weights3[1] / (self.weights1[1]+self.weights2[1]+self.weights3[1])
        x=weight1*x1 + weight2*x2 + weight3*xg
        x = self.bns[1](x)
        x = F.leaky_relu(x, inplace=True)
        fc = torch.cat((fc, x), dim=-1)

        x = F.dropout(x, p=opt.dropout, training=self.training)
        x1 = self.convs1[2](x, same_index)
        x2 = self.convs2[2](x, diff_index)
        xg = self.convs3[2](x, edge_index)
        weight1 = self.weights1[2] / (self.weights1[2]+self.weights2[2]+self.weights3[2])
        weight2 = self.weights2[2] / (self.weights1[2]+self.weights2[2]+self.weights3[2])
        weight3 = self.weights3[2] / (self.weights1[2]+self.weights2[2]+self.weights3[2])
        x=weight1*x1 + weight2*x2 + weight3*xg
        x = self.bns[2](x)
        x = F.leaky_relu(x, inplace=True)
        fc = torch.cat((fc, x), dim=-1)

        x = F.dropout(x, p=opt.dropout, training=self.training)
        x1 = self.convs1[3](x, same_index)
        x2 = self.convs2[3](x, diff_index)
        xg = self.convs3[3](x, edge_index)
        X_s = x1
        X_o = x2
        X_cat = torch.cat((xg,X_s,X_o),dim=1)
        att_weight = F.softmax(self.att_mlp(X_cat), dim=1)
        H_att = att_weight * X_cat
        H_proj = self.proj_w(H_att)
        P_tensor = torch.tensor(self.P, dtype=torch.float32).to(self.beta_mlp[0].weight.device)
        beta = F.softmax(self.beta_mlp(P_tensor), dim=0)
        beta_s = beta[0]
        beta_o = beta[1]

        H_final = H_proj + beta_s * X_s + beta_o * X_o

        logits = self.cls_mlp(H_final)
        return logits

class fc_hgnn(torch.nn.Module):

    def __init__(self,nonimg, phonetic_score):
        super(fc_hgnn, self).__init__()
        self.nonimg = nonimg
        self.phonetic_score = phonetic_score
        self._setup()

    def _setup(self):
        self.graph_level_model = SimpleModel(
            num_nodes=116,
            num_node_types=6,
            num_base_edge_types=37,
            in_dim=116,
            hidden_dim=64,
            out_dim=20,
            num_layers=2,
            heads=4,
            dropout=0.3,
            residual=True,
            type_emb_dim=64,
            edge_emb_dim=64,
            learnable_type_code=False,
            alpha=0.2,
            node_types_array=node_types_cpu_build(num_node_types=6)
        )
        self.population_graph_model = HPG(norming=self.nonimg)

    def forward(self, graphs):
        dl = dataloader()
        embeddings = []

        
        cnt=0
        for graph in graphs:
            graph_x = graph.x.float()
            A_base = build_base_adjs_from_dense_adj(
                node_adj=graph.adj,
                node_types_cpu=node_types_cpu_build(num_node_types=6),
                num_types=6,
                add_self_loop=True,
                device=torch.device("cpu")
            )
            node_types_cpu = node_types_cpu_build(num_node_types=6)
            embedding = self.graph_level_model(A_base, graph_x.to(opt.device), node_types_cpu.to(opt.device))
            embeddings.append(embedding)
            cnt+=1
        embeddings = torch.cat(tuple(embeddings))

        
        same_index, diff_index,edge_index = dl.get_inputs(self.nonimg, embeddings, self.phonetic_score)
        same_index = torch.tensor(same_index, dtype=torch.long).to(opt.device)
        diff_index = torch.tensor(diff_index, dtype=torch.long).to(opt.device)
        edge_index = torch.tensor(edge_index, dtype=torch.long).to(opt.device)
        predictions= self.population_graph_model(embeddings, same_index, diff_index, edge_index)
        return predictions