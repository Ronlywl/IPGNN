import os
import scipy.io as sio
from torch_geometric.data import Data
from networkx.convert_matrix import from_numpy_matrix
import networkx as nx
from torch_geometric.utils import remove_self_loops
from torch_sparse import coalesce
from torch_geometric.utils import to_networkx
from tqdm import tqdm

from FinalEdition.ABIDE.opt import *

opt = OptInit().initialize()

data_folder = opt.aal_data

def read_sigle_data(data):
    pcorr = np.abs(data)
    num_nodes = pcorr.shape[0]
    G = from_numpy_matrix(pcorr)
    A = nx.to_scipy_sparse_matrix(G)
    adj = A.tocoo()
    edge_att = np.zeros(len(adj.row))
    for i in range(len(adj.row)):
        edge_att[i] = pcorr[adj.row[i], adj.col[i]]
    edge_index = np.stack([adj.row, adj.col])
    edge_index, edge_att = remove_self_loops(torch.from_numpy(edge_index), torch.from_numpy(edge_att))
    edge_index = edge_index.long()
    edge_index, edge_att = coalesce(edge_index, edge_att, num_nodes,num_nodes)
    att = data
    att[att== float('inf')] = 0
    kind = np.where(edge_att > opt.alpha)[0]
    edge_index=edge_index[:,kind]
    edge_att=edge_att[kind]
    att_torch = torch.from_numpy(att).float()
    graph = Data(x=att_torch, edge_index=edge_index.long(), edge_attr=edge_att)
    
    return graph

def get_networks(subject_list,atlas_name="aal", variable='connectivity'):
    graphs = []
    cnt=0
    for subject in tqdm(subject_list, desc="Processing subjects"):
        fl = os.path.join(data_folder, subject+"_rois_"+atlas_name+".mat")
        matrix = sio.loadmat(fl)[variable]
        with np.errstate(divide='ignore', invalid='ignore'):
            norm_matrix = np.arctanh(matrix)
        graph = read_sigle_data(norm_matrix)
        a_graph=to_networkx(graph)
        A = np.array(nx.adjacency_matrix(a_graph).todense())
        graph.adj=A
        graphs.append(graph)
        cnt+=1

    return graphs

def get_node_feature():
    subject_IDs = get_ids()
    raw_feature = get_networks(subject_IDs,atlas_name='aal')
    return raw_feature

def get_ids(num_subjects=None):
    subject_IDs = np.genfromtxt(opt.aal_txt, dtype=str)
    if num_subjects is not None:
        subject_IDs = subject_IDs[:num_subjects]
    return subject_IDs




