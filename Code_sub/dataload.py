from sklearn.model_selection import StratifiedKFold
from ABIDE_Phenotype.graph import get_node_feature
from ABIDE_Phenotype.opt import *
import csv
opt = OptInit().initialize()
import os
import re
import glob


def get_next_fold_model_path(ckpt_path):
    pattern = re.compile(r'inffus_fold(\d+)\.pth')
    model_files = glob.glob(os.path.join(ckpt_path, 'inffus_fold*.pth'))
    max_fold_num = -1
    for file_path in model_files:
        filename = os.path.basename(file_path)
        match = pattern.match(filename)
        if match:
            fold_num = int(match.group(1))
            if fold_num > max_fold_num:
                max_fold_num = fold_num
    next_fold_num = max_fold_num + 1
    fold_model_path = os.path.join(ckpt_path, f"inffus_fold{next_fold_num}.pth")
    return fold_model_path


def communityaffine(file_path, node_types):
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    communities = [int(line.strip()) for line in lines if line.strip()]
    community_lists = [[] for _ in range(node_types)]
    for idx, c in enumerate(communities, start=1):
        community_lists[c - 1].append(idx)
    return community_lists


def build_node_types_from_communities(community_lists, num_nodes: int, device):
    node_types = torch.full((num_nodes,), -1, dtype=torch.long)
    for t, nodes in enumerate(community_lists):
        for nid_1based in nodes:
            node_types[nid_1based - 1] = t
    if (node_types < 0).any():
        raise ValueError("存在未被 communityaffine 分配模块的节点，请检查 atlas 文件与节点数是否匹配。")
    return node_types.to(device)


def node_types_cpu_build(num_node_types=6):
    community_lists = communityaffine(opt.AAL_altas_path, node_types=num_node_types)
    num_nodes = sum(len(x) for x in community_lists)
    node_types_cpu = build_node_types_from_communities(
        community_lists, num_nodes=num_nodes, device=torch.device("cpu")
    )
    return node_types_cpu


def build_base_adjs_from_dense_adj(node_adj, node_types_cpu, num_types=6, add_self_loop=True, device=None):
    if device is None:
        device = torch.device("cpu")

    if isinstance(node_adj, torch.Tensor):
        adj_cpu = node_adj.detach().cpu()
        src, dst = torch.nonzero(adj_cpu, as_tuple=True)
        src = src.long()
        dst = dst.long()
    else:
        src, dst = np.nonzero(node_adj)
        src = torch.from_numpy(src).long()
        dst = torch.from_numpy(dst).long()

    mask = (src != dst)
    src = src[mask]
    dst = dst[mask]

    num_rel = num_types * num_types
    empty_ei = torch.empty((2, 0), dtype=torch.long, device=device)
    empty_ev = torch.empty((0,), dtype=torch.float32, device=device)
    A_base = [(empty_ei, empty_ev) for _ in range(num_rel)]

    if src.numel() > 0:
        src_t = node_types_cpu.index_select(0, src)
        dst_t = node_types_cpu.index_select(0, dst)
        r = src_t * num_types + dst_t

        perm = torch.argsort(r)
        r_sorted = r[perm]
        src_s = src[perm]
        dst_s = dst[perm]

        uniq, counts = torch.unique_consecutive(r_sorted, return_counts=True)
        start = 0
        for u, c in zip(uniq.tolist(), counts.tolist()):
            sl = src_s[start:start + c]
            dl = dst_s[start:start + c]
            start += c

            edge_index = torch.stack([dl, sl], dim=0).to(device)
            edge_value = torch.ones(edge_index.size(1), dtype=torch.float32, device=device)
            A_base[u] = (edge_index, edge_value)

    if add_self_loop:
        idx = torch.arange(node_types_cpu.size(0), dtype=torch.long, device=device)
        self_ei = torch.stack([idx, idx], dim=0)
        self_ev = torch.ones(idx.numel(), dtype=torch.float32, device=device)
        A_base.append((self_ei, self_ev))

    return A_base


def _feature_similarity_from_correlation_torch(features: torch.Tensor) -> torch.Tensor:
    x = features
    x = x - x.mean(dim=1, keepdim=True)
    x = x / (x.std(dim=1, keepdim=True) + 1e-6)
    corr = (x @ x.t()) / (x.size(1) + 1e-6)
    corr = torch.clamp(corr, -1.0, 1.0)
    dist = 1.0 - corr
    sigma = dist.mean().clamp_min(1e-6)
    sim = torch.exp(-(dist * dist) / (2.0 * sigma * sigma))
    return sim

def standardization_intensity_normalization(dataset, dtype):
    mean = dataset.mean()
    std  = dataset.std()

    return ((dataset - mean) / std).astype(dtype)

def intensityNormalisationFeatureScaling(dataset, dtype):
    max = dataset.max()
    min = dataset.min()

    return ((dataset - min) / (max - min)).astype(dtype)


class dataloader():
    def __init__(self):
        self.pd_dict = {}
        self.num_classes = opt.num_classes

    def load_data(self):

        subject_IDs = get_ids()
        labels = get_subject_score(subject_IDs, score='DX_GROUP')
        num_nodes = len(subject_IDs)
        sites = get_subject_score(subject_IDs, score='SITE_ID')
        ages = get_subject_score(subject_IDs, score='AGE_AT_SCAN')
        fiqs = get_subject_score(subject_IDs, score='FIQ')
        genders = get_subject_score(subject_IDs, score='SEX')

        y_onehot = np.zeros([num_nodes, self.num_classes])
        y = np.zeros([num_nodes])

        age = np.zeros([num_nodes], dtype=np.float32)
        fiq = np.zeros([num_nodes], dtype=np.float32)
        gender = np.zeros([num_nodes], dtype=int)
        site = np.zeros([num_nodes],dtype=int)
        unique = np.unique(list(sites.values())).tolist()
        site_dic = {s: i for i, s in enumerate(sorted(set(unique)))}
        for i in range(num_nodes):
            y_onehot[i, int(labels[subject_IDs[i]]) - 1] = 1
            y[i] = int(labels[subject_IDs[i]]) - 1
            age[i] = float(ages[subject_IDs[i]])
            fiq[i] = float(fiqs[subject_IDs[i]])
            gender[i] = genders[subject_IDs[i]]
            site[i] = int(site_dic[sites[subject_IDs[i]]])

        self.y = y
        self.raw_features = get_node_feature()
        phonetic_data = np.zeros([num_nodes, 4], dtype=np.float32)
        phonetic_data[:, 0] = gender
        phonetic_data[:, 1] = age
        phonetic_data[:, 2] = fiq
        phonetic_data[:, 3] = site
        self.pd_dict['SEX'] = np.copy(phonetic_data[:, 0])
        self.pd_dict['AGE_AT_SCAN'] = np.copy(phonetic_data[:, 1])
        self.pd_dict['FIQ'] = np.copy(phonetic_data[:,2])
        self.pd_dict['SITE_ID'] = np.copy(phonetic_data[:,3])

        phonetic_score = self.pd_dict
        return self.raw_features, self.y, phonetic_data, phonetic_score

    def data_split(self, n_folds):
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=666)
        cv_splits = list(skf.split(self.raw_features, self.y))
        return cv_splits

    def get_inputs(self, nonimg, embeddings, phonetic_score):
        S = self.create_type_mask()  
        self.node_ftr = np.array(embeddings.detach().cpu().numpy())
        n = self.node_ftr.shape[0]
        num_edge = n * (1 + n) // 2 - n
        edge_index = np.zeros([2, num_edge], dtype=np.int64)
        aff_score = np.zeros(num_edge, dtype=np.float32)
        aff_adj = get_static_affinity_adj(phonetic_score)  
        flatten_ind = 0
        for i in range(n):
            for j in range(i + 1, n):
                edge_index[:, flatten_ind] = [i, j]
                aff_score[flatten_ind] = aff_adj[i][j]
                flatten_ind += 1
        assert flatten_ind == num_edge, "Error in computing edge input"
        keep_ind = np.where(aff_score > opt.beta)[0]
        edge_index = edge_index[:, keep_ind]
        total_edge_index = edge_index.copy()

        same_row = []
        same_col = []
        diff_row = []
        diff_col = []
        for i in range(edge_index.shape[1]):
            if S[edge_index[0, i], edge_index[1, i]] == 1:
                same_row.append(edge_index[0, i])
                same_col.append(edge_index[1, i])
            else:
                diff_row.append(edge_index[0, i])
                diff_col.append(edge_index[1, i])

        same_index = np.stack((same_row, same_col)).astype(np.int64)
        diff_index = np.stack((diff_row, diff_col)).astype(np.int64)

        return same_index, diff_index, total_edge_index

    def create_type_mask(self):
        subject_list = get_ids()
        num_nodes = len(subject_list)
        type_matrix = np.zeros((num_nodes, num_nodes), dtype=np.int64)

        type = get_subject_score(subject_list, score='SEX')
        for i in range(num_nodes):
            for j in range(i + 1, num_nodes):
                if type[subject_list[i]] == type[subject_list[j]]:
                    type_matrix[i, j] = 1
                    type_matrix[j, i] = 1

        type_matrix = torch.from_numpy(type_matrix)
        device = 'cuda:0'
        return type_matrix.to(device)

def get_subject_score(subject_list, score):
    scores_dict = {}
    phenotype = opt.aal_csv
    with open(phenotype, encoding='gbk') as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            if row['FILE_ID'] in subject_list:
                if score =='FIQ':
                    if row[score]=='-9999' or row[score]=='':
                        scores_dict[row['FILE_ID']] = 0
                    else:
                        scores_dict[row['FILE_ID']] = row[score]
                else:
                    scores_dict[row['FILE_ID']] = row[score]
    return scores_dict


def get_ids(num_subjects=None):
    subject_IDs = np.genfromtxt(opt.aal_txt, dtype=str)
    if num_subjects is not None:
        subject_IDs = subject_IDs[:num_subjects]
    return subject_IDs


def create_affinity_graph_from_scores(scores, pd_dict):
    num_nodes = len(pd_dict[scores[0]])
    graph = np.zeros((num_nodes, num_nodes))

    for l in scores:
        label_dict = pd_dict[l]

        if l in ['AGE_AT_SCAN', 'FIQ']:
            for k in range(num_nodes):
                for j in range(k + 1, num_nodes):
                    try:
                        val = abs(float(label_dict[k]) - float(label_dict[j]))
                        if val < 2:
                            graph[k, j] += 1
                            graph[j, k] += 1
                    except ValueError:  
                        pass

        else:
            for k in range(num_nodes):
                for j in range(k + 1, num_nodes):
                    if label_dict[k] == label_dict[j]:
                        graph[k, j] += 1
                        graph[j, k] += 1

    return graph


def get_static_affinity_adj(pd_dict):
    pd_affinity = create_affinity_graph_from_scores(['SEX', 'SITE_ID'], pd_dict)
    pd_affinity = (pd_affinity - pd_affinity.mean(axis=0)) / pd_affinity.std(axis=0)
    return pd_affinity