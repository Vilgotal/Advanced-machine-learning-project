
import random
import networkx as nx
import torch
from torch_geometric.data import Data, Dataset
def generate_watts_strogatz(n_nodes, with_label=False):
    """
    Watts-Strogatz small-world graph.
    - k: number of nearest neighbours to connect (even integer)
    - p: rewiring probability in [0, 1]
    """
    k = random.choice([4, 6, 8])
    p = random.uniform(0.0, 1.0)
    G = nx.watts_strogatz_graph(n=n_nodes, k=k, p=p)

    if with_label == True:
        return G, p, k
    else:
        return G


def generate_barabasi_albert(n_nodes, with_label=False):
    """
    Barabási-Albert scale-free graph.
    - m: number of edges to attach from a new node to existing nodes
    """
    m = random.randint(1, 5)
    G = nx.barabasi_albert_graph(n=n_nodes, m=m)

    if with_label == True:
        return G, m
    else:
        return G


def generate_random_regular(n_nodes, with_label=False):
    """
    Random regular graph where every node has degree d.
    Requires d * n_nodes to be even.
    """
    d = random.randint(2, min(10, n_nodes - 1))
    if (d * n_nodes) % 2 != 0:
        d = d + 1 if d + 1 < n_nodes else d - 1

    G = nx.random_regular_graph(d=d, n=n_nodes)

    if with_label == True:
        return G, d
    else:
        return G
    
class WattsStrogatzDataset(Dataset):
    """
    Each item is a Watts-Strogatz small-world graph with randomly sampled
    parameters (k, p). The label `y` is the rewiring probability p in [0, 1].
    """
    def __init__(self, dataset_size, n_nodes):
        self.dataset_size = dataset_size
        self.n_nodes = n_nodes

    def __len__(self):
        return self.dataset_size

    def __getitem__(self, idx):

        G, p, k = generate_watts_strogatz(self.n_nodes, with_label=True)

        # get the adjacency matrix from the nx graph
        A = nx.adjacency_matrix(G).todense()
        A = torch.from_numpy(A) * 1.0

        # get the edge indices from the adjacency matrix
        edge_index = A.nonzero(as_tuple=False).T

        # Create the graph data object
        graph = Data(
            edge_index=edge_index, 
            y=[p],
        )

        return graph

ws_dataset = WattsStrogatzDataset(
    dataset_size=200,
    n_nodes=100,
)
