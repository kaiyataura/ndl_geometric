# molecule dataset 
import scipy.io
import numpy as np
import os
import sys

from needle.autograd import Tensor, Device, cpu
from needle.data.data_basic import Dataset
from ndl_geometric.data import *
import needle as ndl

NUMBERS_TO_EMBEDDINGIDX = {1:0, 6:1, 7:2, 8:3, 16:4} # hydrogen, carbon, nitrogen, oxygen, sulfur
MAP = np.vectorize(NUMBERS_TO_EMBEDDINGIDX.get)

def get_edge_index(coords, cutoff=6.0, k=20):
    N = coords.shape[0]
    k = min(k, N) # can have at most N edges
    distances = coords[:, None, :] - coords[None, :, :]
    distances = np.linalg.norm(distances, axis=-1)
    np.fill_diagonal(distances, np.inf)
    mask = distances <= cutoff
    distances_masked = np.where(mask, distances, np.inf)
    nbr_order = np.argsort(distances_masked, axis=1)
    nbr_order = nbr_order[:, :k]
    d = np.take_along_axis(distances_masked, nbr_order, axis=1)
    valid = np.isfinite(d)
    row_idx = np.repeat(np.arange(N), k)
    col_idx = nbr_order.reshape(-1)
    valid_mask = valid.reshape(-1)
    row_idx = row_idx[valid_mask]
    col_idx = col_idx[valid_mask]
    edges = np.unique(np.concatenate([np.stack([row_idx, col_idx], axis=1), np.stack([col_idx, row_idx], axis=1), np.stack([np.arange(N), np.arange(N)], axis=1)]), axis=0)
    # a little cursed but basically when you have a bunch of valid edges and a very low k, the above code will not generate functionally
    # undirected graphs, because the sort might not include symmetric indices purely by the fact that indices may be large
    # Given this, this just mirrors all kept indices and keeps unique ones.
    edges = np.transpose(edges)
    return edges

class QM7Dataset(Dataset):
    def __init__(self, qm7_file_path, splits, normalize=True):
        # splits is a list of indices in [0,4]
        self.data = scipy.io.loadmat(qm7_file_path)
        self.normalize = normalize

        self.train_indices = []
        for index in splits:
            self.train_indices.extend(self.data["P"][index])
        self.train_indices.sort()

        self.mean = 0.0
        self.std = 1.0
        if self.normalize:
            self.mean = np.mean(self.data["T"][0][np.array(self.train_indices)])
            self.std = np.std(self.data["T"][0][np.array(self.train_indices)])
            print(f"normalizing enabled (normalizes label distribution to mean 0, std 1).")
            print(f"original mean: {self.mean}, original standard deviation: {self.std}")
        else:
            print(f"no normalization")
    
    def __len__(self):
        return len(self.train_indices)

    def __getitem__(self, index):
        # convert index given index into a data object
        i = self.train_indices[index]
        X = self.data["X"][i]
        R = self.data["R"][i]
        Z = self.data["Z"][i]
        T = self.data["T"][0][i]
        non_buffer_indices = np.where(Z != 0)[0]
        X = X[non_buffer_indices][:, non_buffer_indices]
        R = R[non_buffer_indices]
        Z = Z[non_buffer_indices]
        Z = MAP(Z)
        edge_index = get_edge_index(R, cutoff=3.0, k=4)
        degree = np.bincount(edge_index[0, :])
        degree = degree ** -0.5
        degree[degree == float('inf')] = 0 # code should never do anything because self loops are added
        # make node level attributes (numbers)
        node_attrs = {"numbers": Tensor(Z, device=ndl.cpu()), "degree": Tensor(degree, device=ndl.cpu())}
        # make edge level attributes (the weird X matrix)
        edge_attrs = {"coulomb": Tensor(X[edge_index[0, :], edge_index[1, :]], device=ndl.cpu())}
        # no graph level features except for T, which is already put in y
        return Data(x=Tensor(R, device=ndl.cpu()), y=(Tensor(T, device=ndl.cpu()) - self.mean)/self.std, edge_index=Tensor(edge_index, device=ndl.cpu()), node_attrs=node_attrs, edge_attrs=edge_attrs)

class Dataloader:
    def __init__(self, dataset, batch_size, shuffle=True, collate_fn=None):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.collate_fn = collate_fn
        self.num_samples = len(self.dataset)
    
    def __iter__(self):
        indices = np.arange(self.num_samples)
        if self.shuffle:
            np.random.shuffle(indices)
        
        for start_idx in range(0, self.num_samples, self.batch_size):
            end_idx = min(start_idx + self.batch_size, self.num_samples) # to deal with uneven batch sizes
            batch_indices = indices[start_idx:end_idx]
            batch = [self.dataset[i] for i in batch_indices]
            if collate_fn is not None: batch = collate_fn(batch)
            yield batch
    
    def __len__(self):
        return (self.num_samples + self.batch_size - 1) // self.batch_size # ceiling dvide thanks claude!

def collate_fn(L):
    return Batch.from_data_list(L)
