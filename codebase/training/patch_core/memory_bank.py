import torch
from tqdm import tqdm
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.cluster import MiniBatchKMeans
import faiss
from sklearn.decomposition import PCA

def compute_internal_l2_stats(memory_bank: torch.Tensor, sample_size: int = 500):
    """
    Computes L2 distances of memory bank patches to all other memory patches.
    Returns min, mean, max per sample.

    Args:
        memory_bank: Tensor of shape [N, D]
        sample_size: How many memory patches to sample (default: 500)

    Returns:
        A dict with 'min', 'mean', 'max' lists (each of length sample_size)
    """
    N = memory_bank.shape[0]
    assert N > sample_size, "Sample size must be smaller than memory size"

    indices = np.random.choice(N, size=sample_size, replace=False)
    stats = {"min": [], "mean": [], "max": []}

    for idx in indices:
        vec = memory_bank[idx].unsqueeze(0)  # [1, D]
        others = torch.cat([memory_bank[:idx], memory_bank[idx+1:]], dim=0)  # [N-1, D]

        dists = torch.norm(others - vec, dim=1)  # L2 distances to all others
        stats["min"].append(dists.min().item())
        stats["mean"].append(dists.mean().item())
        stats["max"].append(dists.max().item())

    return stats

def compute_l2_to_memory_all_patches(test_patch_vectors: torch.Tensor, memory_bank: torch.Tensor):
    """
    Computes the minimum L2 distance from each test patch vector to the memory bank.

    Args:
        test_patch_vectors: Tensor of shape [N_test, C]  (e.g., [256, 192])
        memory_bank: Tensor of shape [N_memory, C]       (e.g., [1587200, 192])

    Returns:
        min_dists: Tensor of shape [N_test] – minimum distance per test patch
        min_idxs: Tensor of shape [N_test] – index of closest memory patch per test patch
    """
    assert test_patch_vectors.ndim == 2
    assert memory_bank.ndim == 2
    assert test_patch_vectors.shape[1] == memory_bank.shape[1], \
        f"Dim mismatch: test {test_patch_vectors.shape} vs memory {memory_bank.shape}"

    # Compute pairwise distances [N_test, N_memory]
    dists = torch.cdist(test_patch_vectors, memory_bank, p=2)  # expensive, but accurate

    # For each test patch: find min L2 distance to memory bank
    min_dists, min_idxs = dists.min(dim=1)  # [N_test]

    return min_dists, min_idxs

def plot_test_patch_in_pca_space(memory_bank_flat: torch.Tensor, test_vec: torch.Tensor, pca_model: PCA):
    """
    Projects test patch and memory bank into PCA space and visualizes them.

    Args:
        memory_bank_flat: Tensor [N, D]
        test_vec: Tensor [1, D]
        pca_model: Fitted sklearn PCA model
    """
    # Transform
    memory_proj = pca_model.transform(memory_bank_flat.cpu().numpy())
    test_proj = pca_model.transform(test_vec.cpu().numpy())

    plt.figure(figsize=(8, 6))
    plt.scatter(memory_proj[:, 0], memory_proj[:, 1], alpha=0.3, label="Memory Bank")
    plt.scatter(test_proj[:, 0], test_proj[:, 1], color='red', label="Test Patch", edgecolors='k', s=100)
    plt.xlabel("PC 1")
    plt.ylabel("PC 2")
    plt.legend()
    plt.title("Test Patch in PCA Space")
    plt.grid(True)
    plt.show()

def plot_all_test_patches_in_pca_space(memory_bank: torch.Tensor, test_patch_vectors: torch.Tensor):
    """
    Projects all test patch vectors and memory bank into PCA space and visualizes them.
    Test patches are color-coded by their L2 distance to the nearest memory patch.
    
    Args:
        memory_bank: Tensor [N, D]
        test_patch_vectors: Tensor [M, D]
    """
    # Compute distances from test patches to memory bank
    with torch.no_grad():
        dists = torch.cdist(test_patch_vectors, memory_bank, p=2)  # [M, N]
        min_dists, _ = torch.min(dists, dim=1)  # [M]

    # Convert to numpy
    test_vecs_np = test_patch_vectors.cpu().numpy()
    memory_np = memory_bank.cpu().numpy()
    distances_np = min_dists.cpu().numpy()

    # Fit PCA on memory bank
    pca = PCA(n_components=2)
    pca.fit(memory_np)

    # Project both memory and test patches
    memory_proj = pca.transform(memory_np)
    test_proj = pca.transform(test_vecs_np)

    # Normalize distances for color scale
    norm_dists = (distances_np - distances_np.min()) / (distances_np.max() - distances_np.min() + 1e-8)

    # Plot
    plt.figure(figsize=(10, 8))
    plt.scatter(memory_proj[:, 0], memory_proj[:, 1], alpha=0.2, label="Memory Bank", c='blue', s=10)
    scatter = plt.scatter(test_proj[:, 0], test_proj[:, 1], c=norm_dists, cmap="hot", s=40, edgecolors='k', linewidths=0.2)
    
    plt.xlabel("PC 1")
    plt.ylabel("PC 2")
    plt.title("Test Patches in PCA Space (colored by L2 distance)")
    plt.colorbar(scatter, label="Normalized L2 Distance to Memory Bank")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def prune_memory_bank_with_faiss_gpu(memory_bank: torch.Tensor, k: int = 10,
                                     mean_thresh: float = 3.0, max_thresh: float = 6.0,
                                     gpu_id: int = 0):
    """
    Prune memory bank entries using FAISS on GPU to detect outliers based on k-NN distances.

    Args:
        memory_bank (Tensor): [N, D] tensor of patch feature vectors (float32).
        k (int): Number of nearest neighbors to consider (excluding self).
        mean_thresh (float): Threshold for mean distance to k neighbors.
        max_thresh (float): Threshold for max distance to k neighbors.
        gpu_id (int): GPU device index for FAISS.

    Returns:
        pruned_bank (Tensor): Filtered memory bank.
        keep_mask (np.ndarray): Boolean array indicating kept entries.
        stats (dict): Diagnostic stats with mean/max distances.
    """
    assert memory_bank.ndim == 2, "Memory bank must be shape [N, D]"
    memory_np = memory_bank.detach().cpu().numpy().astype("float32")
    n, d = memory_np.shape

    print(f"🚀 Initializing FAISS on GPU {gpu_id} for {n} vectors of dim {d}...")

    # Set up GPU FAISS index
    res = faiss.StandardGpuResources()
    index_cpu = faiss.IndexFlatL2(d)
    index_gpu = faiss.index_cpu_to_gpu(res, gpu_id, index_cpu)

    # Add memory bank
    index_gpu.add(memory_np)

    print("🔎 Performing k-NN search...")
    D, _ = index_gpu.search(memory_np, k + 1)  # include self match at distance 0
    D = D[:, 1:]  # remove self

    mean_dists = D.mean(axis=1)
    max_dists = D.max(axis=1)

    keep_mask = (mean_dists < mean_thresh) & (max_dists < max_thresh)
    pruned_bank = memory_bank[keep_mask]

    stats = {
        "mean_dists": mean_dists,
        "max_dists": max_dists,
        "keep_mask": keep_mask,
        "num_kept": int(keep_mask.sum()),
        "num_total": len(keep_mask)
    }

    print(f"✅ GPU Prune Complete: kept {stats['num_kept']} / {stats['num_total']} "
          f"({100 * stats['num_kept'] / stats['num_total']:.2f}%)")

    return pruned_bank, keep_mask, stats

def prune_memory_bank_with_faiss(memory_bank: torch.Tensor, k: int = 10,
                                 mean_thresh: float = 3.0, max_thresh: float = 6.0):
    """
    Prune memory bank entries that are outliers based on their distances to k nearest neighbors.

    Args:
        memory_bank (Tensor): [N, D] memory bank (already flattened, no anomalies).
        k (int): Number of neighbors to use for distance estimation (default: 10).
        mean_thresh (float): Maximum allowed mean L2 distance to k-NNs.
        max_thresh (float): Maximum allowed max L2 distance to k-NNs.

    Returns:
        pruned_bank (Tensor): Subset of memory bank without outliers.
        keep_mask (np.ndarray): Boolean array of which entries were kept.
        stats (dict): {'mean_dists': [...], 'max_dists': [...]}
    """
    assert memory_bank.ndim == 2, "Expected memory bank shape [N, D]"
    memory_np = memory_bank.detach().cpu().numpy().astype("float32")
    
    print(f"🔍 Building FAISS index for {memory_np.shape[0]} vectors of dim {memory_np.shape[1]}...")
    index = faiss.IndexFlatL2(memory_np.shape[1])
    index.add(memory_np)
    
    print("🔎 Running k-NN search...")
    D, _ = index.search(memory_np, k + 1)  # [N, k+1], includes self with 0 distance
    D = D[:, 1:]  # remove self match
    
    mean_dists = D.mean(axis=1)
    max_dists = D.max(axis=1)

    # Define outlier mask
    keep_mask = (mean_dists < mean_thresh) & (max_dists < max_thresh)
    pruned_bank = memory_bank[keep_mask]

    stats = {
        "mean_dists": mean_dists,
        "max_dists": max_dists,
        "keep_mask": keep_mask,
        "num_kept": int(keep_mask.sum()),
        "num_total": len(keep_mask)
    }

    print(f"✅ Pruned memory bank: kept {stats['num_kept']} / {stats['num_total']} vectors "
          f"({100 * stats['num_kept'] / stats['num_total']:.2f}%)")

    return pruned_bank, keep_mask, stats

def elbow_method_minibatch(memory_bank, max_k=10, num_points=10000):
    """
    Applies MiniBatchKMeans for k=1 to max_k and plots the elbow curve.
    
    Args:
        memory_bank (torch.Tensor): The memory bank tensor [N, C]
        max_k (int): Max number of clusters to try
        num_points (int): Number of patch vectors to sample (for speed)
    """
    # Step 1: Subsample
    data = memory_bank.cpu().numpy()
    if num_points < data.shape[0]:
        indices = np.random.choice(data.shape[0], size=num_points, replace=False)
        data = data[indices]

    # Step 2: Compute inertia for different k
    inertias = []
    for k in range(1, max_k + 1):
        kmeans = MiniBatchKMeans(n_clusters=k, batch_size=1000, n_init=10, random_state=42)
        kmeans.fit(data)
        inertias.append(kmeans.inertia_)

    # Step 3: Plot
    plt.figure(figsize=(6, 4))
    plt.plot(range(1, max_k + 1), inertias, marker='o')
    plt.xlabel("Number of Clusters (k)")
    plt.ylabel("Inertia (Within-Cluster SSE)")
    plt.title("Elbow Method using MiniBatchKMeans")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def visualize_cluster_memory_bank(memory_bank: torch.Tensor, num_clusters: int = 3, num_points: int = 3000):
    data = memory_bank.cpu().numpy()

    # Subsample
    if num_points < data.shape[0]:
        indices = np.random.choice(data.shape[0], size=num_points, replace=False)
        data = data[indices]

    # KMeans
    kmeans = KMeans(n_clusters=num_clusters, n_init=10, random_state=42)
    cluster_labels = kmeans.fit_predict(data)

    # PCA for visualization
    pca = PCA(n_components=2)
    reduced = pca.fit_transform(data)

    # Plot
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(reduced[:, 0], reduced[:, 1], c=cluster_labels, cmap='tab10', s=5, alpha=0.7)
    plt.title(f"KMeans Clustering (k={num_clusters}) on Memory Bank (PCA-reduced)")
    plt.xlabel("PC 1")
    plt.ylabel("PC 2")
    plt.grid(True)
    plt.legend(*scatter.legend_elements(), title="Cluster")
    plt.tight_layout()
    plt.show()

def extract_memory_bank(feature_extractor, dataloader, device="cuda"):
    memory_bank = []

    feature_extractor.to(device)
    feature_extractor.eval()

    with torch.no_grad():
        for images in tqdm(dataloader, desc="Extracting memory bank"):
            images = images.to(device)
            
            # 1. Forward pass → get intermediate feature map
            features = feature_extractor(images)  # [B, C, H, W]

            # 2. Reshape to [B * H * W, C]
            _, C, _, _ = features.shape
            unfolded = features.permute(0, 2, 3, 1).reshape(-1, C)  # [B, H, W, C] → [B*H*W, C]

            # 3. Accumulate
            memory_bank.append(unfolded.cpu())

    # 4. Concatenate all patches
    memory_bank = torch.cat(memory_bank, dim=0)  # [num_total_patches, C]
    
    return memory_bank

def save_memory_bank(memory_bank: torch.Tensor, path: str = "./memory_bank/memory_bank.pt"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(memory_bank, path)
    print(f"✅ Saved memory bank to: {path}")