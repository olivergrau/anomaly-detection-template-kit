import torch
import faiss
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
from typing import List, Tuple
from torch.utils.data import DataLoader
import os
import joblib
import math

def coreset_greedy_faiss_optimized(
    X: np.ndarray,
    sampling_ratio: float = 0.1,
    use_gpu: bool = False,
    batch_size: int = 100_000,
    seed: int = 42
) -> np.ndarray:
    """
    Greedy farthest‑first coreset with FAISS, updating distances in batches.

    Args:
      X             : [N, D] float32 feature matrix
      sampling_ratio: fraction to sample (e.g. 0.1 for 10%)
      use_gpu       : if True, run the IndexFlatL2 on GPU
      batch_size    : rows per chunk when querying X
      seed          : RNG seed for reproducibility

    Returns:
      np.ndarray of length K = int(N * sampling_ratio) with indices of chosen points
    """
    np.random.seed(seed)
    N, D = X.shape
    K = int(N * sampling_ratio)
    
    # 1) build an initially-empty FAISS index for selected centers
    if use_gpu:
        res = faiss.StandardGpuResources()
        index = faiss.index_cpu_to_gpu(res, 0, faiss.IndexFlatL2(D))
    else:
        index = faiss.IndexFlatL2(D)

    # 2) pick first center at random
    first = np.random.randint(0, N)
    selected = [first]
    index.add(X[first:first+1])  # add the 1×D vector

    # 3) initialize distance array by one pass over X in batches
    distances = np.empty(N, dtype=np.float32)
    for i in range(0, N, batch_size):
        end = min(N, i + batch_size)
        D_chunk, _ = index.search(X[i:end], 1)   # (batch_size, 1)
        distances[i:end] = D_chunk.ravel()

    # 4) greedy loop
    for _ in tqdm(range(1, K), desc="Phase 1: FAISS greedy"):
        # pick farthest
        next_idx = int(distances.argmax())
        selected.append(next_idx)
        # add new center
        index.add(X[next_idx:next_idx+1])

        # batch‑update distances
        for i in range(0, N, batch_size):
            end = min(N, i + batch_size)
            D_chunk, _ = index.search(X[i:end], 1)
            distances[i:end] = np.minimum(distances[i:end], D_chunk.ravel())

    return np.array(selected, dtype=np.int64)


def coreset_streaming(
    X: np.ndarray,
    sampling_ratio: float = 0.1,
    coreset_fn=coreset_greedy_faiss_optimized,
    chunk_size: int = 100_000,
    **coreset_kwargs
) -> np.ndarray:
    """
    Two‑phase streaming greedy coreset:
      1) Split X into chunks of ≤chunk_size rows
      2) Run `coreset_fn` on each chunk to pick ~K/C points
      3) Merge those intermediate points and run `coreset_fn` again to pick exactly K

    Args:
      X             : [N, D] float32 feature matrix
      sampling_ratio: overall fraction to sample
      coreset_fn    : function(X_sub, sampling_ratio, **kwargs) -> indices in X_sub
      chunk_size    : max rows per chunk
      **coreset_kwargs: passed to coreset_fn (e.g. use_gpu, batch_size, seed)

    Returns:
      np.ndarray of length K with selected indices in the original X
    """
    N, _ = X.shape
    K = int(N * sampling_ratio)

    # split into roughly N/chunk_size chunks
    idxs = np.arange(N)
    num_chunks = math.ceil(N / chunk_size)
    chunks = np.array_split(idxs, num_chunks)

    # Phase 1: local coresets
    interim_idxs = []
    for c in chunks:
        Xc = X[c]
        # want ~K/num_chunks points from this chunk
        local_K = math.ceil(K / num_chunks)
        local_ratio = local_K / Xc.shape[0]
        sel_local = coreset_fn(Xc, sampling_ratio=local_ratio, **coreset_kwargs)
        # map back to original indices
        interim_idxs.append(c[sel_local])

    interim_idxs = np.concatenate(interim_idxs)

    # Phase 2: final coreset to reduce interim_idxs → exactly K
    final_ratio = K / interim_idxs.shape[0]
    sel_final = coreset_fn(X[interim_idxs], sampling_ratio=final_ratio, **coreset_kwargs)
    return interim_idxs[sel_final]


def compute_anomaly_scores_pca_faiss(
    feature_extractor: torch.nn.Module,
    pca_model_path: str,
    memory_pca: np.ndarray,
    test_loader: DataLoader,
    device: str = "cuda",
    k: int = 3,
    brute_force: bool = False
) -> Tuple[List[float], List[int]]:
    """
    Computes image-level anomaly scores using FAISS over PCA+whitened features.

    Args:
        feature_extractor (nn.Module): Feature extractor (e.g., ResNet)
        pca_model_path (str): Path to saved PCA model (joblib file)
        memory_pca (np.ndarray): PCA-transformed memory bank [N, D]
        test_loader (DataLoader): DataLoader for the test set
        device (str): Device string (e.g. 'cuda' or 'cpu')
        k (int): Number of nearest neighbors for score computation
        brute_force (bool): If True, uses exact L2 search; else HNSW

    Returns:
        scores (List[float]): Max L2 distances per image
        labels (List[int]): Ground truth labels (0=normal, 1=anomaly)
    """
    # Load PCA model
    pca = joblib.load(pca_model_path)

    # Prepare FAISS index
    d = memory_pca.shape[1]
    memory_pca = memory_pca.astype("float32")

    if brute_force:
        index = faiss.IndexFlatL2(d)
    else:
        print("Using HNSW index for faster search...")
        index = faiss.IndexHNSWFlat(d, 32)
        index.hnsw.efSearch = 256

    # Move FAISS index to GPU if requested
    if device == "cuda":
        print("Moving FAISS index to GPU...")
        res = faiss.StandardGpuResources()
        index = faiss.index_cpu_to_gpu(res, 0, index)

    index.add(memory_pca)

    print(f"FAISS index built with {index.ntotal} vectors.")
    print("Index type:", index.__class__.__name__)
    print("Index size:", index.ntotal)
    print("Index dimension:", index.d)

    # Set up model
    feature_extractor.eval().to(device)
    scores = []
    gt_labels = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Inference (PCA+FAISS)"):
            images, _, labels, *_ = batch
            images = images.to(device)

            # Step 1: Extract feature map
            fmap = feature_extractor(images)  # shape: [B, C, H, W]
            B, C, H, W = fmap.shape

            # Step 2: Flatten per-patch descriptors
            patch_vecs = fmap.permute(0, 2, 3, 1).reshape(-1, C).cpu().numpy()

            # Step 3: Apply PCA + whitening
            patch_vecs_pca = pca.transform(patch_vecs.astype("float32"))  # [B·H·W, D]

            # Step 4: Nearest neighbor search
            Dists, _ = index.search(patch_vecs_pca, k=k)  # [B·H·W, k]
            patch_scores = Dists[:, 0].reshape(B, -1)     # [B, H·W]

            # Step 5: Aggregate score per image
            image_scores = patch_scores.max(axis=1)       # [B]

            scores.extend(image_scores.tolist())
            gt_labels.extend(labels.cpu().tolist())

    return scores, gt_labels

def coreset_greedy_torch(X: np.ndarray,
                         sampling_ratio: float = 0.1,
                         batch_size: int = 100_000,
                         device: str = "cuda",
                         seed: int = 42) -> np.ndarray:
    """
    Greedy Coreset fully on GPU with PyTorch:
      - stores X as a single torch.Tensor on GPU
      - updates distances in chunks via torch.norm

    Args:
      X            : [N, D] float32 feature matrix (NumPy)
      sampling_ratio: fraction to sample
      batch_size   : number of rows to process per chunk
      device       : "cuda" or "cpu"
      seed         : RNG seed for reproducibility

    Returns:
      np.ndarray of selected indices (int64)
    """
    torch.manual_seed(seed)
    N, D = X.shape
    K = int(N * sampling_ratio)

    # 1) move data to GPU once
    X_gpu = torch.from_numpy(X).to(device)

    # 2) pick first center
    first = torch.randint(0, N, (1,), device=device).item()
    selected = [first]

    # 3) initialize distances = +∞
    distances = torch.full((N,), float("inf"), device=device)

    # 4) update distances to the first center in chunks
    center = X_gpu[first:first+1]  # shape (1, D)
    for i in range(0, N, batch_size):
        end = min(N, i + batch_size)
        chunk = X_gpu[i:end]                   # (batch, D)
        d = torch.norm(chunk - center, dim=1) # (batch,)
        distances[i:end] = torch.minimum(distances[i:end], d)

    # 5) greedy farthest‐first loop
    for _ in tqdm(range(1, K), desc="CoreSet (Torch batch)"):
        idx_next = int(distances.argmax().item())
        selected.append(idx_next)
        center = X_gpu[idx_next:idx_next+1]
        for i in range(0, N, batch_size):
            end = min(N, i + batch_size)
            chunk = X_gpu[i:end]
            d = torch.norm(chunk - center, dim=1)
            distances[i:end] = torch.minimum(distances[i:end], d)

    return np.array(selected, dtype=np.int64)


def coreset_greedy_faiss_somewhat_optimized(X: np.ndarray,
                                   sampling_ratio: float = 0.1,
                                   use_gpu: bool = False,
                                   batch_size: int = 100000,
                                   seed: int = 42) -> np.ndarray:
    """
    Greedy Coreset via FAISS, but:
      - keeps one growing index of all selected centers
      - updates distances in batches to limit GPUmemory

    Args:
      X            : [N, D] float32 feature matrix
      sampling_ratio: fraction to sample (e.g. 0.1)
      use_gpu      : if True, use faiss.index_cpu_to_gpu
      batch_size   : rows per chunk when doing X[i:i+batch_size]
      seed         : RNG seed for reproducibility

    Returns:
      np.ndarray of length K = int(N * sampling_ratio) with selected indices
    """
    np.random.seed(seed)
    N, D = X.shape
    K = int(N * sampling_ratio)

    # 1) build empty FAISS index for the selected‐centers so far
    if use_gpu:
        res = faiss.StandardGpuResources()
        index = faiss.index_cpu_to_gpu(res, 0, faiss.IndexFlatL2(D))
    else:
        index = faiss.IndexFlatL2(D)

    # 2) pick first center at random
    first = np.random.randint(0, N)
    selected = [first]
    index.add(X[first:first+1])      # add the 1×D vector

    # 3) initialize distance array by searching in one batch pass
    #    distances[i] = ‖X[i] – nearest_selected_center‖₂
    distances = np.empty(N, dtype=np.float32)
    for i in range(0, N, batch_size):
        end = min(N, i + batch_size)
        # search returns (Dists, Idxs), we only need Dists
        D_chunk, _ = index.search(X[i:end], 1)
        distances[i:end] = D_chunk.ravel()

    # 4) greedy loop
    for _ in tqdm(range(1, K), desc="CoreSet (FAISS batch)"):
        next_idx = int(np.argmax(distances))
        selected.append(next_idx)
        # add the new center to the same index (grows by 1 row)
        index.add(X[next_idx:next_idx+1])

        # batch‐update only the changed distances
        for i in range(0, N, batch_size):
            end = min(N, i + batch_size)
            D_chunk, _ = index.search(X[i:end], 1)
            # elementwise minimum keeps the closest so far
            distances[i:end] = np.minimum(distances[i:end], D_chunk.ravel())

    return np.array(selected, dtype=np.int64)


def coreset_greedy_faiss(X: np.ndarray, sampling_ratio: float = 0.1, use_gpu: bool = False) -> np.ndarray:
    """
    Fast CoreSet selection using FAISS for nearest neighbor distance updates.

    Args:
        X (np.ndarray): Feature matrix [N, D] in float32
        sampling_ratio (float): Fraction to retain (0.1 = 10%)
        use_gpu (bool): Whether to use GPU FAISS

    Returns:
        np.ndarray: Indices of selected points
    """
    N, D = X.shape
    K = int(N * sampling_ratio)

    # Initialize FAISS index
    if use_gpu:
        res = faiss.StandardGpuResources()
        index = faiss.index_cpu_to_gpu(res, 0, faiss.IndexFlatL2(D))
    else:
        index = faiss.IndexFlatL2(D)

    # Start with a random point
    selected = [np.random.randint(0, N)]
    selected_vecs = X[selected]

    # Initialize distance array (squared L2)
    distances = np.linalg.norm(X - selected_vecs[0], axis=1)

    for _ in tqdm(range(1, K), desc="CoreSet (FAISS k-Center)"):
        # Select the farthest point from current selection
        next_idx = np.argmax(distances)
        selected.append(next_idx)

        # Update distance array
        next_vec = X[next_idx:next_idx+1]
        index.reset()
        index.add(next_vec)

        D_new, _ = index.search(X, 1)  # [N, 1]
        distances = np.minimum(distances, D_new.flatten())

    return np.array(selected)

def save_scores(scores, labels, path="./artifacts/PatchCore/results/anomaly_scores_resnet34_12_hist_eq.npz"):
    np_scores = np.array(scores)
    np_labels = np.array(labels)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, scores=np_scores, labels=np_labels)
    print(f"✅ Saved anomaly scores to: {path}")

def compute_min_dists_faiss(test_features: torch.Tensor, faiss_index: faiss.Index, k=1) -> torch.Tensor:
    """
    Uses FAISS to compute nearest-neighbor distances on GPU.

    Args:
        test_features (Tensor): [M, C] test patch vectors
        faiss_index (faiss.Index): GPU-backed FAISS index
        k (int): number of nearest neighbors

    Returns:
        Tensor: [M] L2 distances to closest memory vector
    """
    x = test_features.cpu().numpy().astype('float32')
    x = np.ascontiguousarray(x)  # ✅ ensures memory layout is C-contiguous
    D, _ = faiss_index.search(x, k)
    
    return torch.from_numpy(D[:, 0])


def compute_anomaly_scores_faiss(
        feature_extractor: torch.nn.Module,
        faiss_index: faiss.Index,
        test_loader: DataLoader,
        device: str = "cuda"
) -> Tuple[List[float], List[int]]:
    """
    Computes image-level anomaly scores using FAISS on GPU (ResNet-compatible).

    Args:
        feature_extractor (nn.Module): Feature extractor (e.g., ResNet34 up to layer2)
        faiss_index (faiss.Index): GPU FAISS index built from memory bank features
        test_loader (DataLoader): DataLoader for the test set
        device (str): Device string (e.g., 'cuda' or 'cpu')

    Returns:
        scores (List[float]): Aggregated anomaly scores per image (e.g., max L2 distance)
        gt_labels (List[int]): Ground truth labels (0 = normal, 1 = anomaly)
    """
    feature_extractor.eval().to(device)
    scores = []
    gt_labels = []
    all_heatmaps = []
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="FAISS Inference"):
            images, _, labels, _, _ = batch
            images = images.to(device)

            # Step 1: Get spatial feature map [B, C, H, W]
            feature_maps = feature_extractor(images)

            # Step 2: Reshape into patch-wise feature vectors [B·H·W, C]
            B, C, H, W = feature_maps.shape
            patch_vecs = feature_maps.permute(0, 2, 3, 1).reshape(-1, C)  # [B·H·W, C]

            # Step 3: FAISS lookup
            patch_dists = compute_min_dists_faiss(patch_vecs, faiss_index, k=3)  # [B·H·W]
            patch_dists = patch_dists.view(B, H * W)  # Optionally: .view(B, H, W) for heatmaps

            # Step 4: Aggregate per image (e.g., max distance)
            image_scores = patch_dists.max(dim=1).values  # or .mean()
            #image_scores = patch_dists.mean(dim=1)

            scores.extend(image_scores.cpu().numpy())
            gt_labels.extend(labels.cpu().numpy())

            # Store patch_dists for later visualization
            all_heatmaps.extend(patch_dists.cpu().split(1, dim=0))  # One heatmap per image

    return scores, gt_labels, all_heatmaps

def build_faiss_index(memory_bank_path: str, move_to_gpu: bool, gpu_id: int = 0, use_brute_force=False) -> faiss.Index:
    """
    Loads the memory bank and builds a GPU-accelerated FAISS index for L2 search.

    Args:
        memory_bank_path (str): Path to the .pt file containing [N, C] memory bank
        gpu_id (int): GPU device index (default: 0)

    Returns:
        faiss.Index: FAISS index on GPU
    """
    memory_bank = torch.load(memory_bank_path, weights_only=True).cpu()  # [N, C]
    memory_np = memory_bank.numpy().astype('float32')
    
    print(f"Memory bank loaded with shape: {memory_np.shape} and dtype: {memory_np.dtype}")
    
    print("Creating FAISS index on cpu...")
    
    # CPU index
    if use_brute_force:
        index_flat = faiss.IndexFlatL2(memory_np.shape[1]) # this is too slow
    else:
        # Use HNSW for faster search
        index_flat = faiss.IndexHNSWFlat(memory_np.shape[1], 32)  # 512D vectors, M=32 = neighbor connections
        index_flat.hnsw.efSearch = 256
    
    index_flat.add(memory_np)
    
    print("Created CPU index with {} vectors.".format(index_flat.ntotal))
    
    if not move_to_gpu: # if we don't want to move to GPU, return the index
        return index_flat
    
    print("Moving index to GPU...")
    
    # Move to GPU
    res = faiss.StandardGpuResources()
    gpu_index = faiss.index_cpu_to_gpu(res, gpu_id, index_flat)
    
    print("Moved index to GPU {}.".format(gpu_id))
    
    return gpu_index