#!/usr/bin/env python3
# transfer_learning_carbonate.py
import os
import re
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Dict
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops, degree
from collections import defaultdict

# ============================================================
#                        CONFIG
# ============================================================
SEED = 40
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Using device: {DEVICE}")

# Use only x% of the TRAIN split for transfer learning (0 < x <= 1).
# This sampling is stratified by rock to keep the class mix balanced.
X_PERCENT = 0.05  # <-- change as you like

# ---- Carbonate data roots (adjust if needed) ----
# Materialized dataset with graph_data.pt + network_params.npz
MATERIALIZE_ROOT = "/home/qingqi/qingqi/adjoint method/GNN_adjoint_carbonate/filter_top50_e2_only/selected_dataset"
SPLITS_DIR       = os.path.join(MATERIALIZE_ROOT, "_splits")

# Split files written by your previous pipeline
TRAIN_LIST = os.path.join(SPLITS_DIR, "selected_train.txt")  # lines: "<rock> <idx>"
VAL_LIST   = os.path.join(SPLITS_DIR, "selected_val.txt")

# Two carbonate rocks
ROCKS = ["Estaillades2", "Estaillades2_RANDOM"]

# Original LBM label files to fetch K* (absolute permeability) by <rock, idx>
LBM_FILE_E2  = "/home/qingqi/qingqi/adjoint method/adjointPNM python/GNN_adjoint_carbonate/real_rock_permeability_results/permeability_values_Estaillades2.txt"
LBM_FILE_E2R = "/home/qingqi/qingqi/adjoint method/adjointPNM python/GNN_adjoint_carbonate/real_rock_permeability_results/permeability_values_Estaillades2_RANDOM.txt"

# Pretrained model to transfer from (e.g., sandstone-pretrained)
PRETRAINED_PATH = "models_LBM/best_model_transfer_learning.pth"  # change if needed

# Training knobs
LR = 1e-4
WEIGHT_DECAY = 1e-6
NUM_EPOCHS = 30
BATCH_SIZE = 4
GRAD_CLIP = 1.0
EPS_REG = 1e-3  # linear system regularization

# Output
OUTPUT_DIR = os.path.join(MATERIALIZE_ROOT, "_transfer_learning")
os.makedirs(OUTPUT_DIR, exist_ok=True)
SAVE_NPZ = os.path.join(OUTPUT_DIR, "test_results_carbonate_after_transfer.npz")
SAVE_CKPT = os.path.join(OUTPUT_DIR, "best_model_carbonate_transfer.pth")

# ============================================================
#                   HELPERS (IO / Seed)
# ============================================================
def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def parse_lbm_file(filepath: str) -> Dict[int, float]:
    """
    Parse permeability txt file in the style:
      File: sample_0045.raw, Absolute Permeability: 1.234e-12
    Returns dict: idx -> permeability (float)
    """
    out: Dict[int, float] = {}
    if not os.path.exists(filepath):
        print(f"[WARN] LBM file not found: {filepath}")
        return out
    pat_idx = re.compile(r"sample_(\d+)\.raw")
    pat_val = re.compile(r"Permeability:\s*([\d\.\+\-eE]+)|Absolute Permeability:\s*([\d\.\+\-eE]+)")
    with open(filepath, "r") as f:
        for line in f:
            m_idx = pat_idx.search(line)
            m_val = pat_val.search(line)
            if not (m_idx and m_val):
                continue
            idx = int(m_idx.group(1))
            # match has two groups depending on keyword
            val_str = m_val.group(1) if m_val.group(1) is not None else m_val.group(2)
            try:
                out[idx] = float(val_str)
            except:
                pass
    return out

def load_all_lbm() -> Dict[str, Dict[int, float]]:
    cache: Dict[str, Dict[int, float]] = {}
    cache["Estaillades2"] = parse_lbm_file(LBM_FILE_E2)
    cache["Estaillades2_RANDOM"] = parse_lbm_file(LBM_FILE_E2R)
    return cache

def read_split_list(list_path: str) -> List[Tuple[str, int]]:
    pairs: List[Tuple[str, int]] = []
    if not os.path.exists(list_path):
        print(f"[ERROR] Missing split file: {list_path}")
        return pairs
    with open(list_path, "r") as f:
        for line in f:
            t = line.strip().split()
            if len(t) != 2:
                continue
            rock, sidx = t
            if rock not in ROCKS:
                continue
            try:
                idx = int(sidx)
            except ValueError:
                continue
            pairs.append((rock, idx))
    return pairs

def folder_from_pair(rock: str, idx: int) -> str:
    return os.path.join(MATERIALIZE_ROOT, rock, f"image_{idx:04d}")

# ============================================================
#         GNN & PDE Solver + Adjoint (same style as TL)
# ============================================================
class GNNLayer(MessagePassing):
    def __init__(self, node_dims, edge_dims, output_dims):
        super().__init__(aggr='add')
        self.W_msg = nn.Linear(node_dims + edge_dims, node_dims)
        self.W_apply = nn.Linear(node_dims * 2, output_dims)

    def forward(self, x, edge_index, edge_attr):
        edge_index, edge_attr = add_self_loops(edge_index, edge_attr, fill_value="mean")
        row, col = edge_index
        deg = degree(col, x.size(0), dtype=x.dtype)
        zero_deg = (deg == 0)
        deg[zero_deg] = 1.0
        norm = deg.pow(-0.5); norm[zero_deg] = 0.0
        ew = norm[row] * norm[col]
        return self.propagate(edge_index, x=x, edge_attr=edge_attr, edge_weight=ew)

    def message(self, x_j, edge_attr, edge_weight):
        msg = torch.cat([x_j, edge_attr], dim=1)
        msg = F.relu(self.W_msg(msg))
        return edge_weight.view(-1, 1) * msg

    def update(self, aggr_out, x):
        return F.relu(self.W_apply(torch.cat([x, aggr_out], dim=1)))

class GCN(nn.Module):
    """
    Two-layer message-passing + MLP edge predictor (to match the sandstone TL model).
    """
    def __init__(self, node_feats, edge_feats, hidden1=256, hidden2=256, edge_hidden=1024):
        super().__init__()
        self.conv1 = GNNLayer(node_feats, edge_feats, hidden1)
        # self.conv2 = GNNLayer(hidden1, edge_feats, hidden2)
        self.edge_pred = nn.Sequential(
            nn.Linear(hidden1 * 2 + edge_feats, edge_hidden),
            nn.ReLU(),
            nn.Linear(edge_hidden, 1)
        )

    def forward(self, x, edge_index, edge_attr):
        x = self.conv1(x, edge_index, edge_attr)
        # x = self.conv2(x, edge_index, edge_attr)
        return x

    def predict_edge_g(self, node_emb, edge_index, edge_attr):
        p1, p2 = edge_index
        h1 = node_emb[p1]
        h2 = node_emb[p2]
        g = F.softplus(self.edge_pred(torch.cat([h1, h2, edge_attr], dim=1)).squeeze(-1))
        return g

def apply_boundary_conditions(A, b, boundary_pores, boundary_values):
    A[boundary_pores, :] = 0.0
    A[boundary_pores, boundary_pores] = 1.0
    b[boundary_pores] = boundary_values
    return A, b

def solve_network(g_current, P12, Nt, Np, inlet_pores, outlet_pores, c):
    device = g_current.device
    dtype = g_current.dtype
    p1 = P12[:, 0]; p2 = P12[:, 1]

    row_idx = torch.cat([p1, p2, p1, p2])
    col_idx = torch.cat([p1, p2, p2, p1])
    vals    = torch.cat([g_current, g_current, -g_current, -g_current])
    A = torch.sparse_coo_tensor(torch.stack([row_idx, col_idx]), vals, (Np, Np), dtype=dtype, device=device).coalesce()
    A_dense = A.to_dense()

    b = torch.zeros(Np, dtype=dtype, device=device)
    boundary = torch.cat([inlet_pores, outlet_pores])
    bvals = torch.cat([
        torch.full((len(inlet_pores),), 20.0, dtype=dtype, device=device),
        torch.full((len(outlet_pores),), 10.0, dtype=dtype, device=device)
    ])
    A_dense, b = apply_boundary_conditions(A_dense, b, boundary, bvals)
    A_dense = A_dense + EPS_REG * torch.eye(Np, dtype=dtype, device=device)

    x = torch.linalg.lstsq(A_dense, b).solution

    dp = x[p1] - x[p2]
    q = g_current * dp

    inlet_mask_p1 = (p1.unsqueeze(1) == inlet_pores).any(dim=1)
    inlet_mask_p2 = (p2.unsqueeze(1) == inlet_pores).any(dim=1)
    total_in = q[inlet_mask_p1].sum() - q[inlet_mask_p2].sum()
    K = c * total_in
    return x, K, q

def compute_adjoint_gradient(g, x, K, K_star,
                             P12, Nt, Np,
                             inlet_pores, outlet_pores, c):
    device = g.device; dtype = g.dtype
    dJ_dK = (K - K_star)
    p1 = P12[:, 0]; p2 = P12[:, 1]

    # dQ/dx accumulator
    L_Q = torch.zeros(Np, dtype=dtype, device=device)
    p1_inlet_mask = (p1.unsqueeze(1) == inlet_pores).any(dim=1)
    p2_inlet_mask = (p2.unsqueeze(1) == inlet_pores).any(dim=1)
    inl_p1 = torch.where(p1_inlet_mask)[0]
    inl_p2 = torch.where(p2_inlet_mask)[0]

    s = g[inl_p1]
    L_Q.index_add_(0, p1[inl_p1],  s)
    L_Q.index_add_(0, p2[inl_p1], -s)
    s = g[inl_p2]
    L_Q.index_add_(0, p1[inl_p2], -s)
    L_Q.index_add_(0, p2[inl_p2],  s)

    dJ_dx = c * dJ_dK * L_Q

    # Build A
    idx_diag = torch.cat([p1, p2]); val_diag = torch.cat([g, g])
    idx_off_r = torch.cat([p1, p2]); idx_off_c = torch.cat([p2, p1]); val_off = torch.cat([-g, -g])
    idx = torch.stack([torch.cat([idx_diag, idx_off_r]), torch.cat([idx_diag, idx_off_c])])
    val = torch.cat([val_diag, val_off])
    A = torch.sparse_coo_tensor(idx, val, (Np, Np), dtype=dtype, device=device).coalesce()
    A_dense = A.to_dense()

    boundary = torch.cat([inlet_pores, outlet_pores]).to(device)
    A_dense, _ = apply_boundary_conditions(A_dense, torch.zeros(Np, dtype=dtype, device=device),
                                           boundary, torch.zeros_like(boundary, dtype=dtype))
    A_T = A_dense.t() + EPS_REG * torch.eye(Np, dtype=dtype, device=device)
    lam = torch.linalg.lstsq(A_T, dJ_dx).solution

    sdp = x[p1] - x[p2]
    delta_lambda = torch.zeros(Nt, dtype=dtype, device=device)

    p1_b = (p1.unsqueeze(1) == boundary).any(dim=1)
    p2_b = (p2.unsqueeze(1) == boundary).any(dim=1)
    at_b = p1_b | p2_b; not_b = ~at_b

    m1 = p1_b & (~p2_b); delta_lambda[m1] =  lam[p2[m1]]
    m2 = p2_b & (~p1_b); delta_lambda[m2] = -lam[p1[m2]]

    inl_edge = p1_inlet_mask | p2_inlet_mask
    inlet_term = torch.zeros(Nt, dtype=dtype, device=device)
    inlet_term[inl_edge] = dJ_dK * c * sdp[inl_edge]

    dJ_dg = torch.zeros(Nt, dtype=dtype, device=device)
    dJ_dg[at_b]  =  delta_lambda[at_b] * sdp[at_b] - inlet_term[at_b]
    dJ_dg[not_b] = -delta_lambda[not_b] * sdp[not_b] + inlet_term[not_b]
    return dJ_dg

# ============================================================
#     Eval & Fine-tune (with carbonate normalization)
# ============================================================
def evaluate_test_predictions(model, test_data, device, loss_weight: float = 1.0):
    model.eval()
    total_loss = 0.0
    n = 0
    results = []
    with torch.no_grad():
        for (rock, idx, folder, K_star_val) in test_data:
            params_path = os.path.join(folder, "network_params.npz")
            graph_pt    = os.path.join(folder, "graph_data.pt")
            if not (os.path.isfile(params_path) and os.path.isfile(graph_pt)):
                continue

            params = np.load(params_path)
            P12_np = params["P12"]; Nt = int(params["Nt"]); Np = int(params["Np"])
            inlet_p = torch.tensor(params["inlet_pores"], dtype=torch.long, device=device)
            outlet_p= torch.tensor(params["outlet_pores"], dtype=torch.long, device=device)
            c       = float(params["c"])

            gdat = torch.load(graph_pt, map_location=device)
            x_in   = gdat["x"].to(device)
            e_idx  = gdat["edge_index"].to(device)
            e_attr = gdat["edge_attr"].to(device)

            node_emb = model(x_in, e_idx, e_attr)
            P12 = torch.tensor(P12_np, dtype=torch.long, device=device)
            g = model.predict_edge_g(node_emb, P12.t(), e_attr)

            _, K_pred, _ = solve_network(g, P12, Nt, Np, inlet_p, outlet_p, c)
            K_star_t = torch.tensor(K_star_val, dtype=torch.float32, device=device)
            loss_sample = 0.5 * loss_weight * (K_pred - K_star_t) ** 2
            total_loss += float(loss_sample.item())
            n += 1
            results.append((rock, idx, float(K_star_val), float(K_pred.item())))
    return (total_loss / n if n else 0.0), results

def fine_tune_store_best_test_results(
    model,
    transfer_data,
    test_data,
    device,
    lr=LR,
    weight_decay=WEIGHT_DECAY,
    num_epochs=NUM_EPOCHS,
    batch_size=BATCH_SIZE,
    grad_clip=GRAD_CLIP,
    loss_weight: float = 1.0
):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_test_loss = float('inf')
    best_results = []
    best_epoch = 0

    for epoch in range(num_epochs):
        random.shuffle(transfer_data)
        epoch_loss = 0.0
        n_samples = len(transfer_data)
        n_batches = (n_samples + batch_size - 1) // batch_size

        for b in range(n_batches):
            s = b * batch_size
            e = min((b + 1) * batch_size, n_samples)
            batch = transfer_data[s:e]
            optimizer.zero_grad()
            batch_loss = 0.0

            for (_, _, folder, K_star_val) in batch:
                params_path = os.path.join(folder, "network_params.npz")
                graph_pt    = os.path.join(folder, "graph_data.pt")
                if not (os.path.isfile(params_path) and os.path.isfile(graph_pt)):
                    continue

                params = np.load(params_path)
                P12_np = params["P12"]; Nt = int(params["Nt"]); Np = int(params["Np"])
                inlet_p = torch.tensor(params["inlet_pores"], dtype=torch.long, device=device)
                outlet_p= torch.tensor(params["outlet_pores"], dtype=torch.long, device=device)
                c       = float(params["c"])

                gdat = torch.load(graph_pt, map_location=device)
                x_in   = gdat["x"].to(device)
                e_idx  = gdat["edge_index"].to(device)
                e_attr = gdat["edge_attr"].to(device)

                node_emb = model(x_in, e_idx, e_attr)
                P12 = torch.tensor(P12_np, dtype=torch.long, device=device)
                g = model.predict_edge_g(node_emb, P12.t(), e_attr)

                x_sol, K_pred, _ = solve_network(g, P12, Nt, Np, inlet_p, outlet_p, c)

                K_star_t = torch.tensor(K_star_val, dtype=torch.float32, device=device)
                loss_sample = 0.5 * loss_weight * (K_pred - K_star_t) ** 2
                batch_loss = batch_loss + loss_sample

                dJ_dg = compute_adjoint_gradient(g, x_sol, K_pred, K_star_t,
                                                 P12, Nt, Np, inlet_p, outlet_p, c)
                # scale adjoint gradient with loss weight (w)
                dJ_dg = dJ_dg * loss_weight
                g.backward(gradient=dJ_dg)

            if isinstance(batch_loss, torch.Tensor):
                epoch_loss += float(batch_loss.item())
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        avg_train = epoch_loss / max(1, n_samples)
        print(f"[Epoch {epoch+1}/{num_epochs}] TrainStdLoss={avg_train:.6e}")

        # Evaluate (use same weighting for comparability)
        test_loss, test_preds = evaluate_test_predictions(model, test_data, device, loss_weight=loss_weight)
        print(f"                      ValStdLoss={test_loss:.6e}")

        if test_loss < best_test_loss:
            best_test_loss = test_loss
            best_results = test_preds.copy()
            best_epoch = epoch + 1
            # Save checkpoint whenever we improve
            torch.save({"epoch": best_epoch,
                        "model_state_dict": model.state_dict(),
                        "best_val_loss": best_test_loss,
                        "w": float(loss_weight),
                        "s": float(1.0 / np.sqrt(loss_weight))},  # s = 1/sqrt(w)
                       SAVE_CKPT)
            print(f"   [INFO] New best val loss={best_test_loss:.6e} at epoch {best_epoch}. Saved: {SAVE_CKPT}")

    return best_results, best_test_loss, best_epoch

# ============================================================
#                         MAIN
# ============================================================
def main():
    set_seed(SEED)

    # Load K* dicts
    lbm_cache = load_all_lbm()

    # Load split pairs
    train_pairs = read_split_list(TRAIN_LIST)
    val_pairs   = read_split_list(VAL_LIST)

    if not train_pairs:
        print("[ERROR] No training (transfer) pairs from split file.")
        return
    if not val_pairs:
        print("[WARN] No validation/test pairs found; using empty test set.")

    # Build (rock, idx, folder, K*)
    def build_samples(pairs: List[Tuple[str,int]]) -> List[Tuple[str,int,str,float]]:
        out = []
        for rock, idx in pairs:
            folder = folder_from_pair(rock, idx)
            if not os.path.isdir(folder):
                continue
            Ks = lbm_cache.get(rock, {}).get(idx, None)
            if Ks is None:
                continue
            out.append((rock, idx, folder, float(Ks)))
        return out

    transfer_data = build_samples(train_pairs)  # fine-tune on these
    test_data     = build_samples(val_pairs)    # evaluate here

    print(f"[DATA] Transfer(train)={len(transfer_data)}  Test(val)={len(test_data)}")

    # ---- Stratified (balanced) sampling by rock: keep only X_PERCENT of train ----
    if not (0.0 < X_PERCENT <= 1.0):
        raise ValueError(f"X_PERCENT must be in (0, 1], got {X_PERCENT}")

    by_rock: Dict[str, List[Tuple[str,int,str,float]]] = defaultdict(list)
    for item in transfer_data:
        rname = item[0]  # (rock, idx, folder, K*)
        by_rock[rname].append(item)

    rng = random.Random(SEED)
    subset = []
    for rname, items in by_rock.items():
        n_total_r = len(items)
        n_keep_r = max(1, int(round(X_PERCENT * n_total_r)))
        items_shuf = items.copy()
        rng.shuffle(items_shuf)
        subset.extend(items_shuf[:n_keep_r])

    transfer_data = subset
    print(f"[DATA] Stratified: using {len(transfer_data)}/{sum(len(v) for v in by_rock.values())} "
          f"({100.0*X_PERCENT:.1f}%) samples for transfer learning.")

    # ---- Carbonate normalization (median scaling) ----
    # s = median(K*) over the (possibly sub-sampled) transfer set; w = 1/s^2
    Ks_transfer = np.array([t[3] for t in transfer_data], dtype=float)
    if Ks_transfer.size == 0:
        print("[ERROR] No K* available in transfer_data after sub-sampling.")
        return
    s = float(np.median(Ks_transfer))
    s = max(s, 1e-12)
    w = 1.0 / (s * s)
    print(f"[Scale] s={s:.6e} -> w=1/s^2={w:.6e}")

    # Probe dims from the first available sample
    probe = None
    for (_, _, folder, _) in (transfer_data + test_data):
        pt = os.path.join(folder, "graph_data.pt")
        if os.path.exists(pt):
            gdat = torch.load(pt, map_location=DEVICE)
            probe = (gdat["x"], gdat["edge_attr"])
            break
    if probe is None:
        print("[ERROR] Could not find any graph_data.pt to infer feature dims.")
        return
    node_feats = probe[0].shape[1]
    edge_feats = probe[1].shape[1]
    print(f"[INFO] node_feats={node_feats}  edge_feats={edge_feats}")

    # Build model (same architecture as your sandstone TL)
    model = GCN(node_feats=node_feats, edge_feats=edge_feats,
                hidden1=256, hidden2=256, edge_hidden=1024).to(DEVICE)

    # Optionally load pretrained (sandstone) weights
    if os.path.isfile(PRETRAINED_PATH):
        print(f"[INFO] Loading pretrained weights from: {PRETRAINED_PATH}")
        ckpt = torch.load(PRETRAINED_PATH, map_location=DEVICE)
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
    else:
        print(f"[WARN] Pretrained checkpoint not found at {PRETRAINED_PATH}. Proceeding with random init.")

    # Fine-tune on carbonate train set, track best on carbonate val set
    best_results, best_loss, best_epoch = fine_tune_store_best_test_results(
        model=model,
        transfer_data=transfer_data,
        test_data=test_data,
        device=DEVICE,
        lr=LR,
        weight_decay=WEIGHT_DECAY,
        num_epochs=NUM_EPOCHS,
        batch_size=BATCH_SIZE,
        grad_clip=GRAD_CLIP,
        loss_weight=w
    )

    print(f"\n[RESULT] Best val (weighted) loss={best_loss:.6e} at epoch={best_epoch}")

    # Save NPZ of best predictions (+ s, w for traceability)
    rnames, idxs, kstars, kpreds = [], [], [], []
    for (r, i, ks, kp) in best_results:
        rnames.append(r); idxs.append(i); kstars.append(ks); kpreds.append(kp)
    np.savez(SAVE_NPZ,
             rock=np.array(rnames, dtype=object),
             idx=np.array(idxs, dtype=np.int32),
             K_star=np.array(kstars, dtype=np.float64),
             K_pred=np.array(kpreds, dtype=np.float64),
             s=np.array(s, dtype=np.float64),
             w=np.array(w, dtype=np.float64))
    print(f"[SAVED] Predictions: {SAVE_NPZ}")
    print(f"[NOTE] Saved scaling: s={s:.6e}, w={w:.6e}")

if __name__ == "__main__":
    main()
