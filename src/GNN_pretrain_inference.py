import numpy as np
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import random
import re

from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops, degree

################################################
#             HELPERS & CLASSES               #
################################################

def set_seed(seed=44):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def apply_boundary_conditions(A, b, boundary_pores, boundary_values):
    A[boundary_pores, :] = 0.0
    A[boundary_pores, boundary_pores] = 1.0
    b[boundary_pores] = boundary_values
    return A, b


def solve_network(g_current, P12, Nt, Np, inlet_pores, outlet_pores, c):
    device = g_current.device
    dtype = g_current.dtype
    p1 = P12[:, 0]
    p2 = P12[:, 1]

    row_indices = torch.cat([p1, p2, p1, p2])
    col_indices = torch.cat([p1, p2, p2, p1])
    values = torch.cat([g_current, g_current, -g_current, -g_current])
    indices = torch.stack([row_indices, col_indices])
    A = torch.sparse_coo_tensor(indices, values, (Np, Np), dtype=dtype, device=device).coalesce()
    A_dense = A.to_dense()

    b = torch.zeros(Np, dtype=dtype, device=device)
    boundary_pores = torch.cat([inlet_pores, outlet_pores])
    boundary_values = torch.cat([
        torch.full((len(inlet_pores),), 20.0, dtype=dtype, device=device),
        torch.full((len(outlet_pores),), 10.0, dtype=dtype, device=device)
    ])
    A_dense, b = apply_boundary_conditions(A_dense, b, boundary_pores, boundary_values)

    eps = 1e-6
    A_dense = A_dense + eps * torch.eye(Np, dtype=dtype, device=device)

    lstsq_result = torch.linalg.lstsq(A_dense, b)
    x = lstsq_result.solution
    if torch.isnan(x).any():
        raise ValueError("NaN detected in x")

    delta_p_throats = x[p1] - x[p2]
    flow_rates = g_current * delta_p_throats
    if torch.isnan(flow_rates).any():
        raise ValueError("NaN detected in flow_rates")

    inlet_throats_mask_p1 = (p1.unsqueeze(1) == inlet_pores).any(dim=1)
    inlet_throats_mask_p2 = (p2.unsqueeze(1) == inlet_pores).any(dim=1)
    flow_out = flow_rates[inlet_throats_mask_p1]
    flow_in  = flow_rates[inlet_throats_mask_p2]
    total_inflow = flow_out.sum() - flow_in.sum()

    K = c * total_inflow
    if torch.isnan(K).any():
        raise ValueError("NaN detected in K")

    return x, K, flow_rates


class GNNLayer(MessagePassing):
    def __init__(self, node_dims, edge_dims, output_dims):
        super(GNNLayer, self).__init__(aggr='add')
        self.W_msg = nn.Linear(node_dims + edge_dims, node_dims)
        self.W_apply = nn.Linear(node_dims * 2, output_dims)

    def forward(self, x, edge_index, edge_attr):
        edge_index, edge_attr = add_self_loops(edge_index, edge_attr, fill_value="mean")
        row, col = edge_index
        deg = degree(col, x.size(0), dtype=x.dtype)
        zero_deg_nodes = (deg == 0)
        deg[zero_deg_nodes] = 1.0
        norm = deg.pow(-0.5)
        norm[zero_deg_nodes] = 0.0
        edge_weight = norm[row] * norm[col]
        out = self.propagate(edge_index, x=x, edge_attr=edge_attr, edge_weight=edge_weight)
        return out

    def message(self, x_j, edge_attr, edge_weight):
        msg = torch.cat([x_j, edge_attr], dim=1)
        msg = F.relu(self.W_msg(msg))
        return edge_weight.view(-1, 1) * msg

    def update(self, aggr_out, x):
        aggr_out = torch.cat([x, aggr_out], dim=1)
        aggr_out = F.relu(self.W_apply(aggr_out))
        return aggr_out


class GCN(nn.Module):
    def __init__(self, node_feats, edge_feats, hidden_feats1, hidden_feats2, edge_predictor_hidden=256):
        super(GCN, self).__init__()
        self.conv1 = GNNLayer(node_feats, edge_feats, hidden_feats1)
        self.edge_predictor = nn.Sequential(
            nn.Linear(hidden_feats1 * 2 + edge_feats, edge_predictor_hidden),
            nn.ReLU(),
            nn.Linear(edge_predictor_hidden, 1)
        )

    def forward(self, x, edge_index, edge_attr):
        x = self.conv1(x, edge_index, edge_attr)
        return x

    def predict_edge_g(self, node_emb, edge_index, edge_attr):
        p1 = edge_index[0]
        p2 = edge_index[1]
        h_p1 = node_emb[p1]
        h_p2 = node_emb[p2]
        combined = torch.cat([h_p1, h_p2, edge_attr], dim=1)
        g_current = F.softplus(self.edge_predictor(combined).squeeze(-1))
        return g_current


def load_dataset(data_path, permeability_file, desired_num_images=999999):
    image_numbers = []
    permeabilities = []

    with open(permeability_file, 'r') as f:
        lines = f.readlines()

    for line in lines[1:]:
        parts = line.strip().split(',')
        if len(parts) < 2:
            continue
        sample_name = parts[0].strip()
        perm_value_str = parts[1].strip()

        try:
            perm_value = float(perm_value_str.split(':')[1].strip())
        except (ValueError, IndexError):
            continue

        match = re.search(r'image_(\d+)\.raw', sample_name)
        if match:
            image_number_str = match.group(1)
            image_number = int(image_number_str)
            params_save_path = os.path.join(data_path, f"image_{image_number_str}", 'network_params.npz')
            graph_pt_path  = os.path.join(data_path, f"image_{image_number_str}", 'graph_data.pt')
            if os.path.exists(params_save_path) and os.path.exists(graph_pt_path):
                image_numbers.append(image_number)
                permeabilities.append(perm_value)

    if len(image_numbers) > desired_num_images:
        image_numbers = image_numbers[:desired_num_images]
        permeabilities = permeabilities[:desired_num_images]

    return list(zip(image_numbers, permeabilities))


def run_inference(model, device, data_path, dataset_list):
    model.eval()
    total_loss = 0.0
    K_preds, K_stars = [], []

    with torch.no_grad():
        for (image_number, K_star_val) in dataset_list:
            image_number_str = f"{image_number:04d}"
            folder_path = os.path.join(data_path, f"image_{image_number_str}")
            params_save_path = os.path.join(folder_path, 'network_params.npz')
            graph_pt_path  = os.path.join(folder_path, 'graph_data.pt')
            if not (os.path.exists(params_save_path) and os.path.exists(graph_pt_path)):
                continue

            params = np.load(params_save_path)
            P12_np = params["P12"]
            Nt = int(params["Nt"])
            Np = int(params["Np"])
            inlet_pores = params["inlet_pores"]
            outlet_pores = params["outlet_pores"]
            c = float(params["c"])

            gdata = torch.load(graph_pt_path, map_location=device)
            x = gdata["x"].to(device)
            edge_index = gdata["edge_index"].to(device)
            edge_attr = gdata["edge_attr"].to(device)

            node_emb = model(x, edge_index, edge_attr)
            P12 = torch.tensor(P12_np, dtype=torch.long, device=device)
            g_current = model.predict_edge_g(node_emb, P12.t(), edge_attr)

            x_sol, K_pred, _ = solve_network(
                g_current, P12, Nt, Np,
                torch.tensor(inlet_pores, dtype=torch.long, device=device),
                torch.tensor(outlet_pores, dtype=torch.long, device=device),
                c
            )

            K_star_t = torch.tensor(K_star_val, dtype=torch.float32, device=device)
            loss_val = 0.5 * (K_pred - K_star_t) ** 2
            total_loss += loss_val.item()

            K_preds.append(K_pred.item())
            K_stars.append(K_star_val)

    return total_loss, K_preds, K_stars


def main():
    set_seed(44)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    root_dir = "/home/qingqi/qingqi/adjoint method/adjointPNM python/GNN_adjoint"

    # 1) datasets + val split identical to training
    data_path_128 = os.path.join(root_dir, "data3_128")
    perm_file_128 = os.path.join(root_dir, "permeability_values_128.txt")
    dataset_128 = load_dataset(data_path_128, perm_file_128, desired_num_images=2000)
    split_128 = int(0.95 * len(dataset_128))
    train_128 = dataset_128[:split_128]
    val_128   = dataset_128[split_128:]

    data_path_256 = os.path.join(root_dir, "data3_256")
    perm_file_256 = os.path.join(root_dir, "permeability_values_256.txt")
    dataset_256 = load_dataset(data_path_256, perm_file_256, desired_num_images=999999)

    data_path_64 = os.path.join(root_dir, "data3_64")
    perm_file_64 = os.path.join(root_dir, "permeability_values_64.txt")
    dataset_64 = load_dataset(data_path_64, perm_file_64, desired_num_images=999999)

    print(f"Val sizes -> 128: {len(val_128)}, 256: {len(dataset_256)}, 64: {len(dataset_64)}")

    # 2) build model (256 hidden) and load SAME checkpoint as training
    first_img_num, _ = train_128[0]
    first_str = f"{first_img_num:04d}"
    first_graph_pt = os.path.join(data_path_128, f"image_{first_str}", "graph_data.pt")
    g0 = torch.load(first_graph_pt, map_location=device)
    node_feats = g0["x"].shape[1]
    edge_feats = g0["edge_attr"].shape[1]

    model = GCN(
        node_feats=node_feats,
        edge_feats=edge_feats,
        hidden_feats1=256,
        hidden_feats2=256,
        edge_predictor_hidden=1024
    ).to(device)

    models_dir = os.path.join(root_dir, "models_LBM")
    # best_model_path = os.path.join(models_dir, "best_model.pth")  # NOTE: same as training
    best_model_path = "/home/qingqi/models_LBM/best_model_g_pretrain.pth"
    ckpt = torch.load(best_model_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    print(f"Loaded fine-tuned model from {best_model_path}")

    # 3) inference on val_128, dataset_256, dataset_64
    print("\nInference on 128 validation set...")
    loss_128, preds_128, stars_128 = run_inference(model, device, data_path_128, val_128)
    print(f"128 val: total loss={loss_128:.5e}, avg={loss_128/len(preds_128):.5e}")

    print("\nInference on 256 dataset...")
    loss_256, preds_256, stars_256 = run_inference(model, device, data_path_256, dataset_256)
    print(f"256: total loss={loss_256:.5e}, avg={loss_256/len(preds_256):.5e}")

    print("\nInference on 64 dataset...")
    loss_64, preds_64, stars_64 = run_inference(model, device, data_path_64, dataset_64)
    print(f"64: total loss={loss_64:.5e}, avg={loss_64/len(preds_64):.5e}")

    # 4) save predictions
    results_path = os.path.join(models_dir, "validation_results_from_inference.npz")
    np.savez(
        results_path,
        K_pred_128=np.array(preds_128, dtype=np.float32),
        K_star_128=np.array(stars_128, dtype=np.float32),
        K_pred_256=np.array(preds_256, dtype=np.float32),
        K_star_256=np.array(stars_256, dtype=np.float32),
        K_pred_64=np.array(preds_64, dtype=np.float32),
        K_star_64=np.array(stars_64, dtype=np.float32),
    )
    print(f"\nSaved inference validation results to:\n  {results_path}")


if __name__ == "__main__":
    main()


