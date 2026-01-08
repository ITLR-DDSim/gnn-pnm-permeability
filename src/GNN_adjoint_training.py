import numpy as np
import os
import torch
import torch.nn as nn
import torch.optim as optim
import re
import json
import random
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops, degree
from torch.utils.data import DataLoader
from tqdm import tqdm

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
    x = torch.linalg.solve(A_dense, b)

    delta_p_throats = x[p1] - x[p2]
    flow_rates = g_current * delta_p_throats

    inlet_throats_mask_p1 = (p1.unsqueeze(1) == inlet_pores).any(dim=1)
    inlet_throats_mask_p2 = (p2.unsqueeze(1) == inlet_pores).any(dim=1)
    inlet_throats_p1 = torch.where(inlet_throats_mask_p1)[0]
    inlet_throats_p2 = torch.where(inlet_throats_mask_p2)[0]

    flow_out = flow_rates[inlet_throats_p1]
    flow_in = flow_rates[inlet_throats_p2]
    total_inflow = flow_out.sum() - flow_in.sum()

    K = c * total_inflow
    return x, K, flow_rates

def compute_adjoint_gradient(g, x, K, K_star, P12, Nt, Np, inlet_pores, outlet_pores, c):
    device = g.device
    dtype = g.dtype

    dJ_dK = K - K_star
    L_Q = torch.zeros(Np, dtype=dtype, device=device)

    p1 = P12[:, 0]
    p2 = P12[:, 1]
    inlet_pores = inlet_pores.to(device)
    p1_inlet_mask = (p1.unsqueeze(1) == inlet_pores).any(dim=1)
    p2_inlet_mask = (p2.unsqueeze(1) == inlet_pores).any(dim=1)

    inlet_throats_p1 = torch.where(p1_inlet_mask)[0]
    inlet_throats_p2 = torch.where(p2_inlet_mask)[0]

    s = g[inlet_throats_p1]
    p1_i = p1[inlet_throats_p1]
    p2_i = p2[inlet_throats_p1]
    L_Q.index_add_(0, p1_i, s)
    L_Q.index_add_(0, p2_i, -s)

    s = g[inlet_throats_p2]
    p1_i = p1[inlet_throats_p2]
    p2_i = p2[inlet_throats_p2]
    L_Q.index_add_(0, p1_i, -s)
    L_Q.index_add_(0, p2_i, s)

    dQ_dx = L_Q
    dJ_dx = c * dJ_dK * dQ_dx

    indices_diag = torch.cat([p1, p2])
    values_diag = torch.cat([g, g])
    indices_offdiag_row = torch.cat([p1, p2])
    indices_offdiag_col = torch.cat([p2, p1])
    values_offdiag = torch.cat([-g, -g])

    indices = torch.stack([torch.cat([indices_diag, indices_offdiag_row]),
                           torch.cat([indices_diag, indices_offdiag_col])])
    values = torch.cat([values_diag, values_offdiag])
    A = torch.sparse_coo_tensor(indices, values, (Np, Np), dtype=dtype, device=device).coalesce()
    A_dense = A.to_dense()

    boundary_pores = torch.cat([inlet_pores, outlet_pores]).to(device)
    boundary_values = torch.zeros_like(boundary_pores, dtype=dtype, device=device)
    zero_b = torch.zeros(Np, dtype=dtype, device=device)
    A_dense, _ = apply_boundary_conditions(A_dense, zero_b, boundary_pores, boundary_values)

    A_T = A_dense.t()
    lambda_adj = torch.linalg.solve(A_T, dJ_dx)

    s = x[p1] - x[p2]
    delta_lambda = torch.zeros(Nt, dtype=dtype, device=device)

    p1_boundary_mask = (p1.unsqueeze(1) == boundary_pores).any(dim=1)
    p2_boundary_mask = (p2.unsqueeze(1) == boundary_pores).any(dim=1)

    boundary_throats_mask = p1_boundary_mask | p2_boundary_mask
    non_boundary_throats_mask = ~boundary_throats_mask

    mask_p1_boundary_p2_not = p1_boundary_mask & (~p2_boundary_mask)
    delta_lambda[mask_p1_boundary_p2_not] = lambda_adj[p2[mask_p1_boundary_p2_not]]

    mask_p2_boundary_p1_not = p2_boundary_mask & (~p1_boundary_mask)
    delta_lambda[mask_p2_boundary_p1_not] = -lambda_adj[p1[mask_p2_boundary_p1_not]]

    p1_inlet_mask = (p1.unsqueeze(1) == inlet_pores).any(dim=1)
    p2_inlet_mask = (p2.unsqueeze(1) == inlet_pores).any(dim=1)
    is_inlet_pore = p1_inlet_mask | p2_inlet_mask

    inlet_term = torch.zeros(Nt, dtype=dtype, device=device)
    inlet_term[is_inlet_pore] = (K - K_star) * c * s[is_inlet_pore]

    dJ_dg = torch.zeros(Nt, dtype=dtype, device=device)
    dJ_dg[boundary_throats_mask] = delta_lambda[boundary_throats_mask] * s[boundary_throats_mask] - inlet_term[boundary_throats_mask]
    dJ_dg[non_boundary_throats_mask] = -delta_lambda[non_boundary_throats_mask] * s[non_boundary_throats_mask] + inlet_term[non_boundary_throats_mask]

    return dJ_dg

def set_seed(seed=40):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class GNNLayer(MessagePassing):
    def __init__(self, node_dims, edge_dims, output_dims):
        super(GNNLayer, self).__init__(aggr='add')
        self.W_msg = nn.Linear(node_dims + edge_dims, node_dims)
        self.W_apply = nn.Linear(node_dims * 2, output_dims)

    def forward(self, x, edge_index, edge_attr):
        edge_index, edge_attr = add_self_loops(edge_index, edge_attr, fill_value="mean")
        row, col = edge_index
        deg = degree(col, x.size(0), dtype=x.dtype)
        norm = deg.pow(-0.5)
        norm[deg == 0] = 0
        edge_weight = norm[row] * norm[col]
        out = self.propagate(edge_index, x=x, edge_attr=edge_attr, edge_weight=edge_weight)
        return out

    def message(self, x_j, edge_attr, edge_weight):
        msg = torch.cat([x_j, edge_attr], dim=1)
        return edge_weight.view(-1, 1) * F.relu(self.W_msg(msg))

    def update(self, aggr_out, x):
        aggr_out = torch.cat([x, aggr_out], dim=1)
        return F.relu(self.W_apply(aggr_out))

class GCN(nn.Module):
    def __init__(self, node_feats, edge_feats, hidden_feats1, hidden_feats2, edge_predictor_hidden=64):
        super(GCN, self).__init__()
        self.conv1 = GNNLayer(node_feats, edge_feats, hidden_feats1)
        self.conv2 = GNNLayer(hidden_feats1, edge_feats, hidden_feats2)

        self.edge_predictor = nn.Sequential(
            nn.Linear(hidden_feats2 * 2 + edge_feats, edge_predictor_hidden),
            nn.ReLU(),
            nn.Linear(edge_predictor_hidden, 1)
        )

    def forward(self, x, edge_index, edge_attr):
        x = self.conv1(x, edge_index, edge_attr)
        x = self.conv2(x, edge_index, edge_attr)
        return x

    def predict_edge_g(self, node_emb, edge_index, edge_attr):
        p1 = edge_index[0]
        p2 = edge_index[1]
        h_p1 = node_emb[p1]
        h_p2 = node_emb[p2]
        combined = torch.cat([h_p1, h_p2, edge_attr], dim=1)
        g_current = F.softplus(self.edge_predictor(combined).squeeze(-1))
        return g_current

def extract_number(filename):
    match = re.search(r'image_(\d+)\.raw', filename)
    if match:
        return int(match.group(1))
    else:
        return -1

def main():
    set_seed(42)
    data_path = 'data2'
    permeability_file = '/home/qingqi/qingqi/adjoint method/adjointPNM python/3Draw_validation_g_K/permeability_values.txt'
    desired_num_images = 4000

    image_numbers = []
    permeabilities = []
    skipped_entries = 0

    with open(permeability_file, 'r') as f:
        lines = f.readlines()

    for line in lines[1:]:
        parts = line.strip().split(',')
        if len(parts) >= 2:
            sample_name = parts[0].strip()
            perm_value_str = parts[1].strip()
            try:
                perm_value = float(perm_value_str.split(':')[1].strip())
                if np.isnan(perm_value):
                    skipped_entries += 1
                    continue
            except (ValueError, IndexError):
                skipped_entries += 1
                continue

            match = re.search(r'image_(\d+)\.raw', sample_name)
            if match:
                image_number_str = match.group(1)
                image_number = int(image_number_str)
                params_save_path = os.path.join(data_path, f"image_{int(image_number_str):04d}", 'network_params.npz')
                graph_pt_path = os.path.join(data_path, f"image_{int(image_number_str):04d}", 'graph_data.pt')
                if os.path.exists(params_save_path) and os.path.exists(graph_pt_path):
                    image_numbers.append(image_number)
                    permeabilities.append(perm_value)
                else:
                    skipped_entries += 1
            else:
                skipped_entries += 1
        else:
            skipped_entries += 1

    total_valid_entries = len(image_numbers)
    if total_valid_entries > desired_num_images:
        image_numbers = image_numbers[:desired_num_images]
        permeabilities = permeabilities[:desired_num_images]

    data_list = list(zip(image_numbers, permeabilities))
    random.shuffle(data_list)

    split_idx = int(0.9 * len(data_list))
    train_data = data_list[:split_idx]
    val_data = data_list[split_idx:]

    train_image_numbers, train_permeabilities = zip(*train_data) if train_data else ([], [])
    val_image_numbers, val_permeabilities = zip(*val_data) if val_data else ([], [])

    train_permeabilities = torch.tensor(train_permeabilities, dtype=torch.float32)
    val_permeabilities = torch.tensor(val_permeabilities, dtype=torch.float32)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")

    sample_idx = train_image_numbers[0]
    sample_str = f"{sample_idx:04d}"
    graph_pt_path = os.path.join(data_path, f"image_{sample_str}", 'graph_data.pt')
    graph_data = torch.load(graph_pt_path)
    x = graph_data['x']
    edge_attr = graph_data['edge_attr']
    node_feats = x.shape[1]
    edge_feats = edge_attr.shape[1]

    model = GCN(node_feats=node_feats, edge_feats=edge_feats, hidden_feats1=64, hidden_feats2=64, edge_predictor_hidden=64).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-6)

    num_epochs = 100
    batch_size = 2

    best_val_loss = float('inf')
    best_epoch = -1
    best_model_path = os.path.join('models_LBM', 'best_model.pth')
    os.makedirs('models_LBM', exist_ok=True)

    for epoch in range(num_epochs):
        print(f"\n--- Epoch {epoch+1}/{num_epochs} ---")
        model.train()
        epoch_train_loss = 0.0
        num_train_batches = (len(train_image_numbers) + batch_size - 1) // batch_size

        train_data = list(zip(train_image_numbers, train_permeabilities))
        random.shuffle(train_data)
        train_image_numbers_shuffled, train_permeabilities_shuffled = zip(*train_data) if train_data else ([], [])
        train_permeabilities_shuffled = torch.tensor(train_permeabilities_shuffled, dtype=torch.float32)

        for batch_idx in range(num_train_batches):
            batch_start = batch_idx * batch_size
            batch_end = min(batch_start + batch_size, len(train_image_numbers_shuffled))
            batch_image_numbers = train_image_numbers_shuffled[batch_start:batch_end]
            batch_K_star = train_permeabilities_shuffled[batch_start:batch_end].to(device)

            batch_loss = 0.0
            optimizer.zero_grad()

            for idx_in_batch, (image_number, K_star) in enumerate(zip(batch_image_numbers, batch_K_star)):
                image_number_str = f"{image_number:04d}"
                image_save_path = os.path.join(data_path, f"image_{int(image_number_str):04d}")
                params_save_path = os.path.join(image_save_path, 'network_params.npz')
                graph_pt_path = os.path.join(image_save_path, 'graph_data.pt')

                if not (os.path.exists(params_save_path) and os.path.exists(graph_pt_path)):
                    continue

                params = np.load(params_save_path)
                P12_np = params['P12']
                Nt = int(params['Nt'])
                Np = int(params['Np'])
                inlet_pores = params['inlet_pores']
                outlet_pores = params['outlet_pores']
                c = float(params['c'])

                graph_data = torch.load(graph_pt_path)
                x = graph_data['x'].to(device)
                edge_index = graph_data['edge_index'].to(device)
                edge_attr = graph_data['edge_attr'].to(device)

                # Make edge_attr non-negative
                edge_attr = torch.abs(edge_attr)

                # Apply log transform
                x = torch.log1p(x)
                edge_attr = torch.log1p(edge_attr)


                node_emb = model(x, edge_index, edge_attr)

                # Check for NaNs in node_emb
                if torch.isnan(node_emb).any():
                    print(f"NaN detected in node_emb for image_{image_number_str}, skipping this sample.")
                    continue
                P12 = torch.tensor(P12_np, dtype=torch.long, device=device)
                g_current = model.predict_edge_g(node_emb, P12.t(), edge_attr)

                x_sol, K_pred, flow_rates = solve_network(g_current, P12, Nt, Np,
                                                         torch.tensor(inlet_pores, dtype=torch.long, device=device),
                                                         torch.tensor(outlet_pores, dtype=torch.long, device=device), c)
                if x_sol is None or K_pred is None:
                    continue

                loss = 0.5*(K_pred - K_star)**2
                batch_loss += loss.item()

                dJ_dg = compute_adjoint_gradient(g_current, x_sol, K_pred, K_star, P12, Nt, Np,
                                                 torch.tensor(inlet_pores, dtype=torch.long, device=device),
                                                 torch.tensor(outlet_pores, dtype=torch.long, device=device), c)

                scaling_factor = 1.0 / (epoch + 1)  # Example scaling
                dJ_dg_scaled = dJ_dg * scaling_factor


                g_current.backward(gradient=dJ_dg_scaled)

            epoch_train_loss += batch_loss
            avg_train_loss = epoch_train_loss / len(train_image_numbers) if len(train_image_numbers)>0 else 0.0

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()

        model.eval()
        epoch_val_loss = 0.0
        val_K_preds = []
        val_K_stars = []
        with torch.no_grad():
            for idx, (image_number, K_star) in enumerate(zip(val_image_numbers, val_permeabilities)):
                K_star = K_star.to(device)
                image_number_str = f"{image_number:04d}"
                image_save_path = os.path.join(data_path, f"image_{int(image_number_str):04d}")
                params_save_path = os.path.join(image_save_path, 'network_params.npz')
                graph_pt_path = os.path.join(image_save_path, 'graph_data.pt')

                if not (os.path.exists(params_save_path) and os.path.exists(graph_pt_path)):
                    continue

                params = np.load(params_save_path)
                P12_np = params['P12']
                Nt = int(params['Nt'])
                Np = int(params['Np'])
                inlet_pores = params['inlet_pores']
                outlet_pores = params['outlet_pores']
                c = float(params['c'])

                graph_data = torch.load(graph_pt_path)
                x = graph_data['x'].to(device)
                edge_index = graph_data['edge_index'].to(device)
                edge_attr = graph_data['edge_attr'].to(device)

                # Make edge_attr non-negative
                edge_attr = torch.abs(edge_attr)

                # Apply log transform in validation as well
                x = torch.log1p(x)
                edge_attr = torch.log1p(edge_attr)

                node_emb = model(x, edge_index, edge_attr)
                P12 = torch.tensor(P12_np, dtype=torch.long, device=device)
                g_current = model.predict_edge_g(node_emb, P12.t(), edge_attr)
                x_sol, K_pred, flow_rates = solve_network(g_current, P12, Nt, Np,
                                                         torch.tensor(inlet_pores, dtype=torch.long, device=device),
                                                         torch.tensor(outlet_pores, dtype=torch.long, device=device), c)
                if x_sol is None or K_pred is None:
                    continue

                loss = 0.5*(K_pred - K_star)**2
                epoch_val_loss += loss.item()

                val_K_preds.append(K_pred.item())
                val_K_stars.append(K_star.item())

        avg_val_loss = epoch_val_loss / len(val_image_numbers) if len(val_image_numbers) > 0 else 0.0

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_epoch = epoch+1
            torch.save({
                'epoch': best_epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_loss': best_val_loss,
            }, best_model_path)

            val_predictions_best = val_K_preds.copy()
            val_ground_truths_best = val_K_stars.copy()

            validation_best_path = os.path.join('models_LBM', 'validation_results_best.npz')
            np.savez(validation_best_path, K_pred=val_predictions_best, K_star=val_ground_truths_best)
            print(f"\n*** New best model saved at epoch {best_epoch} with validation loss {best_val_loss:.5e} ***")
            print(f"Validation results saved to '{validation_best_path}'. ***")

        print(f"\nEpoch {epoch+1}/{num_epochs}, Training Loss: {avg_train_loss:.5e}, Validation Loss: {avg_val_loss:.5e}")

        num_print = min(10, len(val_K_preds))
        if num_print>0:
            print("\nFirst 10 Validation K_pred and K_star values:")
            for i in range(num_print):
                print(f"K_pred[{i}] = {val_K_preds[i]:.5e}, K_star[{i}] = {val_K_stars[i]:.5e}")
        else:
            print("\nNo validation samples to display.")


if __name__ == '__main__':
    main()



