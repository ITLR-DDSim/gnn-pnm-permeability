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
import argparse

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
    A_dense = A_dense + eps * torch.eye(A_dense.size(0), dtype=dtype, device=device)

    lstsq_result = torch.linalg.lstsq(A_dense, b)
    x = lstsq_result.solution


    # x = torch.linalg.solve(A_dense, b)
    if torch.isnan(x).any():
        print("NaN detected in `x_sol` after solving linear system")
        assert not torch.isnan(x).any(), "Detected NaN in x"

    delta_p_throats = x[p1] - x[p2]
    flow_rates = g_current * delta_p_throats
    if torch.isnan(flow_rates).any():
        print("NaN detected in `flow_rates` after solving linear system")
        assert not torch.isnan(flow_rates).any(), "Detected NaN in flow_rates"

    inlet_throats_mask_p1 = (p1.unsqueeze(1) == inlet_pores).any(dim=1)
    inlet_throats_mask_p2 = (p2.unsqueeze(1) == inlet_pores).any(dim=1)
    inlet_throats_p1 = torch.where(inlet_throats_mask_p1)[0]
    inlet_throats_p2 = torch.where(inlet_throats_mask_p2)[0]

    flow_out = flow_rates[inlet_throats_p1]
    flow_in = flow_rates[inlet_throats_p2]
    total_inflow = flow_out.sum() - flow_in.sum()

    K = c * total_inflow
    if torch.isnan(K).any():
        print("NaN detected in `x_sol` after solving linear system")
        assert not torch.isnan(K).any(), "Detected NaN in K"

    return x, K, flow_rates

def compute_adjoint_gradient(g, x, K, K_star, P12, Nt, Np, inlet_pores, outlet_pores, c):
    device = g.device
    dtype = g.dtype

    dJ_dK = K - K_star
    if torch.isnan(dJ_dK).any():
        print("NaNs detected in dJ_dK within compute_adjoint_gradient")
        print(f"dJ_dK stats - min: {dJ_dK.min().item()}, max: {dJ_dK.max().item()}, mean: {dJ_dK.mean().item()}, std: {dJ_dK.std().item()}")
        assert not torch.isnan(dJ_dK).any(), "Detected NaN in dJ_dK"
    L_Q = torch.zeros(Np, dtype=dtype, device=device)
    if torch.isnan(L_Q).any():
        print("NaNs detected in L_Q within compute_adjoint_gradient")
        print(f"L_Q stats - min: {L_Q.min().item()}, max: {L_Q.max().item()}, mean: {L_Q.mean().item()}, std: {L_Q.std().item()}")
        assert not torch.isnan(L_Q).any(), "Detected NaN in L_Q"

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
    if torch.isnan(dJ_dx).any():
        print("NaNs detected in dJ_dx within compute_adjoint_gradient")
        print(f"dJ_dx stats - min: {dJ_dx.min().item()}, max: {dJ_dx.max().item()}, mean: {dJ_dx.mean().item()}, std: {dJ_dx.std().item()}")
        assert not torch.isnan(dJ_dx).any(), "Detected NaN in dJ_dx"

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
    # Add regularization to A_T
    eps = 1e-6  # Adjust epsilon as needed
    identity = torch.eye(A_T.size(0), dtype=dtype, device=device)
    A_T_reg = A_T + eps * identity
    # lambda_adj = torch.linalg.solve(A_T_reg, dJ_dx)
    lstsq_result = torch.linalg.lstsq(A_T_reg, dJ_dx)
    lambda_adj = lstsq_result.solution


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
    if torch.isnan(dJ_dg).any():
        print("NaNs detected in dJ_dg within compute_adjoint_gradient")
        print(f"dJ_dg stats - min: {dJ_dg.min().item()}, max: {dJ_dg.max().item()}, mean: {dJ_dg.mean().item()}, std: {dJ_dg.std().item()}")
        print(f"dJ_dg: {dJ_dg}")
        assert not torch.isnan(dJ_dg).any(), "Detected NaN in dJ_dg"
    return dJ_dg

def set_seed(seed=40):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def check_gradients(module, grad_input, grad_output):
    """
    Hook to check gradients during back-propagation for NaNs and print details only when issues are detected.
    """
    nan_found = False
    nan_messages = []

    # Check input gradients
    for i, grad in enumerate(grad_input):
        if grad is not None and torch.isnan(grad).any():
            nan_messages.append(f"NaN detected in grad_input[{i}] of {module}")
            nan_messages.append(f"Gradient input[{i}]: {grad}")
            nan_found = True

    # Check output gradients
    for i, grad in enumerate(grad_output):
        if grad is not None and torch.isnan(grad).any():
            nan_messages.append(f"NaN detected in grad_output[{i}] of {module}")
            nan_messages.append(f"Gradient output[{i}]: {grad}")
            nan_found = True

    if nan_found:
        print(f"\n--- Checking Gradients in Module: {module} ---")
        for msg in nan_messages:
            print(msg)
        print("--- Gradient Check Complete ---\n")
        assert False, f"NaN found in gradients of module: {module}"

# class GNNLayer(MessagePassing):
#     def __init__(self, node_dims, edge_dims, output_dims):
#         super(GNNLayer, self).__init__(aggr='add')
#         self.W_msg = nn.Linear(node_dims + edge_dims, node_dims)
#         self.W_apply = nn.Linear(node_dims * 2, output_dims)
class GNNLayer(MessagePassing):
    def __init__(self, node_dims, edge_dims, output_dims):
        super(GNNLayer, self).__init__(aggr='add')
        self.W_msg = nn.Linear(node_dims + edge_dims, node_dims)
        self.W_apply = nn.Linear(node_dims * 2, output_dims)
        
        # Register hooks to monitor gradients
        self.W_msg.register_backward_hook(check_gradients)
        self.W_apply.register_backward_hook(check_gradients)

    def forward(self, x, edge_index, edge_attr):
        # Add self-loops
        if torch.isnan(x).any():
            print("NaN detected in node features `x` at the start of forward")
            assert not torch.isnan(x).any(), "Detected NaN in x"
        if torch.isnan(edge_attr).any():
            print("NaN detected in edge attributes `edge_attr` at the start of forward")
            assert not torch.isnan(edge_attr).any(), "Detected NaN in x"

        edge_index, edge_attr = add_self_loops(edge_index, edge_attr, fill_value="mean")
        row, col = edge_index

        # Compute the degree of each node
        deg = degree(col, x.size(0), dtype=x.dtype)
        if torch.isnan(deg).any():
            print("NaN detected in `deg` after computing degree")
            assert not torch.isnan(deg).any(), "Detected NaN in deg"

        # Avoid division by zero in normalization: Replace degree=0 with 1.0 temporarily
        zero_deg_nodes = (deg == 0)
        deg[zero_deg_nodes] = 1.0

        # Compute normalization factor
        norm = deg.pow(-0.5)
        if torch.isnan(norm).any():
            print("NaN detected in `norm` after degree normalization")
            assert not torch.isnan(norm).any(), "Detected NaN in norm"

        # For originally zero-degree nodes, set their norm to 0 explicitly
        norm[zero_deg_nodes] = 0.0

        # Compute edge weights
        edge_weight = norm[row] * norm[col]
        if torch.isnan(edge_weight).any():
            print("NaN detected in `edge_weight` before propagate")
            assert not torch.isnan(edge_weight).any(), "Detected NaN in edge_weight"

        # Run message passing
        out = self.propagate(edge_index, x=x, edge_attr=edge_attr, edge_weight=edge_weight)
        if torch.isnan(out).any():
            print("NaN detected in output of propagate call")
            assert not torch.isnan(out).any(), "Detected NaN in out"
        return out

    def message(self, x_j, edge_attr, edge_weight):
        if torch.isnan(x_j).any():
            print("NaN in x_j during message passing")
            assert not torch.isnan(x_j).any(), "Detected NaN in x_j"
        if torch.isnan(edge_attr).any():
            print("NaN in edge_attr during message passing")
            assert not torch.isnan(edge_attr).any(), "Detected NaN in edge_attr"
        if torch.isnan(edge_weight).any():
            print("NaN in edge_weight during message passing")
            assert not torch.isnan(edge_weight).any(), "Detected NaN in edge_weight"

        msg = torch.cat([x_j, edge_attr], dim=1)
        msg = F.relu(self.W_msg(msg))
        return edge_weight.view(-1, 1) * msg

    def update(self, aggr_out, x):
        aggr_out = torch.cat([x, aggr_out], dim=1)
        aggr_out = F.relu(self.W_apply(aggr_out))
        return aggr_out


# class GCN(nn.Module):
#     def __init__(self, node_feats, edge_feats, hidden_feats1, hidden_feats2, edge_predictor_hidden=64):
#         super(GCN, self).__init__()
#         self.conv1 = GNNLayer(node_feats, edge_feats, hidden_feats1)
#         self.conv2 = GNNLayer(hidden_feats1, edge_feats, hidden_feats2)

#         self.edge_predictor = nn.Sequential(
#             nn.Linear(hidden_feats2 * 2 + edge_feats, edge_predictor_hidden),
#             nn.ReLU(),
#             nn.Linear(edge_predictor_hidden, 1)
#         )

#     def forward(self, x, edge_index, edge_attr):
#         x = self.conv1(x, edge_index, edge_attr)
#         x = self.conv2(x, edge_index, edge_attr)
#         return x

#     def predict_edge_g(self, node_emb, edge_index, edge_attr):
#         p1 = edge_index[0]
#         p2 = edge_index[1]
#         h_p1 = node_emb[p1]
#         h_p2 = node_emb[p2]
#         combined = torch.cat([h_p1, h_p2, edge_attr], dim=1)
#         g_current = F.softplus(self.edge_predictor(combined).squeeze(-1))
#         return g_current
    
class GCN(nn.Module):
    def __init__(self, node_feats, edge_feats, hidden_feats1, hidden_feats2, edge_predictor_hidden=64):
        super(GCN, self).__init__()
        self.conv1 = GNNLayer(node_feats, edge_feats, hidden_feats1)
        # self.conv2 = GNNLayer(hidden_feats1, edge_feats, hidden_feats2)

        self.edge_predictor = nn.Sequential(
            nn.Linear(hidden_feats1 * 2 + edge_feats, edge_predictor_hidden),
            nn.ReLU(),
            nn.Linear(edge_predictor_hidden, 1)
        )

    def forward(self, x, edge_index, edge_attr):
        x = self.conv1(x, edge_index, edge_attr)
        # x = self.conv2(x, edge_index, edge_attr)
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
    
def parse_args():
    parser = argparse.ArgumentParser(description="Train GNN-PNM permeability model")
    parser.add_argument('--data_path', type=str, default='data', help='Path to the data directory')
    parser.add_argument('--permeability_file', type=str, required=True, help='Path to the permeability values txt file')
    parser.add_argument('--output_dir', type=str, default='models_LBM', help='Directory to save models and validation results')
    parser.add_argument('--num_images', type=int, default=2000, help='Max number of samples to use')
    parser.add_argument('--num_epochs', type=int, default=50, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size')
    return parser.parse_args()

def main():
    args = parse_args()
    set_seed(42)

    data_path = args.data_path
    permeability_file = args.permeability_file
    desired_num_images = args.num_images
    output_dir = args.output_dir
    num_epochs = args.num_epochs
    batch_size = args.batch_size

    os.makedirs(output_dir, exist_ok=True)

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
                params_save_path = os.path.join(data_path, f"image_{image_number_str}", 'network_params.npz')
                graph_pt_path = os.path.join(data_path, f"image_{image_number_str}", 'graph_data.pt')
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

    val_indices_file = os.path.join(output_dir, 'validation_image_indices.txt')
    with open(val_indices_file, 'w') as f:
        for image_num in val_image_numbers:
            f.write(f"{image_num}\n")
    print(f"Validation image numbers saved to '{val_indices_file}'.")

    train_permeabilities = torch.tensor(train_permeabilities, dtype=torch.float32)
    val_permeabilities = torch.tensor(val_permeabilities, dtype=torch.float32)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")

    if len(train_image_numbers) == 0:
        print("No training data available.")
        return

    sample_idx = train_image_numbers[0]
    sample_str = f"{sample_idx:04d}"
    graph_pt_path = os.path.join(data_path, f"image_{sample_str}", 'graph_data.pt')
    graph_data = torch.load(graph_pt_path)
    x = graph_data['x']
    edge_attr = graph_data['edge_attr']
    node_feats = x.shape[1]
    edge_feats = edge_attr.shape[1]

    model = GCN(node_feats=node_feats, edge_feats=edge_feats, hidden_feats1=32, hidden_feats2=32, edge_predictor_hidden=32).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-6)

    best_val_loss = float('inf')
    best_epoch = -1
    best_model_path = os.path.join(output_dir, 'best_model.pth')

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

            for image_number, K_star in zip(batch_image_numbers, batch_K_star):
                image_number_str = f"{image_number:04d}"
                image_save_path = os.path.join(data_path, f"image_{image_number_str}")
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

                node_emb = model(x, edge_index, edge_attr)
                P12 = torch.tensor(P12_np, dtype=torch.long, device=device)
                g_current = model.predict_edge_g(node_emb, P12.t(), edge_attr)
                x_sol, K_pred, flow_rates = solve_network(g_current, P12, Nt, Np,
                                                         torch.tensor(inlet_pores, dtype=torch.long, device=device),
                                                         torch.tensor(outlet_pores, dtype=torch.long, device=device), c)

                loss = 0.5*(K_pred - K_star)**2
                batch_loss += loss

                dJ_dg = compute_adjoint_gradient(g_current, x_sol, K_pred, K_star, P12, Nt, Np,
                                                 torch.tensor(inlet_pores, dtype=torch.long, device=device),
                                                 torch.tensor(outlet_pores, dtype=torch.long, device=device), c)

                dJ_dg_scaled = dJ_dg * 1.0
                g_current.backward(gradient=dJ_dg_scaled)

            epoch_train_loss += batch_loss.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()

        model.eval()
        epoch_val_loss = 0.0
        val_K_preds = []
        val_K_stars = []
        with torch.no_grad():
            for image_number, K_star in zip(val_image_numbers, val_permeabilities):
                K_star = K_star.to(device)
                image_number_str = f"{image_number:04d}"
                image_save_path = os.path.join(data_path, f"image_{image_number_str}")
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
        avg_train_loss = epoch_train_loss / len(train_image_numbers) if len(train_image_numbers) > 0 else 0.0

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_epoch = epoch+1
            torch.save({
                'epoch': best_epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_loss': best_val_loss,
            }, best_model_path)

            validation_best_path = os.path.join(output_dir, 'validation_results_best.npz')
            np.savez(validation_best_path, K_pred=val_K_preds, K_star=val_K_stars)
            print(f"\n*** New best model saved at epoch {best_epoch} with validation loss {best_val_loss:.5e} ***")

        print(f"\nEpoch {epoch+1}/{num_epochs}, Training Loss: {avg_train_loss:.5e}, Validation Loss: {avg_val_loss:.5e}")

if __name__ == '__main__':
    main()
