import os
import re
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops, degree

# =========================
#   Utility & GNN classes
# =========================

def set_seed(seed=40):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def extract_number_from_image_folder(folder_name):
    # folder_name like "image_0007"
    match = re.search(r'image_(\d+)$', folder_name)
    if match:
        return int(match.group(1))
    else:
        return -1

class GNNLayer(MessagePassing):
    def __init__(self, node_dims, edge_dims, output_dims):
        super(GNNLayer, self).__init__(aggr='add')
        self.W_msg   = nn.Linear(node_dims + edge_dims, node_dims)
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
    """
    Same architecture as your physics-aware / adjoint training:
      - One conv layer, hidden size 256
      - Edge predictor with hidden size 1024
    """
    def __init__(self, node_feats, edge_feats,
                 hidden_feats1=256, hidden_feats2=256, edge_predictor_hidden=1024):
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

# =====================
#   Pretrain routine
# =====================

def main():
    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Device:", device)

    data_path = '/home/qingqi/data_g_128'
    model_save_path = '/home/qingqi/models_LBM/best_model_g_pretrain.pth'

    # 1) Collect all image folders
    image_folders = sorted(
        [d for d in os.listdir(data_path)
         if d.startswith("image_") and os.path.isdir(os.path.join(data_path, d))],
        key=extract_number_from_image_folder
    )
    image_numbers = [extract_number_from_image_folder(d) for d in image_folders]
    print(f"Found {len(image_numbers)} images in data_g_128")

    # 2) Infer feature dimensions from first sample
    first_folder = image_folders[0]
    graph_path   = os.path.join(data_path, first_folder, 'graph_data.pt')
    graph_data   = torch.load(graph_path, map_location=device)
    x           = graph_data['x']
    edge_attr   = graph_data['edge_attr']
    node_feats  = x.shape[1]
    edge_feats  = edge_attr.shape[1]

    print(f"node_feats = {node_feats}, edge_feats = {edge_feats}")

    # 3) Init model & optimizer (256-hidden architecture)
    model = GCN(node_feats=node_feats,
                edge_feats=edge_feats,
                hidden_feats1=256,
                hidden_feats2=256,
                edge_predictor_hidden=1024).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-6)
    num_epochs = 100
    batch_size = 4

    # 4) Split into train / val for monitoring (90/10)
    indices = list(range(len(image_numbers)))
    random.shuffle(indices)
    split_idx = int(0.9 * len(indices))
    train_indices = indices[:split_idx]
    val_indices   = indices[split_idx:]

    def folder_from_idx(idx):
        image_num = image_numbers[idx]
        return os.path.join(data_path, f"image_{image_num:04d}")

    best_val_loss = float('inf')

    # 5) Training loop (pure g-loss)
    for epoch in range(num_epochs):
        model.train()
        random.shuffle(train_indices)
        num_batches = (len(train_indices) + batch_size - 1) // batch_size

        epoch_loss = 0.0

        for b in range(num_batches):
            batch_inds = train_indices[b*batch_size : (b+1)*batch_size]
            optimizer.zero_grad()
            batch_loss = 0.0

            for idx in batch_inds:
                folder_path  = folder_from_idx(idx)
                params_path  = os.path.join(folder_path, 'network_params.npz')
                graph_path   = os.path.join(folder_path, 'graph_data.pt')
                if not (os.path.exists(params_path) and os.path.exists(graph_path)):
                    continue

                params     = np.load(params_path)
                P12_np     = params['P12']
                g_pnm_np   = params['g_pnm']   # (Nt,)

                graph_data = torch.load(graph_path, map_location=device)
                x          = graph_data['x'].to(device)
                edge_index = graph_data['edge_index'].to(device)
                edge_attr  = graph_data['edge_attr'].to(device)

                P12   = torch.tensor(P12_np,   dtype=torch.long,    device=device)
                g_pnm = torch.tensor(g_pnm_np, dtype=torch.float32, device=device)

                node_emb = model(x, edge_index, edge_attr)
                g_pred   = model.predict_edge_g(node_emb, P12.t(), edge_attr)

                eps = 1e-8
                loss_g = F.mse_loss(torch.log(torch.clamp(g_pred, min=eps)),
                                    torch.log(torch.clamp(g_pnm, min=eps)))

                batch_loss += loss_g

            if len(batch_inds) == 0:
                continue
            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += batch_loss.item()

        # ---- validation (g-loss only) ----
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for idx in val_indices:
                folder_path = folder_from_idx(idx)
                params_path = os.path.join(folder_path, 'network_params.npz')
                graph_path  = os.path.join(folder_path, 'graph_data.pt')
                if not (os.path.exists(params_path) and os.path.exists(graph_path)):
                    continue

                params     = np.load(params_path)
                P12_np     = params['P12']
                g_pnm_np   = params['g_pnm']

                graph_data = torch.load(graph_path, map_location=device)
                x          = graph_data['x'].to(device)
                edge_index = graph_data['edge_index'].to(device)
                edge_attr  = graph_data['edge_attr'].to(device)

                P12   = torch.tensor(P12_np,   dtype=torch.long,    device=device)
                g_pnm = torch.tensor(g_pnm_np, dtype=torch.float32, device=device)

                node_emb = model(x, edge_index, edge_attr)
                g_pred   = model.predict_edge_g(node_emb, P12.t(), edge_attr)

                eps = 1e-8
                loss_g = F.mse_loss(torch.log(torch.clamp(g_pred, min=eps)),
                                    torch.log(torch.clamp(g_pnm, min=eps)))
                val_loss += loss_g.item()

        val_loss /= max(len(val_indices), 1)

        print(f"[Pretrain g] Epoch {epoch+1}/{num_epochs}, "
              f"Train Loss_g: {epoch_loss/len(train_indices):.5e}, "
              f"Val Loss_g: {val_loss:.5e}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({'model_state_dict': model.state_dict(),
                        'best_val_loss': best_val_loss},
                       model_save_path)
            print(f"  -> New best pretrain model saved to {model_save_path}")

    print("Pretraining finished. Best Val Loss_g =", best_val_loss)

if __name__ == "__main__":
    main()

