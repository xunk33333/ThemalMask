
import os, re, argparse
import numpy as np
import matplotlib.pyplot as plt

TARGET_LAYER_IDX = 4  # 0-based: Layer 4 = Chip layer

# --------------------------- I/O and parsing helpers ---------------------------

def parse_grid_steady_to_array(path):
    """Parse HotSpot .grid.steady -> MxM array (absolute temperature).
       Accepts either Kelvin or Celsius; converts to Celsius if mean>200."""
    vals = []
    with open(path,'r') as f:
        for line in f:
            line=line.strip()
            if not line: continue
            parts=line.split()
            if len(parts)<2: continue
            try:
                _idx=int(parts[0]); v=float(parts[1])
                vals.append(v)
            except:
                continue
    arr = np.array(vals, dtype=np.float64)
    n = arr.size
    m = int(round(np.sqrt(n)))
    if m*m != n:
        raise ValueError(f"[grid.steady] grid size not square: n={n}")
    arr2 = arr.reshape(m,m)
    if arr2.mean() > 200:  # heuristic: Kelvin -> Celsius
        arr2 = arr2 - 273.15
    # Flip y-axis: grid.steady uses top-left origin, FLP uses bottom-left origin
    arr2 = np.flipud(arr2)
    return arr2

def load_ptrace(ptrace_path):
    with open(ptrace_path, "r") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    header = lines[0].split()
    block_names = header
    data = []
    for ln in lines[1:]:
        vals = [float(x) for x in ln.split()]
        if len(vals) == len(block_names) + 1:
            vals = vals[1:]  # drop leading time if present
        data.append(vals)
    power = np.array(data, dtype=np.float64)  # [T, B]
    return block_names, power, None

def load_flp_blocks(flp_path):
    """Return list of blocks as tuples (name,x,y,w,h) and chip size (W,H)."""
    blocks = []
    chip_w = 0.0
    chip_h = 0.0
    with open(flp_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"): continue
            parts = line.split()
            # Expect: name width height leftx bottomy ... (others ignored)
            if len(parts) < 5: continue
            name = parts[0]
            w = float(parts[1]); h=float(parts[2]); x=float(parts[3]); y=float(parts[4])
            blocks.append((name,x,y,w,h))
            chip_w = max(chip_w, x + w)
            chip_h = max(chip_h, y + h)
    return blocks, chip_w, chip_h

def make_block_power_vector(blocks, block_names_ptrace, power_row):
    idx = {name: i for i, name in enumerate(block_names_ptrace)}
    vec = np.zeros(len(blocks), dtype=np.float64)
    for j, (name, x,y,w,h) in enumerate(blocks):
        vec[j] = power_row[idx[name]] if name in idx else 0.0
    return vec

def rasterize_layer(blocks, block_power, M, chip_w, chip_h):
    dx = chip_w / M
    dy = chip_h / M
    power_map = np.zeros((M, M), dtype=np.float64)
    for (name,x,y,w,h), p in zip(blocks, block_power):
        if p == 0.0: continue
        x0 = int(np.floor(x / dx)); y0 = int(np.floor(y / dy))
        x1 = int(np.ceil((x + w) / dx)); y1 = int(np.ceil((y + h) / dy))
        x0 = max(0, min(M, x0)); y0 = max(0, min(M, y0))
        x1 = max(0, min(M, x1)); y1 = max(0, min(M, y1))
        if x1 <= x0 or y1 <= y0: continue
        area = w*h
        if area <= 0: continue
        pdens = p / area  # W/m^2
        power_map[y0:y1, x0:x1] += pdens
    return power_map

def pad_reflect(arr, p):
    if p <= 0:
        return arr
    return np.pad(arr, ((p,p),(p,p)), mode='reflect')

def pad_layers_reflect(layers, p):
    if p <= 0:
        return layers
    return [pad_reflect(L, p) for L in layers]

def crop_center(arr, M, p):
    if p <= 0:
        return arr
    return arr[p:p+M, p:p+M]

def find_flp_paths(root, base):
    """Return 6 flp paths for layers 0..5; tolerate minor name variants."""
    candidates = [
        os.path.join(root, f"{base}L0_Substrate.flp"),
        os.path.join(root, f"{base}L1_C4Layer.flp"),
        os.path.join(root, f"{base}L2_Interposer.flp"),
        os.path.join(root, f"{base}L3_UbumpLayer.flp"),
        os.path.join(root, f"{base}L4_ChipLayer.flp"),
        os.path.join(root, f"{base}L5_TIM.flp"),
    ]
    # fallbacks
    if not os.path.exists(candidates[3]):
        alt = os.path.join(root, f"{base}L3.flp")
        if os.path.exists(alt): candidates[3]=alt
    if not os.path.exists(candidates[4]):
        alt = os.path.join(root, f"{base}L4.flp")
        if os.path.exists(alt): candidates[4]=alt
    if not all(os.path.exists(p) for p in candidates):
        missing = [os.path.basename(p) for p in candidates if not os.path.exists(p)]
        raise FileNotFoundError(f"Missing FLPs for '{base}': {missing}")
    return candidates

def build_P_layers(root, base, block_names, power_row, M):
    """Rasterize 6-layer power maps for sample 'base'."""
    flp_paths = find_flp_paths(root, base)
    P_layers = []
    for fp in flp_paths:
        blocks, cw, ch = load_flp_blocks(fp)
        vec = make_block_power_vector(blocks, block_names, power_row)
        Pmap = rasterize_layer(blocks, vec, M, cw, ch)
        P_layers.append(Pmap)
    return P_layers

def list_sample_ids(root):
    names = "\n".join(os.listdir(root))
    ids = sorted(set(int(m.group(1)) for m in re.finditer(r"gen_dataset_(\d+)\.", names)))
    return ids

# --------------------------- Training & Prediction ---------------------------

def train_target_layer_kernels_rr(P_layers_list, T_i_list, ridge=1e-3, beta=0.0):
    """Frequency-domain ridge regression to learn {G_{4<-l}}_{l=0..5} from samples,
       with optional leakage beta considered *during training*.

       Model per frequency point (single target layer i=4):
         y_s = T_hat[s]
         A_s = [P_hat[s, l] for l in 0..5]
         We solve (A_s + beta * y_s * e_i^T) g = y_s  in LS sense across samples.
       This comes from: y = (A g) / (1 - beta g_i)  =>  (A + beta y e_i^T) g = y.
    """
    S = len(P_layers_list)
    L = len(P_layers_list[0])
    M, N = P_layers_list[0][0].shape
    Kshape = (M, N//2+1)

    # FFTs
    P_hat = [[np.fft.rfft2(P_layers_list[s][l]) for l in range(L)] for s in range(S)]
    T_hat = [np.fft.rfft2(T_i_list[s]) for s in range(S)]

    G_il_hat = [np.zeros(Kshape, dtype=np.complex128) for _ in range(L)]
    eye = np.eye(L, dtype=np.complex128)
    i_self = TARGET_LAYER_IDX  # 4

    for ky in range(Kshape[0]):
        for kx in range(Kshape[1]):
            # Build A (S x L) and y (S,)
            A = np.zeros((S, L), dtype=np.complex128)
            for s in range(S):
                for l in range(L):
                    A[s, l] = P_hat[s][l][ky, kx]
            y = np.array([T_hat[s][ky, kx] for s in range(S)], dtype=np.complex128)

            if beta != 0.0:
                # A' = A + beta * y * e_i^T  (i-th column plus= beta*y)
                A[:, i_self] = A[:, i_self] + beta * y

            Ah = A.conj().T
            AhA = Ah @ A + ridge * eye
            Ahy = Ah @ y
            try:
                g = np.linalg.solve(AhA, Ahy)
            except np.linalg.LinAlgError:
                g = np.linalg.pinv(AhA) @ Ahy

            for l in range(L):
                G_il_hat[l][ky, kx] = g[l]

    G_il = [np.fft.irfft2(G_il_hat[l], s=(M, N)) for l in range(L)]
    return G_il

def predict_target_layer(G_il, P_layers, beta_i=0.0):
    """One-shot prediction for Layer-4 with optional leakage beta_i.
       P_layers must have the same spatial shape as G_il[k]."""
    Ghat = [np.fft.rfft2(G) for G in G_il]
    Ph = [np.fft.rfft2(P) for P in P_layers]
    dThat = np.zeros_like(Ghat[0])
    for l in range(len(G_il)):
        dThat += Ghat[l] * Ph[l]
    if beta_i != 0.0:
        Ghat_self = Ghat[TARGET_LAYER_IDX]
        denom = (1.0 - beta_i * Ghat_self)
        denom = np.where(np.abs(denom) < 1e-12, 1e-12 + 0j, denom)
        dThat = dThat / denom
    dT = np.fft.irfft2(dThat, s=G_il[0].shape)
    return dT

# --------------------------- Plotting & Metrics ---------------------------

def tri_panel(gt, pred, out_path, title_left="GT", title_right="Pred", cbar_label="°C"):
    vmin = min(gt.min(), pred.min())
    vmax = max(gt.max(), pred.max())
    fig, axes = plt.subplots(1, 2, figsize=(8,3.5), constrained_layout=True)
    im0 = axes[0].imshow(gt, origin='lower', vmin=vmin, vmax=vmax)
    axes[0].set_title(title_left); axes[0].axis('off')
    im1 = axes[1].imshow(pred, origin='lower', vmin=vmin, vmax=vmax)
    axes[1].set_title(title_right); axes[1].axis('off')
    cbar = fig.colorbar(im1, ax=axes.ravel().tolist(), shrink=0.9)
    cbar.set_label(cbar_label)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)

def plot_gt_pred(gt, pred, out_path, title_left="GT", title_right="Pred", cbar_label="°C"):
    tri_panel(gt, pred, out_path, title_left=title_left, title_right=title_right, cbar_label=cbar_label)

def compute_metrics(T_pred_abs, T_gt_abs, eps=1e-6):
    """Return dict with MAE, RMSE, MAPE, CORR for absolute temperature maps."""
    err = T_pred_abs - T_gt_abs
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    denom = np.maximum(eps, np.abs(T_gt_abs))
    mape = float(np.mean(np.abs(err) / denom))
    a = T_pred_abs.ravel().astype(np.float64)
    b = T_gt_abs.ravel().astype(np.float64)
    if a.std() < eps or b.std() < eps:
        corr = float('nan')
    else:
        corr = float(np.corrcoef(a, b)[0,1])
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape, "CORR": corr}

# --------------------------- Beta tuning ---------------------------

def beta_grid_default():
    # Include 0 and a logspace from 1e-9 to 1e-5 (21 points)
    grid = [0.0]
    grid += list(np.logspace(-9, -5, 21))
    return grid

def evaluate_mae_for_ids(G, ids, root, block_names, power_row, T_amb, M, beta, pad_pixels=0, pad_mode='reflect'):
    maes = []
    for sid in ids:
        base = f"gen_dataset_{sid}"
        grid = os.path.join(root, f"{base}.grid.steady")
        P_layers = build_P_layers(root, base, block_names, power_row, M)
        if pad_mode == 'reflect' and pad_pixels>0:
            P_layers = pad_layers_reflect(P_layers, pad_pixels)
        dT_pred_pad = predict_target_layer(G, P_layers, beta_i=beta)
        T_pred_abs_pad = T_amb + dT_pred_pad
        T_pred_abs = crop_center(T_pred_abs_pad, M, pad_pixels)
        T_gt_abs   = parse_grid_steady_to_array(grid)
        mae = float(np.mean(np.abs(T_pred_abs - T_gt_abs)))
        maes.append(mae)
    return float(np.mean(maes)), maes

def cmd_tune(args):
    """
    Train kernels on --train ids, then sweep beta over a default grid (or user-provided)
    and evaluate MAE on --val ids; pick the best beta. Retrains kernels for each beta.
    """
    root = args.data
    T_amb = args.amb
    M = args.M
    ridge = args.ridge
    outtxt = args.outtxt

    # parse id ranges
    def parse_idspan(span):
        ids = []
        for tok in span.split(","):
            tok = tok.strip()
            if "-" in tok:
                a,b = tok.split("-")
                ids.extend(list(range(int(a), int(b)+1)))
            else:
                ids.append(int(tok))
        return sorted(set(ids))

    train_ids = parse_idspan(args.train)
    val_ids   = parse_idspan(args.val)
    print(f"[tune] train={train_ids}  val={val_ids}")
    pad_pixels = getattr(args, 'pad_pixels', 0)
    pad_mode = getattr(args, 'pad_mode', 'reflect')

    # fixed power from first train id (or override)
    sid_p = train_ids[0]
    ptrace_path = os.path.join(root, f"gen_dataset_{sid_p}.ptrace")
    block_names, Pmat, _ = load_ptrace(ptrace_path)
    power_row = Pmat[0]

    # build train sets
    P_tr, T_tr = [], []
    for sid in train_ids:
        base = f"gen_dataset_{sid}"
        grid = os.path.join(root, f"{base}.grid.steady")
        P_layers = build_P_layers(root, base, block_names, power_row, M)
        T_abs = parse_grid_steady_to_array(grid)
        if T_abs.shape != (M, M):
            raise ValueError(f"[tune] label {grid} shape {T_abs.shape} != ({M},{M})")
        if pad_mode == 'reflect' and pad_pixels>0:
            P_layers = pad_layers_reflect(P_layers, pad_pixels)
            T_dt = pad_reflect(T_abs - T_amb, pad_pixels)
        else:
            T_dt = T_abs - T_amb
        P_tr.append(P_layers); T_tr.append(T_dt)

    # build beta grid (default or user-provided logspace)
    if args.grid and args.grid.startswith("log:"):
        try:
            _, smin, smax, scount = args.grid.split(":")
            bmin = float(smin); bmax = float(smax); n = int(scount)
            grid = [0.0] + list(np.logspace(np.log10(bmin), np.log10(bmax), n))
        except Exception as e:
            print(f"[tune] bad --grid format, using default. error={e}")
            grid = beta_grid_default()
    else:
        grid = beta_grid_default()

    # evaluate each beta (retrain per beta)
    rows = []
    best_beta = None
    best_mae = float("inf")
    for b in grid:
        G_b = train_target_layer_kernels_rr(P_tr, T_tr, ridge=ridge, beta=b)
        mean_mae, maes = evaluate_mae_for_ids(G_b, val_ids, root, block_names, power_row, T_amb, M, beta=b, pad_pixels=pad_pixels, pad_mode=pad_mode)
        rows.append((b, mean_mae))
        print(f"[tune] beta={b:.3e}  val_mean_MAE={mean_mae:.4f} °C")
        if mean_mae < best_mae:
            best_mae = mean_mae
            best_beta = b

    # Save best kernels
    best_kern_path = outtxt.replace('.tsv','_best_kernels.npz').replace('.txt','_best_kernels.npz')
    G_best = train_target_layer_kernels_rr(P_tr, T_tr, ridge=ridge, beta=best_beta)
    np.savez(best_kern_path, **{f"G_4_from_{l}": G_best[l] for l in range(6)})
    print(f"[tune] saved best-beta kernels -> {best_kern_path}")

    # write summary
    with open(outtxt, "w") as f:
        f.write("# beta, val_mean_MAE_C\n")
        for b, m in rows:
            f.write(f"{b:.9e}, {m:.6f}\n")
        f.write(f"\n# best_beta={best_beta:.9e}, best_val_mean_MAE_C={best_mae:.6f}\n")
        f.write(f"# best_kernels={best_kern_path}\n")
    print(f"[tune] best_beta={best_beta:.3e} (val_mean_MAE={best_mae:.4f} °C) -> saved to {outtxt}")

# --------------------------- CLI commands ---------------------------

def cmd_train(args):
    root = args.data
    T_amb = args.amb
    M = args.M
    ridge = args.ridge
    beta = getattr(args, 'beta', 0.0)
    pad_pixels = getattr(args, 'pad_pixels', 0)
    pad_mode = getattr(args, 'pad_mode', 'reflect')

    ids = list_sample_ids(root)
    if not ids:
        raise RuntimeError("No samples found.")
    print(f"[train] found {len(ids)} samples: {ids}")

    # Use first sample's ptrace for the fixed power vector (or override via --ptrace_sid)
    sid_p = ids[0] if args.ptrace_sid is None else args.ptrace_sid
    ptrace_path = os.path.join(root, f"gen_dataset_{sid_p}.ptrace")
    block_names, Pmat, _ = load_ptrace(ptrace_path)
    power_row = Pmat[0]
    print(f"[train] using ptrace row from sample {sid_p} ({os.path.basename(ptrace_path)})")

    P_layers_list, T_i_list = [], []
    for sid in ids:
        base = f"gen_dataset_{sid}"
        grid_path = os.path.join(root, f"{base}.grid.steady")
        if not os.path.exists(grid_path):
            print(f"[train] skip {sid}: missing {base}.grid.steady"); continue
        P_layers = build_P_layers(root, base, block_names, power_row, M)
        T_abs = parse_grid_steady_to_array(grid_path)
        if T_abs.shape != (M, M):
            raise ValueError(f"[train] label {grid_path} shape {T_abs.shape} != ({M},{M})")
        if pad_mode == 'reflect' and pad_pixels>0:
            P_layers = pad_layers_reflect(P_layers, pad_pixels)
            T_dt = pad_reflect(T_abs - T_amb, pad_pixels)
        else:
            T_dt = T_abs - T_amb
        P_layers_list.append(P_layers)
        T_i_list.append(T_dt)

    print(f"[train] training on {len(P_layers_list)} samples with ridge={ridge}, beta={beta}, pad={pad_pixels} ...")
    G_i_from_l = train_target_layer_kernels_rr(P_layers_list, T_i_list, ridge=ridge, beta=beta)
    np.savez(args.out, **{f"G_4_from_{l}": G_i_from_l[l] for l in range(6)})
    print(f"[train] saved kernels to: {args.out}")

def load_kernels(npz_path):
    data = np.load(npz_path)
    G = [data[f"G_4_from_{l}"] for l in range(6)]
    return G

def cmd_predict(args):
    root = args.data
    T_amb = args.amb
    M = args.M
    sid = args.sid
    beta = args.beta
    G = load_kernels(args.kern)
    pad_pixels = getattr(args, 'pad_pixels', 0)
    pad_mode = getattr(args, 'pad_mode', 'reflect')

    # Use sid's ptrace as fixed power
    ptrace_path = os.path.join(root, f"gen_dataset_{sid}.ptrace")
    block_names, Pmat, _ = load_ptrace(ptrace_path)
    power_row = Pmat[0]

    base = f"gen_dataset_{sid}"
    P_layers = build_P_layers(root, base, block_names, power_row, M)
    if pad_mode == 'reflect' and pad_pixels>0:
        P_layers = pad_layers_reflect(P_layers, pad_pixels)

    dT_pred_pad = predict_target_layer(G, P_layers, beta_i=beta)
    T_pred_abs_pad = T_amb + dT_pred_pad
    dT_pred = crop_center(dT_pred_pad, M, pad_pixels)
    T_pred_abs = crop_center(T_pred_abs_pad, M, pad_pixels)

    outdir = args.outdir
    os.makedirs(outdir, exist_ok=True)
    np.save(os.path.join(outdir, f"pred_dT_layer4_sid{sid}.npy"), dT_pred)
    np.save(os.path.join(outdir, f"pred_T_layer4_abs_sid{sid}.npy"), T_pred_abs)
    print(f"[predict] saved predictions to {outdir} (beta={beta}, pad={pad_pixels})")

def cmd_eval(args):
    root = args.data
    T_amb = args.amb
    M = args.M
    figdir = args.figdir
    beta = args.beta  # used for both training and inference
    os.makedirs(figdir, exist_ok=True)
    pad_pixels = getattr(args, 'pad_pixels', 0)
    pad_mode = getattr(args, 'pad_mode', 'reflect')

    # parse train/test ids
    def parse_idspan(span):
        # e.g., "0-11,13,14"
        ids = []
        for tok in span.split(","):
            tok = tok.strip()
            if "-" in tok:
                a,b = tok.split("-")
                ids.extend(list(range(int(a), int(b)+1)))
            else:
                ids.append(int(tok))
        return sorted(set(ids))

    train_ids = parse_idspan(args.train)
    test_ids  = parse_idspan(args.test)
    print(f"[eval] train={train_ids}  test={test_ids}  beta={beta}  pad={pad_pixels}")

    # fixed power from first train id (or override)
    sid_p = train_ids[0]
    ptrace_path = os.path.join(root, f"gen_dataset_{sid_p}.ptrace")
    block_names, Pmat, _ = load_ptrace(ptrace_path)
    power_row = Pmat[0]

    # build train sets
    P_tr, T_tr = [], []
    for sid in train_ids:
        base = f"gen_dataset_{sid}"
        grid = os.path.join(root, f"{base}.grid.steady")
        P_layers = build_P_layers(root, base, block_names, power_row, M)
        T_abs = parse_grid_steady_to_array(grid)
        if T_abs.shape != (M, M):
            raise ValueError(f"[eval] label {grid} shape {T_abs.shape} != ({M},{M})")
        if pad_mode == 'reflect' and pad_pixels>0:
            P_layers = pad_layers_reflect(P_layers, pad_pixels)
            T_dt = pad_reflect(T_abs - T_amb, pad_pixels)
        else:
            T_dt = T_abs - T_amb
        P_tr.append(P_layers); T_tr.append(T_dt)

    # train with beta
    G = train_target_layer_kernels_rr(P_tr, T_tr, ridge=args.ridge, beta=beta)
    np.savez(os.path.join(figdir, "trained_eval_G.npz"), **{f"G_4_from_{l}": G[l] for l in range(6)})

    # test and visualize
    maes = []
    metrics_rows = []  # list of (sid, MAE, RMSE, MAPE, CORR)
    for sid in test_ids:
        base = f"gen_dataset_{sid}"
        grid = os.path.join(root, f"{base}.grid.steady")
        P_layers = build_P_layers(root, base, block_names, power_row, M)
        if pad_mode == 'reflect' and pad_pixels>0:
            P_layers = pad_layers_reflect(P_layers, pad_pixels)
        dT_pred_pad = predict_target_layer(G, P_layers, beta_i=beta)
        T_pred_abs_pad = T_amb + dT_pred_pad
        T_pred_abs = crop_center(T_pred_abs_pad, M, pad_pixels)
        dT_pred = crop_center(dT_pred_pad, M, pad_pixels)
        T_gt_abs   = parse_grid_steady_to_array(grid)
        err = T_pred_abs - T_gt_abs
        m = compute_metrics(T_pred_abs, T_gt_abs)
        maes.append(m["MAE"])
        metrics_rows.append((sid, m["MAE"], m["RMSE"], m["MAPE"], m["CORR"]))

        # Combined side-by-side GT vs Pred plot
        out_comb = os.path.join(figdir, f"sid{sid}_gt_pred.png")
        plot_gt_pred(T_gt_abs, T_pred_abs, out_comb, title_left=f"GT (sid={sid})", title_right=f"Pred (sid={sid})")
        # Also error map
        plt.figure(figsize=(4,3))
        plt.imshow(err, origin='lower')
        plt.title(f"Error (sid={sid})")
        plt.axis('off'); plt.colorbar(label="°C"); plt.tight_layout()
        plt.savefig(os.path.join(figdir, f"sid{sid}_err.png"), dpi=220)
        plt.close()

    # Save metrics CSV
    import csv
    csv_path = os.path.join(figdir, "metrics_eval.csv")
    with open(csv_path, "w", newline="") as fcsv:
        w = csv.writer(fcsv)
        w.writerow(["sid", "MAE_C", "RMSE_C", "MAPE", "CORR"])
        for row in metrics_rows:
            w.writerow(row)
        # Append mean row
        if metrics_rows:
            mean_mae = float(np.mean([r[1] for r in metrics_rows]))
            mean_rmse = float(np.mean([r[2] for r in metrics_rows]))
            mean_mape = float(np.mean([r[3] for r in metrics_rows]))
            mean_corr = float(np.nanmean([r[4] for r in metrics_rows]))
            w.writerow(["mean", mean_mae, mean_rmse, mean_mape, mean_corr])

    print(f"[eval] Metrics saved to {csv_path}")
    print(f"[eval] Mean MAE={mean_mae:.3f} °C, RMSE={mean_rmse:.3f} °C, MAPE={mean_mape:.4f}, CORR={mean_corr:.4f}")

def cmd_plot(args):
    """Make a single GT-vs-Pred comparison image for a given sample id and kernels (with beta)."""
    root = args.data
    T_amb = args.amb
    M = args.M
    sid = args.sid
    beta = args.beta
    out = args.out

    G = load_kernels(args.kern)
    pad_pixels = getattr(args, 'pad_pixels', 0)
    pad_mode = getattr(args, 'pad_mode', 'reflect')

    # Build P and load GT
    ptrace_path = os.path.join(root, f"gen_dataset_{sid}.ptrace")
    block_names, Pmat, _ = load_ptrace(ptrace_path)
    power_row = Pmat[0]

    base = f"gen_dataset_{sid}"
    grid = os.path.join(root, f"{base}.grid.steady")
    T_gt_abs = parse_grid_steady_to_array(grid)

    P_layers = build_P_layers(root, base, block_names, power_row, M)
    if pad_mode == 'reflect' and pad_pixels>0:
        P_layers = pad_layers_reflect(P_layers, pad_pixels)
    dT_pred_pad = predict_target_layer(G, P_layers, beta_i=beta)
    T_pred_abs_pad = T_amb + dT_pred_pad
    T_pred_abs = crop_center(T_pred_abs_pad, M, pad_pixels)

    os.makedirs(os.path.dirname(out), exist_ok=True)
    plot_gt_pred(T_gt_abs, T_pred_abs, out, title_left=f"GT (sid={sid})", title_right=f"Pred (sid={sid})")
    print(f"[plot] saved GT-vs-Pred figure to: {out} (beta={beta}, pad={pad_pixels})")

def cmd_auto(args):
    """
    One-click pipeline:
      1) Train kernels on --train ids (beta-aware).
      2) Tune beta on --val ids (retrain per beta).
      3) Evaluate on --test ids with best beta; save figs and summary.
    Artifacts:
      - Kernels: <figdir>/auto_G_layer4.npz (or --kern_out)
      - Beta sweep table: <figdir>/auto_beta_sweep.tsv
      - GT-vs-Pred and Error figures per test id in <figdir>/
      - Summary: <figdir>/auto_summary.txt
    """
    root = args.data
    T_amb = args.amb
    M = args.M
    ridge = args.ridge
    figdir = args.figdir
    os.makedirs(figdir, exist_ok=True)
    pad_pixels = getattr(args, 'pad_pixels', 0)
    pad_mode = getattr(args, 'pad_mode', 'reflect')

    # helpers
    def parse_idspan(span):
        ids = []
        for tok in span.split(","):
            tok = tok.strip()
            if "-" in tok:
                a,b = tok.split("-")
                ids.extend(list(range(int(a), int(b)+1)))
            else:
                ids.append(int(tok))
        return sorted(set(ids))

    train_ids = parse_idspan(args.train)
    val_ids   = parse_idspan(args.val)
    test_ids  = parse_idspan(args.test)

    # fixed power: choose from --ptrace_sid or default to first train id
    sid_p = train_ids[0] if args.ptrace_sid is None else args.ptrace_sid
    ptrace_path = os.path.join(root, f"gen_dataset_{sid_p}.ptrace")
    block_names, Pmat, _ = load_ptrace(ptrace_path)
    power_row = Pmat[0]

    # ---- Prepare train tensors
    P_tr, T_tr = [], []
    for sid in train_ids:
        base = f"gen_dataset_{sid}"
        grid = os.path.join(root, f"{base}.grid.steady")
        P_layers = build_P_layers(root, base, block_names, power_row, M)
        T_abs = parse_grid_steady_to_array(grid)
        if T_abs.shape != (M, M):
            raise ValueError(f"[auto] label {grid} shape {T_abs.shape} != ({M},{M})")
        if pad_mode == 'reflect' and pad_pixels>0:
            P_layers = pad_layers_reflect(P_layers, pad_pixels)
            T_dt = pad_reflect(T_abs - T_amb, pad_pixels)
        else:
            T_dt = T_abs - T_amb
        P_tr.append(P_layers); T_tr.append(T_dt)

    # ---- Tune beta on val_ids (retrain per beta)
    if args.grid and args.grid.startswith("log:"):
        try:
            _, smin, smax, scount = args.grid.split(":")
            bmin = float(smin); bmax = float(smax); n = int(scount)
            beta_grid = [0.0] + list(np.logspace(np.log10(bmin), np.log10(bmax), n))
        except Exception as e:
            print(f"[auto] bad --grid format, using default. error={e}")
            beta_grid = [0.0] + list(np.logspace(-9, -5, 21))
    else:
        beta_grid = [0.0] + list(np.logspace(-9, -5, 21))

    sweep_path = os.path.join(figdir, "auto_beta_sweep.tsv")
    best_beta = None
    best_mae = float("inf")
    best_kernels = None
    with open(sweep_path, "w") as f:
        f.write("# beta\tval_mean_MAE_C\n")
        for b in beta_grid:
            G_b = train_target_layer_kernels_rr(P_tr, T_tr, ridge=ridge, beta=b)
            mean_mae, _ = evaluate_mae_for_ids(G_b, val_ids, root, block_names, power_row, T_amb, M, beta=b, pad_pixels=pad_pixels, pad_mode=pad_mode)
            f.write(f"{b:.9e}\t{mean_mae:.6f}\n")
            print(f"[auto] beta={b:.3e}  val_mean_MAE={mean_mae:.4f} °C")
            if mean_mae < best_mae:
                best_mae = mean_mae
                best_beta = b
                best_kernels = G_b
    print(f"[auto] best_beta={best_beta:.3e} (val_mean_MAE={best_mae:.4f} °C) -> {sweep_path}")

    # Save best kernels
    kern_path = args.kern_out if args.kern_out else os.path.join(figdir, "auto_G_layer4.npz")
    np.savez(kern_path, **{f"G_4_from_{l}": best_kernels[l] for l in range(6)})
    print(f"[auto] saved best kernels -> {kern_path}")

    # ---- Evaluate on test_ids with best_beta
    metrics_rows = []
    for sid in test_ids:
        base = f"gen_dataset_{sid}"
        grid = os.path.join(root, f"{base}.grid.steady")
        P_layers = build_P_layers(root, base, block_names, power_row, M)
        if pad_mode == 'reflect' and pad_pixels>0:
            P_layers = pad_layers_reflect(P_layers, pad_pixels)
        dT_pred_pad = predict_target_layer(best_kernels, P_layers, beta_i=best_beta)
        T_pred_abs_pad = T_amb + dT_pred_pad
        T_pred_abs = crop_center(T_pred_abs_pad, M, pad_pixels)
        T_gt_abs   = parse_grid_steady_to_array(grid)
        err = T_pred_abs - T_gt_abs
        m = compute_metrics(T_pred_abs, T_gt_abs)
        metrics_rows.append((sid, m["MAE"], m["RMSE"], m["MAPE"], m["CORR"]))

        out_comb = os.path.join(figdir, f"sid{sid}_gt_pred.png")
        plot_gt_pred(T_gt_abs, T_pred_abs, out_comb, title_left=f"GT (sid={sid})", title_right=f"Pred (sid={sid})")
        plt.figure(figsize=(4,3))
        plt.imshow(err, origin='lower')
        plt.title(f"Error (sid={sid})")
        plt.axis('off'); plt.colorbar(label="°C"); plt.tight_layout()
        plt.savefig(os.path.join(figdir, f"sid{sid}_err.png"), dpi=220)
        plt.close()

    # Save metrics CSV
    import csv
    csv_path = os.path.join(figdir, "metrics_auto_test.csv")
    with open(csv_path, "w", newline="") as fcsv:
        w = csv.writer(fcsv)
        w.writerow(["sid", "MAE_C", "RMSE_C", "MAPE", "CORR"])
        for row in metrics_rows:
            w.writerow(row)
        if metrics_rows:
            mean_mae = float(np.mean([r[1] for r in metrics_rows]))
            mean_rmse = float(np.mean([r[2] for r in metrics_rows]))
            mean_mape = float(np.mean([r[3] for r in metrics_rows]))
            mean_corr = float(np.nanmean([r[4] for r in metrics_rows]))
            w.writerow(["mean", mean_mae, mean_rmse, mean_mape, mean_corr])

    # ---- Summary
    summary_path = os.path.join(figdir, "auto_summary.txt")
    with open(summary_path, "w") as f:
        f.write(f"train_ids={train_ids}\n")
        f.write(f"val_ids={val_ids}\n")
        f.write(f"test_ids={test_ids}\n")
        f.write(f"ridge={ridge}\n")
        f.write(f"best_beta={best_beta:.9e}\n")
        f.write("test_mean: MAE={:.6f} °C, RMSE={:.6f} °C, MAPE={:.6f}, CORR={:.6f}\n".format(mean_mae, mean_rmse, mean_mape, mean_corr))
        f.write(f"kernels={kern_path}\n")
        f.write(f"beta_sweep={sweep_path}\n")
        f.write(f"metrics_csv={csv_path}\n")
    print(f"[auto] metrics saved to {csv_path}")
    print(f"[auto] Mean MAE={mean_mae:.3f} °C, RMSE={mean_rmse:.3f} °C, MAPE={mean_mape:.4f}, CORR={mean_corr:.4f}")
    print(f"[auto] summary -> {summary_path}")

# --------------------------- CLI ---------------------------

def build_argparser():
    p = argparse.ArgumentParser(description="Layer-4 (Chip) fast thermal kernels: train/predict/eval/plot/tune/auto (beta-aware + mirror padding)")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_tr = sub.add_parser("train", help="Train kernels using all available samples (beta-aware)")
    p_tr.add_argument("--data", required=True, help="Dataset directory")
    p_tr.add_argument("--amb", type=float, default=45.0, help="Ambient temperature (°C)")
    p_tr.add_argument("--M", type=int, default=128, help="Grid resolution (MxM)")
    p_tr.add_argument("--ridge", type=float, default=1e-3, help="Ridge regularization")
    p_tr.add_argument("--beta", type=float, default=0.0, help="Leakage coefficient used during *training*")
    p_tr.add_argument("--ptrace_sid", type=int, default=None, help="Which sample id provides ptrace (default: first found)")
    p_tr.add_argument("--pad_mode", choices=["none","reflect"], default="reflect", help="Padding mode for FFT (default: reflect)")
    p_tr.add_argument("--pad_pixels", type=int, default=0, help="Mirror padding pixels on each side before FFT (0=off)")
    p_tr.add_argument("--out", required=True, help="Output npz for kernels")
    p_tr.set_defaults(func=cmd_train)

    p_pd = sub.add_parser("predict", help="Predict Layer-4 for a single sample id")
    p_pd.add_argument("--data", required=True)
    p_pd.add_argument("--amb", type=float, default=45.0)
    p_pd.add_argument("--M", type=int, default=128)
    p_pd.add_argument("--kern", required=True, help="Trained kernels npz")
    p_pd.add_argument("--sid", type=int, required=True, help="Sample id to predict")
    p_pd.add_argument("--outdir", required=True, help="Where to save npy predictions")
    p_pd.add_argument("--beta", type=float, default=0.0, help="Leakage linearization coefficient for Layer-4 during inference")
    p_pd.add_argument("--pad_mode", choices=["none","reflect"], default="reflect", help="Padding mode for FFT (default: reflect)")
    p_pd.add_argument("--pad_pixels", type=int, default=0, help="Mirror padding pixels on each side before FFT (0=off)")
    p_pd.set_defaults(func=cmd_predict)

    p_ev = sub.add_parser("eval", help="Train on a split and evaluate on another split (with GT vs Pred figures, beta-aware training)")
    p_ev.add_argument("--data", required=True)
    p_ev.add_argument("--amb", type=float, default=45.0)
    p_ev.add_argument("--M", type=int, default=128)
    p_ev.add_argument("--ridge", type=float, default=1e-3)
    p_ev.add_argument("--train", required=True, help="Train ids, e.g., 0-11,13")
    p_ev.add_argument("--test", required=True, help="Test ids, e.g., 12-14")
    p_ev.add_argument("--figdir", required=True, help="Directory to save figures and trained kernels")
    p_ev.add_argument("--beta", type=float, default=0.0, help="Leakage coefficient used for both training and inference")
    p_ev.add_argument("--pad_mode", choices=["none","reflect"], default="reflect", help="Padding mode for FFT (default: reflect)")
    p_ev.add_argument("--pad_pixels", type=int, default=0, help="Mirror padding pixels on each side before FFT (0=off)")
    p_ev.set_defaults(func=cmd_eval)

    p_pl = sub.add_parser("plot", help="Make a single GT-vs-Pred comparison figure for a sample id")
    p_pl.add_argument("--data", required=True)
    p_pl.add_argument("--amb", type=float, default=45.0)
    p_pl.add_argument("--M", type=int, default=128)
    p_pl.add_argument("--kern", required=True, help="Trained kernels npz")
    p_pl.add_argument("--sid", type=int, required=True, help="Sample id to plot")
    p_pl.add_argument("--beta", type=float, default=0.0, help="Leakage coefficient for Layer-4 during inference")
    p_pl.add_argument("--pad_mode", choices=["none","reflect"], default="reflect", help="Padding mode for FFT (default: reflect)")
    p_pl.add_argument("--pad_pixels", type=int, default=0, help="Mirror padding pixels on each side before FFT (0=off)")
    p_pl.add_argument("--out", required=True, help="Output image path (e.g., /tmp/sid3_gt_pred.png)")
    p_pl.set_defaults(func=cmd_plot)

    p_tb = sub.add_parser("tune", help="Tune beta on a validation split (sweep, beta-aware training per grid point)")
    p_tb.add_argument("--data", required=True)
    p_tb.add_argument("--amb", type=float, default=45.0)
    p_tb.add_argument("--M", type=int, default=128)
    p_tb.add_argument("--ridge", type=float, default=1e-3)
    p_tb.add_argument("--train", required=True, help="Train ids, e.g., 0-9,11")
    p_tb.add_argument("--val",   required=True, help="Validation ids, e.g., 10,12-14")
    p_tb.add_argument("--grid", default=None, help="Optional: log:min:max:count (e.g., log:1e-9:1e-5:21)")
    p_tb.add_argument("--pad_mode", choices=["none","reflect"], default="reflect", help="Padding mode for FFT (default: reflect)")
    p_tb.add_argument("--pad_pixels", type=int, default=0, help="Mirror padding pixels on each side before FFT (0=off)")
    p_tb.add_argument("--outtxt", required=True, help="Where to save the beta sweep table")
    p_tb.set_defaults(func=cmd_tune)

    p_aut = sub.add_parser("auto", help="Train -> Tune beta -> Evaluate; one-click pipeline (beta-aware training)")
    p_aut.add_argument("--data", required=True)
    p_aut.add_argument("--amb", type=float, default=45.0)
    p_aut.add_argument("--M", type=int, default=128)
    p_aut.add_argument("--ridge", type=float, default=1e-3)
    p_aut.add_argument("--train", required=True, help="Train ids, e.g., 0-8")
    p_aut.add_argument("--val",   required=True, help="Validation ids, e.g., 9-11")
    p_aut.add_argument("--test",  required=True, help="Test ids, e.g., 12-14")
    p_aut.add_argument("--grid", default=None, help="Optional: log:min:max:count for beta grid (default includes 0 and logspace 1e-9..1e-5)")
    p_aut.add_argument("--ptrace_sid", type=int, default=None, help="Which sample id provides ptrace; default: first of --train")
    p_aut.add_argument("--kern_out", default=None, help="Output path for trained kernels; default: <figdir>/auto_G_layer4.npz")
    p_aut.add_argument("--pad_mode", choices=["none","reflect"], default="reflect", help="Padding mode for FFT (default: reflect)")
    p_aut.add_argument("--pad_pixels", type=int, default=0, help="Mirror padding pixels on each side before FFT (0=off)")
    p_aut.add_argument("--figdir", required=True, help="Directory to save kernels, sweep, figs, summary")
    p_aut.set_defaults(func=cmd_auto)

    return p

def main():
    parser = build_argparser()
    args = parser.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()
