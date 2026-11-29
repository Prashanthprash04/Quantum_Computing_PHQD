"""
Circuit-removal ablation for the EPQD denoisers
================================================
Question answered: does the quantum circuit output carry information that the
decoded image actually depends on, or does the classical residual path do the work?

Every EPQD model computes   p_hat = post_proj(q(p)) + residual(p)
where q(p) is the (4 or 18)-dimensional circuit readout.  For each trained model
we re-evaluate the *same* noisy latents with the circuit output replaced by:

    full          : unchanged model (reference)
    zero          : q(p) = 0
    mean_const    : q(p) = average circuit output over all evaluated patches
    shuffled      : q(p) taken from a *different* random patch (breaks the
                    link between the circuit output and its own patch)
    residual_only : post_proj branch removed completely, p_hat = residual(p)

If PSNR barely changes under these replacements, the model does not use its
circuit.  Nothing is retrained: the trained weights in models/ are used as they are.

Usage (from the project root, after training with run_phqd.py):
    python ablation_circuit.py                       # 256 test images, 5 noise seeds
    python ablation_circuit.py --n-images 64 --seeds 0 1 2

Outputs:
    outputs/summary/ablation_circuit.json
    outputs/summary/ablation_table.tex   (LaTeX table body, paste into the paper)
"""
import argparse
import json
import os

import numpy as np
import torch

from module1_autoencoder import ConvAutoencoder, get_dataloaders, DEVICE, LATENT_CHANNELS
from module2_quantum_patch_encoding import extract_patches, PATCH_SIZE, STRIDE
from module4_classical_baselines import NOISE_STDDEV, MLPDenoiser
from module5_epqd import (EPQDDenoiser, EPQDV2Denoiser, fold_patches_spatial)

CONFIGS = [
    ("EPQD-S",   dict(n_qubits=4, n_layers=1, ansatz="basic")),
    ("EPQD-M",   dict(n_qubits=4, n_layers=2, ansatz="basic")),
    ("EPQD-L",   dict(n_qubits=4, n_layers=3, ansatz="basic")),
    ("EPQD-IQP", dict(n_qubits=4, n_layers=2, ansatz="iqp")),
]
MODES = ["full", "zero", "mean_const", "shuffled", "residual_only"]


def circuit_output(model, x):
    angles = (model.pre_proj(x) + 1.0) * (torch.pi / 2.0)
    res = model.circuit(angles, model.q_weights)
    return torch.stack(res, dim=1).float()


def forward_mode(model, x, mode, q_mean=None, gen=None):
    """Forward pass of an EPQD model with the circuit output modified."""
    q = circuit_output(model, x)
    if mode == "full":
        return model.post_proj(q) + model.residual(x)
    if mode == "zero":
        return model.post_proj(torch.zeros_like(q)) + model.residual(x)
    if mode == "mean_const":
        return model.post_proj(q_mean.expand_as(q)) + model.residual(x)
    if mode == "shuffled":
        perm = torch.randperm(q.shape[0], generator=gen).to(q.device)
        return model.post_proj(q[perm]) + model.residual(x)
    if mode == "residual_only":
        return model.residual(x)
    raise ValueError(mode)


def load(model, path):
    if not os.path.exists(path):
        return None
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    return model.to(DEVICE).eval()


def reconstruct(ae, den_fn, clean_z, noisy_z):
    patches, n_h, n_w = extract_patches(noisy_z.cpu(), PATCH_SIZE, STRIDE)
    B, NP, D = patches.shape
    out = den_fn(patches.view(B * NP, D).to(DEVICE)).view(B, NP, D)
    z_hat = fold_patches_spatial(out.cpu(), n_h, n_w, PATCH_SIZE, STRIDE,
                                 LATENT_CHANNELS).to(DEVICE)
    return ae.decoder(z_hat)


def to01(x):
    return (x.clamp(-1, 1) + 1.0) / 2.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-images", type=int, default=256)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = ap.parse_args()

    _, test_loader = get_dataloaders(args.n_images)
    imgs = next(iter(test_loader))[0][: args.n_images].to(DEVICE)

    ae = ConvAutoencoder().to(DEVICE)
    ae.load_state_dict(torch.load("models/conv_ae.pth", map_location=DEVICE))
    ae.eval()

    models = {}
    for name, cfg in CONFIGS:
        m = load(EPQDDenoiser(name, **cfg), f"models/epqd_{name}.pth")
        if m is not None:
            models[name] = m
    v2 = load(EPQDV2Denoiser(), "models/epqd_EPQD-6Q-V2.pth")
    if v2 is not None:
        models["EPQD-6Q-V2"] = v2
    mlp = load(MLPDenoiser(), "models/mlp_denoiser.pth")

    results = {}  # results[model][mode] = list of per-seed image MSE
    ref = {"noisy": [], "MLP": []}
    with torch.no_grad():
        clean_z = ae.encoder(imgs)
        target01 = to01(imgs)
        for seed in args.seeds:
            g = torch.Generator().manual_seed(seed)
            noise = torch.randn(clean_z.shape, generator=g).to(DEVICE)
            noisy_z = clean_z + NOISE_STDDEV * noise
            ref["noisy"].append(((to01(ae.decoder(noisy_z)) - target01) ** 2).mean().item())
            if mlp is not None:
                rec = reconstruct(ae, mlp, clean_z, noisy_z)
                ref["MLP"].append(((to01(rec) - target01) ** 2).mean().item())
            patches, _, _ = extract_patches(noisy_z.cpu(), PATCH_SIZE, STRIDE)
            flat = patches.reshape(-1, patches.shape[-1]).to(DEVICE)
            for name, m in models.items():
                q_mean = circuit_output(m, flat).mean(dim=0, keepdim=True)
                for mode in MODES:
                    sg = torch.Generator().manual_seed(1000 + seed)
                    fn = lambda x, m=m, mode=mode, q_mean=q_mean, sg=sg: forward_mode(
                        m, x, mode, q_mean, sg)
                    rec = reconstruct(ae, fn, clean_z, noisy_z)
                    mse = ((to01(rec) - target01) ** 2).mean().item()
                    results.setdefault(name, {}).setdefault(mode, []).append(mse)

    psnr = lambda mse: 10 * np.log10(1.0 / mse)
    summary = {"n_images": args.n_images, "seeds": args.seeds, "models": {}}
    print(f"\nImage PSNR (dB), mean +- std over {len(args.seeds)} noise seeds, "
          f"{args.n_images} test images")
    print(f"Noisy latent : {np.mean([psnr(v) for v in ref['noisy']]):.2f}")
    if ref["MLP"]:
        print(f"MLP          : {np.mean([psnr(v) for v in ref['MLP']]):.2f}")
    header = f"{'model':12s}" + "".join(f"{m:>16s}" for m in MODES)
    print(header)
    rows_tex = []
    for name, per_mode in results.items():
        summary["models"][name] = {}
        cells, tex_cells = [], []
        for mode in MODES:
            p = np.array([psnr(v) for v in per_mode[mode]])
            summary["models"][name][mode] = {"psnr_mean": float(p.mean()),
                                             "psnr_std": float(p.std()),
                                             "mse_mean": float(np.mean(per_mode[mode]))}
            cells.append(f"{p.mean():.2f}+-{p.std():.2f}")
            tex_cells.append(f"${p.mean():.2f}\\pm{p.std():.2f}$")
        print(f"{name:12s}" + "".join(f"{c:>16s}" for c in cells))
        rows_tex.append(f"{name} & " + " & ".join(tex_cells) + r"\\")
    summary["reference"] = {k: [psnr(v) for v in vs] for k, vs in ref.items() if vs}

    os.makedirs("outputs/summary", exist_ok=True)
    with open("outputs/summary/ablation_circuit.json", "w") as f:
        json.dump(summary, f, indent=1)
    with open("outputs/summary/ablation_table.tex", "w") as f:
        f.write("\n".join(rows_tex) + "\n")
    print("\nSaved outputs/summary/ablation_circuit.json and ablation_table.tex")


if __name__ == "__main__":
    main()
