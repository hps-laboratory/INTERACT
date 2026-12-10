"""Model construction, checkpoint loading, and the training loop of one fold."""
from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

from model.config import Config
from model.datasets import condition_matched_epoch_pairs, directed_pairs
from model.INTERACT import INTERACT, electrode_mask_to_channel_mask, fixed_validation_mask, sample_electrode_mask


def get_device(name: str | None = None) -> torch.device:
    """cuda if available, otherwise cpu; another device (e.g. "mps") can be given by name or INTERACT_DEVICE."""
    name = name or os.environ.get("INTERACT_DEVICE")
    return torch.device(name or ("cuda" if torch.cuda.is_available() else "cpu"))


def build_model(cfg: Config) -> INTERACT:
    return INTERACT(
        epoch_len=cfg.samples(cfg.tmax_ms - cfg.tmin_ms), window=cfg.samples(cfg.window_ms),
        stride=cfg.samples(cfg.stride_ms), d_model=cfg.d_model, n_heads=cfg.n_heads, drop_rate=cfg.drop_rate,
        dff_mult=cfg.dff_mult, n1_depth=cfg.n1_depth, n2_depth=cfg.n2_depth, base_time=cfg.base_time,
        use_positional_encoding=cfg.use_positional_encoding,
    )


def load_checkpoint(path: str | Path, device: torch.device) -> tuple[Config, INTERACT]:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    fields = {f.name for f in dataclasses.fields(Config)}
    cfg = Config(**{k: v for k, v in ckpt["config"].items() if k in fields})
    model = build_model(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    return cfg, model.eval()


def _trial_pool(pairs, eeg, generator):
    pool_s, pool_t = [], []
    for s_id, t_id in pairs:
        for s_idx, t_idx in condition_matched_epoch_pairs(eeg[s_id]["cond"], eeg[t_id]["cond"], generator):
            pool_s.append(eeg[s_id]["eeg"][s_idx])
            pool_t.append(eeg[t_id]["eeg"][t_idx])
    return pool_s, pool_t


def _run_epoch(model, ids, eeg, cfg: Config, device, optimizer, generator) -> float:
    train = optimizer is not None
    model.train(train)
    pool_s, pool_t = _trial_pool(directed_pairs(ids), eeg, generator if train else None)
    order = torch.randperm(len(pool_s), generator=generator).tolist() if train else list(range(len(pool_s)))
    if not train:
        mask = electrode_mask_to_channel_mask(fixed_validation_mask(cfg.seed, cfg.mask_n_electrodes)).to(device)
    loss_sum, n_samples = 0.0, 0
    with torch.set_grad_enabled(train):
        for b in range(len(order) // cfg.batch_size):
            idx = order[b * cfg.batch_size:(b + 1) * cfg.batch_size]
            source = torch.stack([pool_s[i] for i in idx]).to(device)
            target = torch.stack([pool_t[i] for i in idx]).to(device)
            if train:
                mask = electrode_mask_to_channel_mask(sample_electrode_mask(cfg.mask_n_electrodes, generator)).to(device)
                optimizer.zero_grad()
            recon, _ = model(target, source, target_channel_mask=mask)
            loss = nn.functional.mse_loss(recon[:, mask], target[:, mask])
            if train:
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * len(idx)
            n_samples += len(idx)
    return loss_sum / max(n_samples, 1)


def run_fold(cfg: Config, train_ids: list[str], val_ids: list[str], eeg: dict, device: torch.device,
             out_dir: str | Path, fold_tag: str = "fold1") -> list[dict]:
    torch.manual_seed(cfg.seed)
    model = build_model(cfg).to(device)
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr)
    rng = torch.Generator().manual_seed(cfg.seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"{fold_tag}.pth"

    def save(epoch):
        torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "config": cfg.to_dict(),
                    "train_subjects": list(train_ids), "val_subjects": list(val_ids)}, ckpt_path)

    history, best, since_best = [], float("inf"), 0
    for epoch in range(1, cfg.epochs + 1):
        train_loss = _run_epoch(model, train_ids, eeg, cfg, device, optimizer, rng)
        val_loss = None
        if cfg.select_by_val_loss and (epoch % cfg.eval_every == 0 or epoch == cfg.epochs):
            val_loss = _run_epoch(model, val_ids, eeg, cfg, device, None, rng)
            if val_loss < best:
                best, since_best = val_loss, 0
                save(epoch)
            else:
                since_best += 1
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        **{k: v.item() for k, v in model.pos_embed.gates().items()}})
        print(f"[{fold_tag}] epoch {epoch}/{cfg.epochs} train_loss={train_loss:.6f}"
              + (f" val_loss={val_loss:.6f}" if val_loss is not None else ""), flush=True)
        if cfg.select_by_val_loss and since_best >= cfg.patience:
            break
    if not cfg.select_by_val_loss:
        save(cfg.epochs)
    (out_dir / f"{fold_tag}_history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
    return history
