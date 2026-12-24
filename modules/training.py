import math
from itertools import islice

import torch

from dataloader.Dtfloader import batches, batch_count
from .dcs import DCSTeacher, dcs_loss
from .hdcs import hdcs_loss


class WeightAverage:
    def __init__(self, model, config):
        self.state = [v for v in model.state_dict().values() if v.is_floating_point()]
        self.beta = config["ema"]
        self.interval = config["ema_interval"]
        self.shadow = []
        self.last = 0

    @torch.no_grad()
    def update(self, step, final=False):
        if not self.beta or (step % self.interval and not final):
            return
        if self.shadow:
            weight = 1 - self.beta ** (step - self.last)
            for avg, live in zip(self.shadow, self.state):
                avg.lerp_(live, weight)
        else:
            self.shadow = [v.clone() for v in self.state]
        self.last = step

    @torch.no_grad()
    def apply(self):
        for live, avg in zip(self.state, self.shadow):
            live.copy_(avg)


def update(loss, optimizer, stage, step, steps):
    optimizer.zero_grad(set_to_none=True)
    if not torch.isfinite(loss).item():
        raise FloatingPointError(f"Non-finite {stage} loss at step {step}")
    loss.backward()
    optimizer.step()
    if step in (1, steps) or step % 500 == 0:
        print(f"{stage} {step}/{steps} loss={loss.item():.6f}", flush=True)


def record_decisions(train, options, backbone, cfg, device):
    """Record pre-update masks in training row order."""
    net = DCSTeacher(options, backbone).to(device).train()
    main, router = [], []
    for key, param in net.named_parameters():
        (router if key.startswith(("router.", "route_heads.")) else main).append(param)
    optimizer = torch.optim.Adam(
        [
            dict(params=main, lr=cfg["lr"], weight_decay=cfg["l2"]),
            dict(params=router, lr=cfg["mask_lr"]),
        ]
    )
    masks = torch.empty((len(train), net.k), dtype=torch.uint8)
    steps = batch_count(len(train), cfg["batch"])
    scale = cfg["final_temp"] ** (1 / max(1, steps - 1))
    for step, (idx, x, y, d) in enumerate(batches(train, cfg["batch"], device), 1):
        logits, mask = net(x, d, scale ** (step - 1), cfg["threshold"])
        masks[idx] = mask.detach().cpu()
        loss = dcs_loss(logits, y, mask, cfg["lambda1"], cfg["lambda2"])
        update(loss, optimizer, "dcs", step, steps)
    return masks


def warmup_selector(net, train, masks, cfg, seed, device):
    """Train only the selector."""
    net.eval().requires_grad_(False)
    for block in (net.selector_shared, net.selector_target_branches, net.selector_heads):
        block.train().requires_grad_(True)
    params = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(
        params, lr=cfg["pretrain_lr"], weight_decay=cfg["l2"], fused=device.type == "cuda"
    )
    steps = min(cfg["pretrain_steps"], batch_count(len(train), cfg["batch"]))
    loader = batches(train, cfg["batch"], device, seed + 1 if cfg["shuffle"] else None)
    for step, (idx, x, _, d) in enumerate(islice(loader, steps), 1):
        loss = net.warmup_loss(x, d, masks[idx].to(device))
        update(loss, optimizer, "warmup", step, steps)
    net.requires_grad_(True).train()


def make_optimizer(net, cfg, fused):
    parts = {"emb": [], "selector": [], "allocator": [], "dense": []}
    for key, param in net.named_parameters():
        if not param.requires_grad:
            continue
        if key.startswith("embedding."):
            parts["emb"].append(param)
        elif key.startswith("selector_"):
            parts["selector"].append(param)
        elif key.startswith("allocator."):
            parts["allocator"].append(param)
        else:
            parts["dense"].append(param)

    groups = []
    for key, params in parts.items():
        lr = cfg["lr"] if key == "dense" else cfg[f"{key}_lr"]
        eps = cfg["emb_eps"] if key == "emb" else 1e-8
        groups.append(dict(params=params, lr=lr, initial_lr=lr, eps=eps))
    return torch.optim.Adam(groups, weight_decay=cfg["l2"], fused=fused)


def fit_hdcs(net, train, cfg, seed, device, masks=None):
    joint = masks is None
    stage = "joint" if joint else "fixed"
    net.train()
    net.selector_heads.requires_grad_(joint)
    optimizer = make_optimizer(net, cfg, fused=joint and device.type == "cuda")
    ema = WeightAverage(net, cfg)
    steps = batch_count(len(train), cfg["batch"])
    if joint:
        steps = min(steps, cfg["joint_steps"])
        ema.update(0)
    loader = batches(train, cfg["batch"], device, seed if cfg["shuffle"] else None)
    for step, (idx, x, y, d) in enumerate(islice(loader, steps), 1):
        progress = (step - 1) / max(1, steps - 1)
        factor = cfg["decay"] + (1 - cfg["decay"]) * (1 + math.cos(math.pi * progress)) / 2
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * factor
        result = net(x, d, None if joint else masks[idx].to(device))
        loss = hdcs_loss(
            result, y, d, cfg["lambda_tr"], cfg.get("lambda1", 0.0), cfg.get("lambda2", 0.0)
        )
        update(loss, optimizer, stage, step, steps)
        ema.update(step, final=step == steps)
    ema.apply()
