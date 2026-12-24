import math

import torch
from torch import nn
import torch.nn.functional as F

from .layers import CrossNetwork, FactorizationMachine, FeatureEmbedding, MultiLayerPerceptron


class ClippedSign(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.sign()

    @staticmethod
    def backward(ctx, gradient):
        return gradient.clamp(-1, 1)


class DCSTeacher(nn.Module):
    def __init__(self, opt, backbone):
        super().__init__()
        self.k = opt["domain_num"]
        self.backbone = backbone
        latent = opt["latent_dim"]
        width = opt["field_num"] * latent
        dims = opt["mlp_dims"]
        self.embedding = FeatureEmbedding(opt["feat_num"], latent)
        # Preserve the DCS initialization sequence.
        nn.init.xavier_uniform_(torch.empty_like(self.embedding.embedding))

        def tower(dim):
            return MultiLayerPerceptron(dim, dims, 0.0, output_layer=False)

        self.towers = nn.ModuleList()
        self.heads = nn.ModuleList()
        self.cross = nn.ModuleList()
        if backbone == "dcn":
            route_width = width + dims[-1]
            for _ in range(self.k):
                self.cross.append(CrossNetwork(width, opt["cross"]))
                self.towers.append(tower(width))
                self.heads.append(nn.Linear(route_width, 1, bias=False))
        elif backbone in ("dnn", "deepfm"):
            self.towers.extend(tower(width) for _ in range(self.k))
            route_width = dims[-1]
            if backbone == "deepfm":
                self.fm = FactorizationMachine(reduce_sum=False)
                route_width += latent
            # Share the DeepFM head and the last two AliMama DNN heads.
            heads = [nn.Linear(dims[-1], 1) for _ in range(self.k)]
            count = 1 if backbone == "deepfm" else min(self.k, 3)
            self.heads.extend(heads[:count])
        else:
            raise ValueError(f"Unknown backbone {backbone}")
        self.router = tower(route_width)
        self.route_heads = nn.ModuleList(nn.Linear(dims[-1], self.k) for _ in range(self.k))

    def forward(self, features, domain, temperature, threshold):
        embedded = self.embedding(features)
        flat = embedded.flatten(1)
        fm = self.fm(embedded) if self.backbone == "deepfm" else None
        representations, logits = [], []
        for i, tower in enumerate(self.towers):
            hidden = tower(flat)
            if self.backbone == "dcn":
                hidden = torch.cat((self.cross[i](flat), hidden), 1)
            score = self.heads[min(i, len(self.heads) - 1)](hidden)
            if fm is not None:
                hidden = torch.cat((hidden, fm), 1)
                score = score + fm.sum(1, keepdim=True)
            representations.append(hidden.detach())
            logits.append(score)

        fused = self.router(torch.stack(representations, dim=1).mean(1))
        source = domain.long().reshape(-1, 1)
        scores = sum(head(fused) * (source == i) for i, head in enumerate(self.route_heads))
        probabilities = torch.sigmoid(temperature * scores).scatter(1, source, 1.0)
        mask = ClippedSign.apply(F.relu(probabilities - threshold))
        return torch.cat(logits, 1), mask


def dcs_loss(logits, label, mask, lambda1, lambda2):
    y = label.float().reshape(-1, 1).expand_as(logits)
    bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    if mask.shape[1] == 4:
        # Weight each AliMama target by its batch selection rate.
        main = (bce.mean(0) * mask.mean(0)).mean()
    else:
        main = (bce * mask).mean()
    missing = math.e * (1.0 - mask).sum(1).mean()
    return main + lambda1 * missing + lambda2 * mask.mean()
