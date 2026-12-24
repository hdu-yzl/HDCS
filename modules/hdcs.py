import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import (
    CrossNetwork,
    FactorizationMachine,
    FeatureEmbedding,
    MultiLayerPerceptron,
)


class StraightThroughGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        return (value > 0).to(value.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output


class SoftAllocator(nn.Module):
    def __init__(self, input_dim, hidden_dims, dropout, use_bn):
        super().__init__()
        self.network = MultiLayerPerceptron(
            input_dim,
            hidden_dims,
            dropout,
            output_layer=False,
            use_bn=use_bn,
        )
        self.output = nn.Linear(hidden_dims[-1], 1)

    def forward(self, transfer_representation):
        batch_size, domain_num, input_dim = transfer_representation.shape
        flattened = transfer_representation.reshape(batch_size * domain_num, input_dim)
        alpha = torch.sigmoid(self.output(self.network(flattened)))
        return alpha.reshape(batch_size, domain_num)


class HDCSModel(nn.Module):
    def __init__(self, opt, backbone, threshold=0.5):
        super().__init__()
        self.latent_dim = opt["latent_dim"]
        self.feature_num = opt["feat_num"]
        self.field_num = opt["field_num"]
        self.domain_num = opt["domain_num"]
        self.backbone = backbone
        self.threshold = threshold
        self.dropout = opt["mlp_dropout"]
        self.use_bn = opt["use_bn"]
        self.backbone_dims = list(opt.get("mlp_dims", [1024, 512, 256]))
        self.hdcs_dims = list(opt.get("hdcs_dims", [512, 256, 128]))
        self.embedding_dim = self.field_num * self.latent_dim

        self.embedding = FeatureEmbedding(self.feature_num, self.latent_dim)
        self.backbone_dnn = MultiLayerPerceptron(
            self.embedding_dim,
            self.backbone_dims,
            self.dropout,
            output_layer=False,
            use_bn=self.use_bn,
        )

        if backbone == "dnn":
            backbone_output_dim = self.backbone_dims[-1]
        elif backbone == "deepfm":
            self.fm = FactorizationMachine(reduce_sum=False)
            backbone_output_dim = self.backbone_dims[-1] + self.latent_dim
        elif backbone == "dcn":
            self.cross = CrossNetwork(self.embedding_dim, opt["cross"])
            backbone_output_dim = self.backbone_dims[-1] + self.embedding_dim
        else:
            raise ValueError(f"Invalid backbone type: {backbone}")

        self.representation_dim = self.hdcs_dims[-1]

        self.shared_projector = self._make_hdcs_fnn(backbone_output_dim)
        self.scenario_specific_branches = nn.ModuleList(
            self._make_hdcs_fnn(self.representation_dim) for _ in range(self.domain_num)
        )
        self.prediction_heads = nn.ModuleList(
            nn.Linear(self.representation_dim, 1) for _ in range(self.domain_num)
        )

        self.selector_shared = self._make_hdcs_fnn(self.representation_dim, routing=True)
        self.selector_target_branches = nn.ModuleList(
            self._make_hdcs_fnn(self.representation_dim, routing=True)
            for _ in range(self.domain_num)
        )
        self.selector_heads = nn.ModuleList(
            nn.Linear(self.representation_dim, 1) for _ in range(self.domain_num)
        )

        self.allocator = SoftAllocator(
            self.representation_dim,
            self.hdcs_dims,
            self.dropout,
            use_bn=True,
        )

        self.apply(self._initialize_module)

    def _make_hdcs_fnn(self, input_dim, routing=False):
        return MultiLayerPerceptron(
            input_dim,
            self.hdcs_dims,
            self.dropout,
            output_layer=False,
            use_bn=routing or self.use_bn,
        )

    @staticmethod
    def _initialize_module(module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, (nn.BatchNorm1d, nn.LayerNorm)):
            if module.weight is not None:
                nn.init.ones_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    @staticmethod
    def _domain_indices(domain):
        return domain.reshape(-1).round().long()

    def _encode_backbone(self, features):
        embedded = self.embedding(features)
        flattened = embedded.reshape(embedded.shape[0], self.embedding_dim)
        deep_representation = self.backbone_dnn(flattened)

        if self.backbone == "dnn":
            return deep_representation
        if self.backbone == "deepfm":
            fm_representation = self.fm(embedded)
            return torch.cat((deep_representation, fm_representation), dim=1)

        cross_representation = self.cross(flattened)
        return torch.cat((deep_representation, cross_representation), dim=1)

    def _native_representations(self, features):
        backbone_representation = self._encode_backbone(features)
        shared_representation = self.shared_projector(backbone_representation)
        specific_representations = torch.stack(
            [branch(shared_representation) for branch in self.scenario_specific_branches],
            dim=1,
        )
        native_logits = torch.cat(
            [
                head(specific_representations[:, index, :])
                for index, head in enumerate(self.prediction_heads)
            ],
            dim=1,
        )
        return shared_representation, specific_representations, native_logits

    def predict_native(self, features, domain):
        _, _, native_logits = self._native_representations(features)
        domain_indices = self._domain_indices(domain)
        return native_logits.gather(1, domain_indices.unsqueeze(1))

    def _targets(self, specific):
        common = self.selector_shared(specific.mean(dim=1))
        return torch.stack([branch(common) for branch in self.selector_target_branches], dim=1)

    def _probabilities(self, targets):
        logits = torch.cat(
            [head(targets[:, i]) for i, head in enumerate(self.selector_heads)], dim=1
        )
        return logits.sigmoid()

    def warmup_loss(self, features, domain, selection):
        """Distill cross-scenario decisions."""
        _, specific, _ = self._native_representations(features)
        probs = self._probabilities(self._targets(specific))
        errors = F.binary_cross_entropy(probs, selection.float(), reduction="none")
        cross = 1 - F.one_hot(self._domain_indices(domain), self.domain_num)
        return (errors * cross).sum() / cross.sum()

    def forward(self, features, domain, selection=None):
        """Use fixed DCS masks or learn the gates jointly."""
        shared, specific, native = self._native_representations(features)
        source = self._domain_indices(domain)[:, None]
        cross = torch.ones_like(native).scatter_(1, source, 0.0)
        if selection is None:
            targets = self._targets(specific)
            probability = self._probabilities(targets)
            decision = StraightThroughGate.apply(probability - self.threshold)
        else:
            if selection.shape != native.shape:
                raise ValueError("Expected one DCS decision per row and target")
            targets = self._targets(specific.detach())
            probability = None
            decision = selection.detach().to(native.dtype)

        alpha = self.allocator(targets) * cross
        if selection is None:
            mixed = alpha.unsqueeze(-1) * shared.unsqueeze(1) + (1 - alpha.unsqueeze(-1)) * specific
            transfer = torch.cat(
                [head(mixed[:, i]) for i, head in enumerate(self.prediction_heads)], dim=1
            )
        else:
            weights = torch.cat([head.weight for head in self.prediction_heads])
            biases = torch.cat([head.bias for head in self.prediction_heads])
            transfer = torch.lerp(native, F.linear(shared, weights, biases), alpha)

        return dict(
            native_logits=native,
            transfer_logits=transfer,
            transfer_probability=probability,
            hard_decision=decision * cross,
            allocation_weight=alpha,
            cross_scenario_mask=cross,
        )


def hdcs_loss(outputs, label, domain, lambda_tr, lambda1=0.0, lambda2=0.0):
    y = label.float().reshape(-1, 1)
    source = domain.long().reshape(-1, 1)
    native = F.binary_cross_entropy_with_logits(outputs["native_logits"].gather(1, source), y)
    logits = outputs["transfer_logits"]
    gate = outputs["hard_decision"]
    pair = F.binary_cross_entropy_with_logits(logits, y.expand_as(logits), reduction="none")
    loss = native + lambda_tr * (pair * gate).sum(1).mean()
    probability = outputs["transfer_probability"]
    if probability is not None:
        cross = outputs["cross_scenario_mask"]
        kl = (-probability.clamp_min(1e-30).log() * cross).sum() / cross.sum()
        loss = loss + lambda1 * kl + lambda2 * gate.sum() / cross.sum()
    return loss
