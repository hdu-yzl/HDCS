import unittest

import torch

from modules.hdcs import HDCSModel, hdcs_loss


def setUpModule():
    torch.set_num_threads(min(2, torch.get_num_threads()))


def options(k):
    return dict(
        latent_dim=4,
        feat_num=64,
        field_num=5,
        domain_num=k,
        mlp_dims=[12, 8],
        hdcs_dims=[8, 4],
        cross=2,
        mlp_dropout=0.0,
        use_bn=False,
    )


class RoutingTests(unittest.TestCase):
    def test_transfer_sums_over_targets_and_constraints_exclude_source(self):
        outputs = dict(
            native_logits=torch.zeros(2, 3),
            transfer_logits=torch.zeros(2, 3),
            hard_decision=torch.tensor([[0.0, 1.0, 1.0], [1.0, 0.0, 0.0]]),
            transfer_probability=torch.tensor([[0.0, 0.5, 0.5], [0.5, 0.0, 0.5]]),
            cross_scenario_mask=torch.tensor([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0]]),
        )
        loss = hdcs_loss(outputs, torch.zeros(2), torch.arange(2), 0.3, 0.2, 1.1)
        expected = (1 + 0.3 * 1.5 + 0.2) * torch.log(torch.tensor(2.0)) + 1.1 * 0.75
        torch.testing.assert_close(loss, expected)

    def test_fixed_and_joint_routing(self):
        torch.manual_seed(2022)
        for k in (3, 4):
            for backbone in ("dnn", "deepfm", "dcn"):
                with self.subTest(k=k, backbone=backbone):
                    net = HDCSModel(options(k), backbone, threshold=0.0)
                    x, d = torch.randint(64, (12, 5)), torch.arange(12) % k
                    y = (torch.arange(12) % 2).float()
                    teacher = torch.ones(12, k)
                    teacher[:, 0] = 0
                    fixed = net(x, d, teacher)
                    cross = 1 - torch.nn.functional.one_hot(d, k)
                    torch.testing.assert_close(fixed["hard_decision"], teacher * cross)
                    hdcs_loss(fixed, y, d, lambda_tr=0.5).backward()
                    self.assertIsNone(net.selector_heads[0].weight.grad)
                    net.zero_grad(set_to_none=True)
                    joint = net(x, d)
                    torch.testing.assert_close(joint["hard_decision"], cross.float())
                    hdcs_loss(joint, y, d, lambda_tr=0.5).backward()
                    for layer in (net.selector_heads[0], net.allocator.output):
                        self.assertGreater(layer.weight.grad.norm().item(), 0)
                    net.eval()
                    with torch.no_grad():
                        expected = net(x, d)["native_logits"].gather(1, d[:, None])
                        torch.testing.assert_close(net.predict_native(x, d), expected)


class TeacherTests(unittest.TestCase):
    def test_binary_teacher_keeps_source(self):
        from modules.dcs import DCSTeacher, dcs_loss

        for k in (3, 4):
            for backbone in ("dnn", "deepfm", "dcn"):
                with self.subTest(k=k, backbone=backbone):
                    net = DCSTeacher(options(k), backbone)
                    d = torch.arange(12) % k
                    x = torch.randint(64, (12, 5))
                    logits, mask = net(x, d, temperature=1.0, threshold=0.5)
                    self.assertEqual(mask.shape, (12, k))
                    self.assertTrue(torch.all(mask.gather(1, d[:, None]) == 1))
                    self.assertTrue(torch.all((mask == 0) | (mask == 1)))
                    loss = dcs_loss(logits, torch.zeros(12), mask, 0.1, 1.1)
                    loss.backward()
                    self.assertTrue(torch.isfinite(loss))
