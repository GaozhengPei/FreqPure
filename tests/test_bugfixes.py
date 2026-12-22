import math
import os
import shlex
import sys
import types
import unittest
from unittest.mock import patch

import torch
import torch.nn as nn

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


class MockDiffusion(nn.Module):
    def __init__(self, out_channels=3):
        super().__init__()
        self.out_channels = out_channels

    def forward(self, x, t):
        # Deterministic, differentiable noise estimate depending on x and t.
        scale = (t.float().view(-1, 1, 1, 1) + 1.0) / 1000.0
        et = 0.05 * x * scale
        if self.out_channels == 6:
            return torch.cat([et, torch.zeros_like(et)], dim=1)
        return et


class RecordingClassifier(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.num_classes = num_classes
        self.last_input = None
        self.fc = nn.Linear(3, num_classes)
        nn.init.ones_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        self.last_input = x
        pooled = x.mean(dim=(2, 3))
        return self.fc(pooled)


class FakeAPGD:
    def __init__(self):
        self.eot_iter = 20
        self.n_iter = 100


class FakeAutoAttack:
    last_instance = None

    def __init__(self, model, norm='Linf', eps=0.031, version='standard', attacks_to_run=None, device='cpu'):
        assert norm in ('Linf', 'L2', 'L1'), f'Invalid AutoAttack norm: {norm}'
        self.model = model
        self.norm = norm
        self.eps = eps
        self.version = version
        self.attacks_to_run = attacks_to_run
        self.device = device
        self.apgd = FakeAPGD()
        self.apgd_targeted = FakeAPGD()
        FakeAutoAttack.last_instance = self

    def run_standard_evaluation(self, x, y, bs=None):
        self.called_bs = bs
        return x.clone()


def install_optional_stubs():
    """Install minimal stubs for optional third-party packages not present in lightweight test envs."""
    stubbed = {}

    def _stub(name, attrs):
        if name not in sys.modules:
            mod = types.ModuleType(name)
            for k, v in attrs.items():
                setattr(mod, k, v)
            sys.modules[name] = mod
            stubbed[name] = mod

    try:
        import autoattack  # noqa: F401
    except ImportError:
        _stub('autoattack', {'AutoAttack': FakeAutoAttack})

    for pkg in ('lmdb', 'pyarrow', 'six', 'yaml', 'tqdm'):
        try:
            __import__(pkg)
        except ImportError:
            attrs = {'trange': range} if pkg == 'tqdm' else {}
            _stub(pkg, attrs)

    try:
        import robustbench  # noqa: F401
    except ImportError:
        _stub('robustbench', {})
        _stub('robustbench.utils', {'load_model': lambda **kwargs: RecordingClassifier()})

    # Stub heavy model loader modules if their transitive deps are missing.
    try:
        import load_model  # noqa: F401
    except Exception:
        _stub('load_model', {'load_models': lambda *a, **kw: (None, None)})

    try:
        import load_data  # noqa: F401
    except Exception:
        _stub('load_data', {'load_dataset_by_name': lambda *a, **kw: None})

    return stubbed


install_optional_stubs()

from attacks.aa_eot_l2 import AutoAttackL2  # noqa: E402
from attacks.aa_eot_linf import AutoAttackLinf  # noqa: E402
from attacks.pgd_eot_bpda import BPDA  # noqa: E402
import ddp_test  # noqa: E402
from purification import PurificationForward  # noqa: E402
from utils import normalize  # noqa: E402


class TestFreqPureBugfixes(unittest.TestCase):
    def _make_purifier(self, is_imagenet=False, delta=0.3, psp_mode='project'):
        num_classes = 1000 if is_imagenet else 10
        out_ch = 6 if is_imagenet else 3
        clf = RecordingClassifier(num_classes=num_classes)
        diff = MockDiffusion(out_channels=out_ch)
        return PurificationForward(
            clf=clf,
            diffusion=diff,
            max_timestep=[49],
            attack_steps=[[49]],
            sampling_method='ddpm',
            is_imagenet=is_imagenet,
            device=torch.device('cpu'),
            amplitude_cut_range=4,
            phase_cut_range=4,
            delta=delta,
            forward_noise_steps=10,
            psp_mode=psp_mode,
        )

    def test_psp_circular_projection_respects_delta_and_wrapping(self):
        # Construct reference and estimated phases including values across the 0 / 2pi seam.
        ref = [torch.full((16, 16), 0.05) for _ in range(3)]
        est = [torch.full((16, 16), 2 * math.pi - 0.05) for _ in range(3)]  # true angular diff = -0.10

        # delta=0.3 > 0.10 -> should keep estimated phase modulo 2pi (no seam jump!)
        p_large = self._make_purifier(delta=0.3, psp_mode='project')
        out_large = p_large.phase_low_pass_exchange(ref, est)
        # Complex unit phasor must match est exactly on low frequencies.
        self.assertTrue(torch.allclose(torch.exp(1j * out_large[0]), torch.exp(1j * est[0]), atol=1e-5))

        # delta=0.04 < 0.10 -> should clamp angular step to -0.04 from ref (0.05 - 0.04 = 0.01)
        p_small = self._make_purifier(delta=0.04, psp_mode='project')
        out_small = p_small.phase_low_pass_exchange(ref, est)
        center = (8, 8)
        self.assertAlmostEqual(out_small[0][center].item(), 0.01, places=5)
        self.assertFalse(torch.allclose(out_small[0], out_large[0]))

        # delta=0 -> matches legacy 'replace' mode exactly.
        p_zero = self._make_purifier(delta=0.0, psp_mode='project')
        p_rep = self._make_purifier(delta=0.3, psp_mode='replace')
        out_zero = p_zero.phase_low_pass_exchange(ref, est)
        out_rep = p_rep.phase_low_pass_exchange(ref, est)
        self.assertTrue(torch.allclose(out_zero[0], out_rep[0], atol=1e-6))

        # Inputs must not be mutated in place.
        self.assertAlmostEqual(est[0][center].item(), 2 * math.pi - 0.05, places=5)

    def test_psp_delta_affects_end_to_end_output_and_gradients_flow(self):
        torch.manual_seed(0)
        x = torch.rand(2, 3, 32, 32, requires_grad=True)
        p1 = self._make_purifier(delta=0.0, psp_mode='project')
        p2 = self._make_purifier(delta=1.0, psp_mode='project')

        torch.manual_seed(42)
        out1 = p1(x)
        torch.manual_seed(42)
        out2 = p2(x)
        self.assertFalse(torch.allclose(out1, out2))

        loss = out2.sum()
        grad = torch.autograd.grad(loss, x)[0]
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.abs().sum().item(), 0.0)

    def test_get_noised_x_accepts_int_float_and_tensor(self):
        p = self._make_purifier()
        x = torch.zeros(2, 3, 16, 16)
        for t in (10, 10.0, torch.tensor([10, 10])):
            y = p.get_noised_x(x, t)
            self.assertEqual(y.shape, x.shape)

    def test_bpda_cifar10_and_imagenet_no_typeerror_or_shape_error(self):
        for is_imagenet, size in ((False, 32), (True, 224)):
            p = self._make_purifier(is_imagenet=is_imagenet)
            bpda = BPDA(p, attack_steps=1, eps=8.0 / 255.0, step_size=0.007, eot=1)
            x = torch.rand(2, 3, size, size)
            y = torch.tensor([0, 1])
            x_adv = bpda(x, y)
            self.assertEqual(x_adv.shape, x.shape)
            self.assertTrue((x_adv >= 0.0).all() and (x_adv <= 1.0).all())

    def test_imagenet_forward_and_get_img_logits_match_and_handle_6ch(self):
        p = self._make_purifier(is_imagenet=True)
        x = torch.rand(2, 3, 224, 224)

        torch.manual_seed(7)
        logits_fwd = p.forward(x)
        clf_in_fwd = p.clf.last_input.clone()

        torch.manual_seed(7)
        x_vis, logits_eval = p.get_img_logits(x)
        clf_in_eval = p.clf.last_input.clone()

        self.assertEqual(clf_in_fwd.shape, (2, 3, 224, 224))
        self.assertEqual(clf_in_eval.shape, (2, 3, 224, 224))
        self.assertTrue(torch.allclose(clf_in_fwd, clf_in_eval, atol=1e-5))
        self.assertTrue(torch.allclose(logits_fwd, logits_eval, atol=1e-5))
        # Visualization tensor stays in [0, 1], while classifier input is ImageNet-normalized.
        self.assertTrue((x_vis >= 0.0).all() and (x_vis <= 1.0).all())
        expected_norm = normalize(torch.nn.functional.interpolate(x_vis, size=(224, 224), mode='bilinear', align_corners=False))
        self.assertTrue(torch.allclose(clf_in_eval, expected_norm, atol=1e-5))

    def test_autoattack_l2_and_linf_norm_and_parameter_propagation(self):
        p = self._make_purifier()
        x = torch.rand(2, 3, 32, 32)
        y = torch.tensor([0, 1])

        with patch('attacks.aa_eot_l2.AutoAttack', FakeAutoAttack):
            aa_l2 = AutoAttackL2(p, attack_steps=35, eps=0.5, eot=7)
            aa_l2(x, y)
            inst = FakeAutoAttack.last_instance
            self.assertEqual(inst.norm, 'L2')
            self.assertEqual(inst.eps, 0.5)
            self.assertEqual(inst.apgd.eot_iter, 7)
            self.assertEqual(inst.apgd.n_iter, 35)

        with patch('attacks.aa_eot_linf.AutoAttack', FakeAutoAttack):
            aa_linf = AutoAttackLinf(p, attack_steps=20, eps=4.0 / 255.0, eot=12)
            aa_linf(x, y)
            inst = FakeAutoAttack.last_instance
            self.assertEqual(inst.norm, 'Linf')
            self.assertAlmostEqual(inst.eps, 4.0 / 255.0)
            self.assertEqual(inst.apgd.eot_iter, 12)
            self.assertEqual(inst.apgd.n_iter, 20)

    def test_build_attack_defaults_and_imagenet_pgd(self):
        p = self._make_purifier()

        # CIFAR-10 aa_l2 defaults to eps=0.5 (not 8/255!)
        args_aa_l2 = ddp_test.parse_args(['--dataset', 'cifar10', '--attack_method', 'aa_l2'])
        atk = ddp_test.build_attack(args_aa_l2, p)
        self.assertIsInstance(atk, AutoAttackL2)
        self.assertEqual(atk.eps, 0.5)

        # ImageNet pgd exists and defaults to eps=4/255
        args_img_pgd = ddp_test.parse_args(['--dataset', 'imagenet', '--attack_method', 'pgd'])
        atk_img = ddp_test.build_attack(args_img_pgd, p)
        self.assertAlmostEqual(atk_img.eps, 4.0 / 255.0)

        # ImageNet aa_l2 defaults to eps=3.0
        args_img_aa_l2 = ddp_test.parse_args(['--dataset', 'imagenet', '--attack_method', 'aa_l2'])
        atk_img_l2 = ddp_test.build_attack(args_img_aa_l2, p)
        self.assertEqual(atk_img_l2.eps, 3.0)

        # --eps override works
        args_override = ddp_test.parse_args(['--dataset', 'cifar10', '--attack_method', 'aa_l2', '--eps', '0.25'])
        self.assertEqual(ddp_test.build_attack(args_override, p).eps, 0.25)

    def test_all_shell_scripts_parse_cleanly(self):
        scripts_dir = os.path.join(REPO_ROOT, 'scripts')
        script_files = sorted(f for f in os.listdir(scripts_dir) if f.endswith('.sh'))
        self.assertEqual(script_files, ['bpda.sh', 'cifar10.sh', 'cifar10_l2.sh', 'imagenet.sh'])

        for fname in script_files:
            with open(os.path.join(scripts_dir, fname), 'r') as f:
                cmd = f.read().strip()
            tokens = shlex.split(cmd)
            idx = tokens.index('ddp_test.py')
            argv = tokens[idx + 1:]
            args = ddp_test.parse_args(argv)
            self.assertIsInstance(args.forward_noise_steps, int)
            self.assertEqual(args.num_ensemble_runs, 10)
            if fname == 'bpda.sh':
                self.assertEqual(args.attack_method, 'bpda')
            elif fname == 'imagenet.sh':
                self.assertEqual(args.dataset, 'imagenet')
                self.assertEqual(args.attack_method, 'pgd')
            elif fname == 'cifar10_l2.sh':
                self.assertEqual(args.attack_method, 'pgd_l2')


if __name__ == '__main__':
    unittest.main()
