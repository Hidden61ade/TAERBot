from pathlib import Path
import unittest
import torch
from report import compare, exact
from risk import RiskNet, Shadow, load_adapter


class EvaluationTests(unittest.TestCase):
    def test_sign_test(self):
        self.assertEqual(exact([]), 1)
        self.assertEqual(exact([1, 1, -1, 0]), 1)
        self.assertAlmostEqual(exact([1] * 6), 0.03125)
        self.assertEqual(exact([6]), 1)

    def test_no_unpaired_or_pseudoreplicated_wins(self):
        a = {("same", i): {"result": "loss"} for i in range(1, 11)}
        b = {key: {"result": "win"} for key in a}
        with self.assertRaises(ValueError):
            compare(a, {})
        self.assertFalse(compare(a, b)["superior"])
        self.assertEqual(compare(a, b)["gains"], 10)
        self.assertEqual(compare(b, a)["losses"], 10)


class AdapterTests(unittest.TestCase):
    def test_no_rank_signal(self):
        ck = load_adapter(Path(__file__).resolve().parents[1] / "models/risk-v1.taer")
        net = RiskNet().eval()
        net.load_state_dict(ck["weights"])
        torch.manual_seed(341)
        x = torch.randn(8, 4, 32)
        with torch.no_grad():
            torch.testing.assert_close(net(x.roll(2, 1)), net(x).flip(1), atol=3e-6, rtol=2e-5)
            shared = x[:, :2].repeat(1, 2, 1)
            out = net(shared)
            torch.testing.assert_close(out[:, 0], out[:, 1])

    def test_invalid_wire_data(self):
        with self.assertRaises(ValueError):
            Shadow()(bytes(640), 1, 2, 0.1, 0.1)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
