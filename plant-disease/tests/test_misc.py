"""Small unit tests for helpers that the reported numbers depend on."""
import numpy as np

from src.evaluate import compute_metrics, parse_run_name, topk_accuracy
from src.export import apply_temperature, fit_temperature
from src.i18n import translate
from src.i18n_hu import EXACT, PATTERNS
from src.preprocessing import BlockScaler, hamming_matrix


def test_block_scaler_sets_total_variance():
    x = np.random.default_rng(0).normal(size=(500, 20)) * np.linspace(1, 9, 20)
    out = BlockScaler(0.5).fit_transform(x)
    assert np.isclose(out.var(axis=0).sum(), 0.5, rtol=1e-6)


def test_temperature_scaling_recovers_known_temperature_and_keeps_argmax():
    rng = np.random.default_rng(1)
    logits = rng.normal(size=(4000, 10)) * 3
    y = np.array([rng.choice(10, p=np.exp(l) / np.exp(l).sum()) for l in logits])   # labels drawn from softmax(logits)
    z = logits * 2.0                                                                  # an over-confident model (true T = 2)
    probs = np.exp(z - z.max(1, keepdims=True))
    probs /= probs.sum(1, keepdims=True)
    t = fit_temperature(probs, y)
    assert 1.8 < t < 2.2
    cal = apply_temperature(probs, t)
    assert np.allclose(cal.sum(1), 1) and (cal.argmax(1) == probs.argmax(1)).all()
    assert np.allclose(apply_temperature(probs, 1.0), probs, atol=1e-6)


def test_metrics_on_a_hand_checked_example():
    y = np.array([0, 0, 1, 1, 2, 2])
    probs = np.eye(3)[[0, 1, 1, 1, 2, 0]] * 0.8 + 0.1 / 3 * np.ones((6, 3)) * 2
    m = compute_metrics(y, probs, ["a", "b", "c"])
    assert np.isclose(m["accuracy"], 4 / 6)
    assert m["confusion_matrix"] == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]
    assert np.isclose(m["per_class"][1]["precision"], 2 / 3) and np.isclose(m["per_class"][1]["recall"], 1.0)
    assert topk_accuracy(y, probs, 3) == 1.0


def test_hamming_matrix():
    a = np.array([0b1011, 0], dtype=np.uint64)
    b = np.array([0b0011, 2**63], dtype=np.uint64)
    assert hamming_matrix(a, b).tolist() == [[1, 4], [2, 1]]


def test_run_name_parsing_and_figure_translation():
    assert parse_run_name("mobilenetv2_safe_robust", "") == {"model": "mobilenetv2", "split": "safe", "aug": "robust"}
    assert parse_run_name("cnn_original_smoke", "_smoke") == {"model": "cnn", "split": "original", "aug": "standard"}
    assert parse_run_name("cnn_safe_smoke", "") is None          # smoke runs never leak into the real tables
    assert translate("Predicted class", EXACT, PATTERNS) == "Jósolt osztály"
    assert translate("overall 61.8%", EXACT, PATTERNS) == "összesen 61.8%"
    assert translate("no such label", EXACT, PATTERNS) is None
