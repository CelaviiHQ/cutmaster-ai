"""L4-W-002: the Lab and Delta E 2000 maths ported from upstream, against published references.

Nothing here asserts against our own output: the Lab values come from the CIE definition and the
Delta E pairs are the Sharma, Wu and Dalal (2005) test set, built to catch implementations that
fumble the hue-angle wrap.  Needs numpy (the ``[qc]`` extra).
"""

import pytest

np = pytest.importorskip("numpy")

from cutmaster_ai.utils import colorimetry as cm  # noqa: E402

CASES = [
    ((50.0, 2.6772, -79.7751), (50.0, 0.0, -82.7485), 2.0425),
    ((50.0, 3.1571, -77.2803), (50.0, 0.0, -82.7485), 2.8615),
    ((50.0, 2.8361, -74.0200), (50.0, 0.0, -82.7485), 3.4412),
    ((50.0, -1.3802, -84.2814), (50.0, 0.0, -82.7485), 1.0000),
    ((50.0, 0.0, 0.0), (50.0, -1.0, 2.0), 2.3669),
    ((50.0, 2.49, -0.0010), (50.0, -2.49, 0.0009), 7.1792),
    ((50.0, 2.49, -0.0010), (50.0, -2.49, 0.0011), 7.2195),
    ((50.0, -0.0010, 2.49), (50.0, 0.0009, -2.49), 4.8045),
    ((50.0, -0.0010, 2.49), (50.0, 0.0011, -2.49), 4.7461),
    ((50.0, 2.5, 0.0), (50.0, 0.0, -2.5), 4.3065),
    ((50.0, 2.5, 0.0), (73.0, 25.0, -18.0), 27.1492),
    ((50.0, 2.5, 0.0), (61.0, -5.0, 29.0), 22.8977),
    ((50.0, 2.5, 0.0), (56.0, -27.0, -3.0), 31.9030),
    ((50.0, 2.5, 0.0), (58.0, 24.0, 15.0), 19.4535),
    ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644),
    ((63.0109, -31.0961, -5.8663), (62.8187, -29.7946, -4.0864), 1.2630),
    ((35.0831, -44.1164, 3.7933), (35.0232, -40.0716, 1.5901), 1.8645),
    ((22.7233, 20.0904, -46.6940), (23.0331, 14.9730, -42.5619), 2.0373),
    ((90.9257, -0.5406, -0.9208), (88.6381, -0.8985, -0.7239), 1.5381),
    ((2.0776, 0.0795, -1.1350), (0.9033, -0.0636, -0.5514), 0.9082),
]


@pytest.mark.parametrize(("lab1", "lab2", "expected"), CASES)
def test_delta_e2000_matches_the_published_pairs(lab1, lab2, expected):
    assert float(cm.delta_e2000(np.array(lab1), np.array(lab2))) == pytest.approx(
        expected, abs=5e-5
    )
    assert float(cm.delta_e2000(np.array(lab2), np.array(lab1))) == pytest.approx(
        expected, abs=5e-5
    )


def test_d65_white_is_exactly_neutral_and_mid_grey_is_l53():
    white = cm.srgb_to_lab(np.array([[1.0, 1.0, 1.0]]))[0]
    assert white == pytest.approx([100.0, 0.0, 0.0], abs=1e-9)
    assert cm.srgb_to_lab(np.array([[0.5, 0.5, 0.5]]))[0][0] == pytest.approx(53.389, abs=1e-3)


def test_lab_round_trips_over_the_cube_and_the_dark_branch():
    rng = np.random.default_rng(0)
    rgb = rng.random((256, 3))
    assert cm.lab_to_srgb(cm.srgb_to_lab(rgb)) == pytest.approx(rgb, abs=1e-9)
    dark = np.linspace(0.0, 0.02, 32).reshape(-1, 1).repeat(3, axis=1)
    assert cm.lab_to_srgb(cm.srgb_to_lab(dark)) == pytest.approx(dark, abs=1e-9)


def test_delta_e2000_vectorises_over_an_image():
    a, b = np.zeros((4, 5, 3)), np.zeros((4, 5, 3))
    a[..., 0], b[..., 0] = 50.0, 50.0
    a[..., 1], b[..., 2] = 2.5, -2.5
    out = cm.delta_e2000(a, b)
    assert out.shape == (4, 5)
    assert out == pytest.approx(4.3065, abs=1e-4)
