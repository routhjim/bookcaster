"""A thing worn on the head is fitted by its own width and seated by its own hollow (12-17: every head thing was
sized as a helmet, 1.25 heads tall with its rim under the chin; a paper crown stood 56 cm wide over the face)."""
import importlib.util
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
_s = importlib.util.spec_from_file_location("pose_hf", os.path.join(HERE, "..", "assets", "scenes", "ue", "pose.py"))
PO = importlib.util.module_from_spec(_s)
_s.loader.exec_module(PO)
TOP, CHIN = 1.80, 1.56
HH = TOP - CHIN


def ring(r, h, n=40, levels=12, z0=0.0):
    return [[r * math.cos(2 * math.pi * a / n), r * math.sin(2 * math.pi * a / n), z0 + h * l / (levels - 1)]
            for a in range(n) for l in range(levels)]


def disc(r, z, n=12, rings=6):
    return [[r * q / rings * math.cos(2 * math.pi * a / n), r * q / rings * math.sin(2 * math.pi * a / n), z]
            for a in range(n) for q in range(rings + 1)]


def test_a_crown_sits_as_a_band_at_the_brow():
    fit = PO.head_fit(ring(0.105, 0.145))
    assert fit["hollow_m"] == 0.0 and abs(fit["width_m"] - 0.21) < 0.01
    k, z = PO.head_seat(fit, TOP, CHIN)
    assert abs(fit["width_m"] * k - 0.9 * HH) < 1e-3          # as wide as a head, not three heads
    assert abs(z - (TOP - 0.28 * HH)) < 1e-6                  # its rim at the brow: the face is clear
    assert z + fit["height_m"] * k > TOP                      # its points over the head's top


def test_a_helmet_goes_down_over_the_head():
    pts = ring(0.12, 0.30) + disc(0.12, 0.30)
    fit = PO.head_fit(pts)
    assert abs(fit["hollow_m"] - 0.30) < 0.01
    k, z = PO.head_seat(fit, TOP, CHIN)
    assert z < CHIN + 0.2 * HH and z >= CHIN - 0.15 * HH - 1e-9


def test_a_brim_does_not_size_a_hat():
    pts = ring(0.10, 0.12) + disc(0.10, 0.12) + ring(0.20, 0.004, levels=2)
    fit = PO.head_fit(pts)
    assert abs(fit["width_m"] - 0.20) < 0.01                  # the crown's width, not the brim's 40 cm
    k, z = PO.head_seat(fit, TOP, CHIN)
    assert z <= TOP - 0.28 * HH + 1e-9 and z > CHIN


def test_too_few_points_is_no_fit():
    assert PO.head_fit([[0, 0, 0]] * 5) is None
