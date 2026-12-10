"""The staging pass's worn changes (tools/assets/scenes/staging_pass.py worn_ends): within a wardrobe row, a shot's
claim of the outfit the wardrobe has just taken off is that change read again, not a new one (12-10: her veil came
back at 3:31, "she raised her veil", after the wardrobe took it off at 3:03)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets" / "scenes"))
import staging_pass as P  # noqa: E402

H = "Helen"
IDS = ["quiet-1", "action-2", "talk-3", "action-4", "talk-5", "action-6"]
PLAN = {i: [{"kind": i.split("-")[0]}] for i in IDS}


def test_claim_back_to_what_the_wardrobe_took_off_is_dropped():
    dflt = {H: {"quiet-1": "veiled", "action-2": "unveiled"}}
    claims = {H: [("action-4", "veiled")]}
    assert P.worn_ends(claims, dflt, IDS, {H: "veiled"}, PLAN) == {}


def test_a_new_outfit_claimed_still_changes():
    dflt = {H: {"quiet-1": "veiled", "action-2": "unveiled"}}
    claims = {H: [("action-4", "cloaked"), ("talk-5", "cloaked")]}
    assert P.worn_ends(claims, dflt, IDS, {H: "veiled"}, PLAN) == {"action-4": {H: "cloaked"}}


def test_without_a_wardrobe_change_claims_work_as_before():
    claims = {H: [("talk-3", "unveiled"), ("action-4", "unveiled"), ("action-6", "veiled")]}
    out = P.worn_ends(claims, {H: {"quiet-1": "veiled"}}, IDS, {H: "veiled"}, PLAN)
    assert out == {"action-4": {H: "unveiled"}, "action-6": {H: "veiled"}}
