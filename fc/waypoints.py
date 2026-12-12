"""Load taught waypoints.

hand_open    : hand shape ABOVE the weight (approach), incl. the taught approach wrist angle (#1)
hand_pinch   : hand shape AT the grasp (fingers lightly touching), incl. the taught grasp wrist angle (#2)

Derived (hand.curl_others, default on):
approach     : hand_open, but the fingers NOT in grip.fingers (ring / pinky) already in their GRASP (curled)
               position -> curled BEFORE the hand goes down, never hit the table. Grip fingers + wrist: taught open.
release      : only the grip fingers open (taught open), the others stay curled, wrist stays at the GRASP
               wrist -> letting go never swings the wrist or uncurls fingers next to the table / block.
"""
import yaml

ALL_FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def _is_other(j: str, grip_fingers) -> bool:
    """Joint of a finger that does NOT squeeze (curled out of the way)."""
    f = j.split("_")[0]
    return f in ALL_FINGERS and f not in grip_fingers


def approach_hand(wp: dict, curl_others: bool = True, grip_fingers=("thumb", "index")) -> dict:
    a = dict(wp["hand_open"])
    if curl_others:
        for j, v in wp["hand_pinch"].items():
            if _is_other(j, grip_fingers) and v is not None:
                a[j] = v
    return a


def release_hand(wp: dict, curl_others: bool = True, grip_fingers=("thumb", "index")) -> dict:
    r = approach_hand(wp, curl_others, grip_fingers)
    if wp["hand_pinch"].get("wrist") is not None:
        r["wrist"] = wp["hand_pinch"]["wrist"]
    return r


def load_waypoints(path: str, cfg: dict) -> dict:
    wp = yaml.safe_load(open(path))
    if "hand_open" in wp and "hand_pinch" in wp:
        if cfg["hand"].get("lock_wrist", False) and wp["hand_pinch"].get("wrist") is not None:
            wp["hand_open"]["wrist"] = wp["hand_pinch"]["wrist"]          # legacy: one wrist everywhere
        curl = cfg["hand"].get("curl_others", True)
        gf = tuple(cfg["grip"].get("fingers", ("thumb", "index")))
        wp["hand_open_taught"] = dict(wp["hand_open"])
        wp["hand_release"] = release_hand(wp, curl, gf)
        wp["hand_open"] = approach_hand(wp, curl, gf)                    # everything that "opens" uses this
    return wp
