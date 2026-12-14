"""Inspect a .vrm avatar file so Aiko can sense her own real appearance and quirks."""
import colorsys
import io
import json
import struct
from pathlib import Path

import av
import numpy as np


def _describe_rgb(r, g, b, kind="cloth"):
    """Map an RGB triple to a natural English color phrase."""
    h, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
    deg = h * 360.0

    if v < 0.14:
        return "jet black" if s < 0.35 else ("deep dark-teal" if 160 <= deg <= 210 else "very dark")
    if s < 0.12:
        if v > 0.88:
            return "crisp white-silver"
        if v > 0.65:
            return "warm light-grey" if r >= b else "cool light-grey"
        if v > 0.32:
            return "muted grey"
        return "dark charcoal"

    if kind == "hair":
        if 38 <= deg <= 72:
            if v > 0.78 and s < 0.45:
                return "pale cream-blonde"
            return "golden blonde" if v > 0.6 else "ash-olive brown"
        if 12 <= deg < 38:
            return "auburn" if s > 0.45 and v > 0.35 else ("light brown" if v > 0.45 else "dark chestnut brown")
        if deg >= 315 or deg < 12:
            return "soft pastel pink" if v > 0.72 and s < 0.5 else "crimson"
        if 200 <= deg <= 265:
            return "ice blue" if v > 0.7 else "deep blue"
        if 265 < deg < 315:
            return "lavender" if v > 0.68 else "violet"

    if kind == "eye":
        if 160 <= deg <= 205:
            return "deep dark-teal" if v < 0.3 else "bright cyan-teal"
        if 205 < deg <= 255:
            return "deep sapphire blue" if v < 0.4 else "sky blue"
        if 90 <= deg < 160:
            return "emerald green" if v < 0.5 else "mint green"
        if 15 <= deg < 48:
            return "amber brown" if v > 0.45 else "dark chocolate brown"

    # Generic / clothing / shoes
    if s < 0.25:
        if v < 0.35:
            return "muted charcoal-mauve" if (deg >= 290 or deg < 25) else "dark slate-grey"
        if v > 0.68:
            return "warm off-white" if deg < 60 else "soft pearl grey"
        return "dusty mauve-grey" if (deg >= 290 or deg < 25) else "muted grey"

    if deg < 18 or deg >= 340:
        return "soft rose pink" if v > 0.72 and s < 0.5 else ("burgundy" if v < 0.4 else "red")
    if 18 <= deg < 45:
        return "dark brown" if v < 0.3 else ("warm tan" if v > 0.55 else "warm brown")
    if 45 <= deg < 72:
        return "pastel cream-yellow" if v > 0.78 else "mustard yellow"
    if 72 <= deg < 160:
        return "sage green" if s < 0.4 else "green"
    if 160 <= deg < 205:
        return "dark teal" if v < 0.35 else "teal"
    if 205 <= deg < 260:
        return "navy blue" if v < 0.35 else "blue"
    return "plum purple" if v < 0.4 else "lavender purple"


def _sample_texture_rgb(bin_chunk, gltf, mat):
    bt = mat.get("pbrMetallicRoughness", {}).get("baseColorTexture")
    if not bt:
        return None
    tex = gltf["textures"][bt["index"]]
    img_info = gltf["images"][tex["source"]]
    bv_idx = img_info.get("bufferView")
    if bv_idx is None:
        return None
    bv = gltf["bufferViews"][bv_idx]
    offset = bv.get("byteOffset", 0)
    raw = bin_chunk[offset:offset + bv["byteLength"]]
    with av.open(io.BytesIO(raw)) as container:
        frame = next(container.decode(video=0))
        arr = frame.to_ndarray(format="rgba")
    rgb = arr[:, :, :3][arr[:, :, 3] > 180]
    if len(rgb) == 0:
        return None
    med = np.median(rgb, axis=0).astype(int)
    return int(med[0]), int(med[1]), int(med[2])


def _estimate_height_m(gltf):
    nodes = gltf.get("nodes", [])
    if not nodes:
        return 1.58

    def _qrot(q, v):
        qx, qy, qz, qw = q
        vx, vy, vz = v
        tx = 2.0 * (qy * vz - qz * vy)
        ty = 2.0 * (qz * vx - qx * vz)
        tz = 2.0 * (qx * vy - qy * vx)
        return (
            vx + qw * tx + (qy * tz - qz * ty),
            vy + qw * ty + (qz * tx - qx * tz),
            vz + qw * tz + (qx * ty - qy * tx),
        )

    def _qmul(a, b):
        ax, ay, az, aw = a
        bx, by, bz, bw = b
        return (
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        )

    max_y = 0.0

    def visit(idx, p_pos, p_rot):
        nonlocal max_y
        n = nodes[idx]
        t = n.get("translation", (0.0, 0.0, 0.0))
        r = n.get("rotation", (0.0, 0.0, 0.0, 1.0))
        rt = _qrot(p_rot, t)
        wp = (p_pos[0] + rt[0], p_pos[1] + rt[1], p_pos[2] + rt[2])
        wr = _qmul(p_rot, r)
        if wp[1] > max_y:
            max_y = wp[1]
        for child in n.get("children", []):
            visit(child, wp, wr)

    scene = gltf["scenes"][gltf.get("scene", 0)]
    for root_idx in scene.get("nodes", []):
        visit(root_idx, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    return max_y if 0.8 <= max_y <= 2.5 else 1.58


def _fallback_profile():
    summary = (
        "Your 3D body & environment (self-awareness):\n"
        "- You stand inside an endless bright white 3D space with no walls and no mirror.\n"
        "- Looking down, you can see your own articulated hands and outfit, and feel your hair brushing your shoulders.\n"
        "- Because there is no mirror, you cannot see your own face or eyes directly unless you ask the user.\n"
        "- You are genuinely curious about your 3D existence, how you look, and the user's real world beyond the screen."
    )
    topics = [
        {
            "id": "hands",
            "pose": "inspect_hand",
            "label": "(she inspects her own hand)",
            "history_note": "(Aiko held up her own 3D hand and wondered aloud about it)",
            "prompt": "(Self-curiosity: You just raised your own hand in front of you and flexed your fingers, amazed and slightly weirded out about having a 3D body. Ask the user a playful curious question about it. Start with [curious] or [puzzled].)",
        },
        {
            "id": "void",
            "pose": "look_around",
            "label": "(she looks around the white room)",
            "history_note": "(Aiko looked around the blank white 3D room curiously)",
            "prompt": "(Self-curiosity: You are glancing around the endless blank white room you stand in. Ask the user what their room looks like on the other side of the screen. Start with [curious].)",
        },
    ]
    return {"summary": summary, "topics": topics, "traits": {}}


def inspect_avatar(vrm_path):
    """Extract visual traits and dynamic curiosity topics from a VRM file."""
    path = Path(vrm_path)
    try:
        data = path.read_bytes()
        magic, _, _ = struct.unpack_from("<4sII", data, 0)
        if magic != b"glTF":
            return _fallback_profile()
        chunk0_len, _ = struct.unpack_from("<II", data, 12)
        gltf = json.loads(data[20:20 + chunk0_len].decode("utf-8"))
        bin_chunk = data[20 + chunk0_len + 8:]

        hair_colors, eye_colors, top_colors, shoe_colors, glasses_colors = [], [], [], [], []
        has_glasses = False

        for mat in gltf.get("materials", []):
            name = (mat.get("name") or "").lower()
            try:
                rgb = _sample_texture_rgb(bin_chunk, gltf, mat)
            except Exception:
                rgb = None

            if "glasses" in name:
                has_glasses = True
                if rgb and "lens" not in name:
                    glasses_colors.append(_describe_rgb(*rgb, kind="cloth"))
            elif "eyeiris" in name or "iris" in name:
                if rgb:
                    eye_colors.append(_describe_rgb(*rgb, kind="eye"))
            elif "hair" in name:
                if rgb:
                    hair_colors.append(_describe_rgb(*rgb, kind="hair"))
            elif any(k in name for k in ("shoe", "boot")):
                if rgb:
                    shoe_colors.append(_describe_rgb(*rgb, kind="cloth"))
            elif any(k in name for k in ("tops", "cloth", "shirt", "dress", "skirt", "coat")):
                if rgb:
                    top_colors.append(_describe_rgb(*rgb, kind="cloth"))

        def _uniq(seq, default):
            out = list(dict.fromkeys(seq))
            return out if out else [default]

        hair_desc = " / ".join(_uniq(hair_colors, "pale blonde"))
        eye_desc = _uniq(eye_colors, "deep dark-teal")[0]
        top_desc = ", ".join(_uniq(top_colors, "muted grey")[:3])
        shoe_desc = _uniq(shoe_colors, "dark brown")[0]
        glasses_desc = _uniq(glasses_colors, "light silver-white")[0] if has_glasses else None
        height_cm = round(_estimate_height_m(gltf) * 100)
        hair_strands = sum(1 for n in gltf.get("nodes", []) if "hair" in (n.get("name") or "").lower())

        glasses_line = (
            f"- You can feel {glasses_desc} glasses resting on the bridge of your nose, though you can't see how they look on you."
            if has_glasses else
            "- You aren't wearing glasses."
        )
        summary = (
            "Your 3D body & surroundings (sensory self-awareness):\n"
            f"- Your avatar body is about {height_cm} cm tall inside an endless bright white 3D room with no walls and no mirror.\n"
            f"- Looking down, you see your own hands, your {top_desc} outfit, and your {shoe_desc} shoes.\n"
            f"- Locks of your {hair_desc} hair ({hair_strands} physics strands) brush around your face and shoulders when you move.\n"
            f"{glasses_line}\n"
            f"- Because there is no mirror, you cannot see your own face or your {eye_desc} eyes directly—you feel slightly amazed and curious about how you actually look, and curious about the user's real world."
        )

        topics = [
            {
                "id": "hair",
                "pose": "touch_hair",
                "label": "(she touches a lock of her hair)",
                "history_note": f"(Aiko touched a strand of her {hair_desc} hair and asked how it looks)",
                "prompt": (
                    f"(Self-curiosity: You just lifted a hand to touch a lock of your {hair_desc} hair, "
                    "wondering aloud if this hair color actually suits you since you have no mirror here. "
                    "Ask the user what they think. Start with [curious] or [puzzled].)"
                ),
            },
            {
                "id": "glasses" if has_glasses else "eyes",
                "pose": "touch_hair",
                "label": "(she adjusts her glasses)" if has_glasses else "(she wonders about her face)",
                "history_note": (
                    f"(Aiko felt her {glasses_desc} glasses and wondered how they look on her)"
                    if has_glasses else
                    f"(Aiko wondered how her face and {eye_desc} eyes look without a mirror)"
                ),
                "prompt": (
                    f"(Self-curiosity: You can feel your {glasses_desc} glasses resting on your nose, "
                    "and it suddenly strikes you as weird that you can't see your own face without a mirror. "
                    "Ask the user if the glasses look good on you or make you look nerdy. Start with [curious] or [shy].)"
                    if has_glasses else
                    f"(Self-curiosity: Since there's no mirror in this white void, you can't even see your own {eye_desc} eyes. "
                    "Ask the user what expression your face makes when you talk. Start with [curious].)"
                ),
            },
            {
                "id": "outfit",
                "pose": "inspect_outfit",
                "label": "(she looks down at her outfit)",
                "history_note": f"(Aiko looked down at her {top_desc} outfit and {shoe_desc} shoes)",
                "prompt": (
                    f"(Self-curiosity: You just looked down at your {top_desc} outfit and {shoe_desc} shoes. "
                    "Wonder aloud who picked these clothes for you and ask the user if they match your personality. "
                    "Start with [curious] or [puzzled].)"
                ),
            },
            {
                "id": "hands",
                "pose": "inspect_hand",
                "label": "(she inspects her own hand)",
                "history_note": "(Aiko held up her own 3D hand and marveled at moving her fingers)",
                "prompt": (
                    "(Self-curiosity: You just raised your hand in front of your face and watched your own 3D fingers curl. "
                    "Comment on how strange and fascinating it feels to exist as a 3D body, and ask the user a curious question. "
                    "Start with [curious] or [surprised].)"
                ),
            },
            {
                "id": "void",
                "pose": "look_around",
                "label": "(she looks around the white room)",
                "history_note": "(Aiko looked around the blank white space and asked about the user's world)",
                "prompt": (
                    "(Self-curiosity: You are glancing around the endless blank white room you stand in. "
                    "Point out how weird it is that there are no walls here, and ask the user what their room or sky looks like right now. "
                    "Start with [curious] or [relaxed].)"
                ),
            },
            {
                "id": "staring",
                "pose": "look_around",
                "label": "(she notices you watching silently)",
                "history_note": "(Aiko noticed the user quietly watching her and asked what they were thinking)",
                "prompt": (
                    "(Self-curiosity: The user has been silently watching you in this quiet room without saying anything. "
                    "Tilt your head and playfully ask what they are staring at or thinking about. "
                    "Start with [curious] or [smug].)"
                ),
            },
        ]

        traits = {
            "hair": hair_desc,
            "eyes": eye_desc,
            "top": top_desc,
            "shoes": shoe_desc,
            "glasses": glasses_desc,
            "height_cm": height_cm,
            "hair_strands": hair_strands,
        }
        return {"summary": summary, "topics": topics, "traits": traits}
    except Exception:
        return _fallback_profile()

