"""Handwritten camera-specific visual checkpoint baseline for the cup task.

This is a small pixel heuristic calibrated against four wrist-camera training
replay frames. It makes no generalized object-recognition claim and uses no
learned model, private context, proprioception, or ground-truth state.
"""

THRESHOLD_VERSION = "cup_wrist_replay_v1"


def _rgb(pixel):
    if isinstance(pixel, int):
        return pixel, pixel, pixel
    values = tuple(pixel)
    if len(values) < 3:
        return (values[0],) * 3
    return int(values[0]), int(values[1]), int(values[2])


def _pixels_and_size(image):
    """Return a pixel accessor and dimensions for PIL images or HWC sequences."""
    if hasattr(image, "getdata") and hasattr(image, "size"):
        width, height = image.size
        pixels = image.getdata()
        return width, height, lambda x, y: pixels[y * width + x]
    height = len(image)
    width = len(image[0]) if height else 0
    return width, height, lambda x, y: image[y][x]


def scripted_wrist_decision(image) -> dict:
    """Classify the scripted cup-task wrist checkpoint as ACCEPT/REVISE/VERIFY.

    The replay-specific cue is a dark cup interior clipped at either image edge
    above the gripper band. A centered dark region is not sufficient evidence.
    """
    width, height, pixel_at = _pixels_and_size(image)
    if width <= 0 or height <= 0:
        raise ValueError("image must have nonzero width and height")

    lum_sum = 0.0
    bright_count = 0
    dark_count = 0
    sample_count = width * height
    for y in range(height):
        for x in range(width):
            r, g, b = _rgb(pixel_at(x, y))
            lum = (r + g + b) / 3.0
            lum_sum += lum
            bright_count += lum >= 200

    y0, y1 = int(.35 * height), max(int(.35 * height) + 1, int(.78 * height))
    y1 = min(height, y1)
    edge_width = max(1, int(.05 * width))
    left_count = right_count = 0
    left_total = right_total = 0
    for y in range(y0, y1):
        for x in range(width):
            r, g, b = _rgb(pixel_at(x, y))
            dark = max(r, g, b) < 90
            if dark:
                dark_count += 1
            if x < edge_width:
                left_total += 1
                left_count += dark
            if x >= width - edge_width:
                right_total += 1
                right_count += dark

    mean_luminance = lum_sum / sample_count
    bright_fraction = bright_count / sample_count
    left_fraction = left_count / left_total if left_total else 0.0
    right_fraction = right_count / right_total if right_total else 0.0
    if mean_luminance < 5 and bright_fraction < .01:
        decision = "VERIFY"
    elif left_fraction > .10 or right_fraction > .10:
        decision = "ACCEPT"
    else:
        decision = "REVISE"
    return {
        "decision": decision,
        "diagnostics": {
            "threshold_version": THRESHOLD_VERSION,
            "width": width,
            "height": height,
            "mean_luminance": mean_luminance,
            "bright_fraction": bright_fraction,
            "dark_region_pixels": dark_count,
            "left_edge_dark_fraction": left_fraction,
            "right_edge_dark_fraction": right_fraction,
            "dark_pixel_max_rgb_below": 90,
            "edge_dark_fraction_above": .10,
            "black_mean_luminance_below": 5,
            "black_bright_fraction_below": .01,
        },
    }
