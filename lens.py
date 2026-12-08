"""Find out how wide the camera could see, from the video file itself.

iPhones save a "35mm-equivalent focal length" inside each video (for example 24).
That number tells us the field of view, which we need to turn a box height
in pixels into a distance in meters.

A .mov/.mp4 file is a tree of "atoms" (boxes). Each atom starts with
4 bytes of size and 4 letters of type, like b"moov". The camera details
live in "meta" atoms, as a list of names ("keys") and a list of values ("ilst").

Usage (to check one video):
    .venv/bin/python lens.py path/to/clip.mov
"""

import math
import struct
import sys

# Used when a video has no lens information (for example, from another app).
# A typical phone main camera is about 26mm-equivalent.
DEFAULT_35MM = 26.0

# On the 35mm-equivalent scale, the long side of a phone's 4:3 sensor is
# about 34.6 mm (the diagonal is 43.3 mm). 16:9 video keeps that long side.
LONG_SIDE_MM = 34.6

FOCAL_KEY = "com.apple.quicktime.camera.focal_length.35mm_equivalent"


def _atoms(data, start, end):
    """Yield (type, content_start, content_end) for each atom between start and end."""
    i = start
    while i + 8 <= end:
        size, kind = struct.unpack(">I4s", data[i : i + 8])
        header = 8
        if size == 1:  # a 64-bit size follows
            size = struct.unpack(">Q", data[i + 8 : i + 16])[0]
            header = 16
        elif size == 0:  # runs to the end
            size = end - i
        if size < header:
            return
        yield kind, i + header, i + size
        i += size


def _meta_values(data, start, end, found):
    """Look through atoms for metadata, adding name -> text to the found dict."""
    for kind, s, e in _atoms(data, start, end):
        if kind in (b"moov", b"trak", b"udta", b"mdia", b"minf"):
            _meta_values(data, s, e, found)
        elif kind == b"meta":
            # Some meta atoms start with 4 extra bytes of version/flags.
            if data[s : s + 4] == b"\0\0\0\0" and data[s + 4 : s + 8] != b"hdlr":
                s += 4
            children = {k: (a, b) for k, a, b in _atoms(data, s, e)}
            if b"keys" not in children or b"ilst" not in children:
                continue
            ks, _ = children[b"keys"]
            names = []
            count = struct.unpack(">I", data[ks + 4 : ks + 8])[0]
            p = ks + 8
            for _ in range(count):
                size = struct.unpack(">I", data[p : p + 4])[0]
                names.append(data[p + 8 : p + size].decode("utf-8", "replace"))
                p += size
            for item, a, b in _atoms(data, *children[b"ilst"]):
                index = struct.unpack(">I", item)[0]
                if not 1 <= index <= len(names):
                    continue
                for sub, c, d in _atoms(data, a, b):
                    if sub == b"data" and struct.unpack(">I", data[c : c + 4])[0] == 1:
                        found[names[index - 1]] = data[c + 8 : d].decode("utf-8", "replace")


def focal_35mm(path):
    """Return the 35mm-equivalent focal length saved in the video, or None."""
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        return None
    found = {}
    try:
        _meta_values(data, 0, len(data), found)
    except struct.error:
        return None
    try:
        return float(found[FOCAL_KEY])
    except (KeyError, ValueError):
        return None


def long_side_fov_deg(path):
    """Field of view across the long side of the frame, in degrees, and where it came from."""
    mm = focal_35mm(path)
    source = "from the video"
    if mm is None or mm <= 0:
        mm = DEFAULT_35MM
        source = "a typical phone camera (the video had no lens info)"
    fov = math.degrees(2 * math.atan((LONG_SIDE_MM / 2) / mm))
    return fov, mm, source


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        fov, mm, source = long_side_fov_deg(arg)
        print(f"{arg}: {mm:g}mm-equivalent -> {fov:.1f}° across the long side ({source})")
