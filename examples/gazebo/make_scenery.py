"""Makes scenery.glb, the seabed with rocks, kelp and a wreck. It is in the repository already.

Run with: uv run examples/gazebo/make_scenery.py
"""

import io
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image

SIZE, DEPTH = 120.0, 15.0  # metres
random = np.random.default_rng(4)
WAVES = [  # of the seabed: direction, length and height
    (random.uniform(0, 2 * np.pi), length, height, random.uniform(0, 2 * np.pi))
    for length, height in [(60, 0.9), (43, 0.7), (27, 0.4), (17, 0.22), (11, 0.12), (7, 0.07)]
]


def seabed(x, y):
    """Its height. Flatter around the start, so that there is always water below the vehicle."""
    z = sum(
        height * np.sin(2 * np.pi / length * (np.cos(a) * x + np.sin(a) * y) + phase)
        for a, length, height, phase in WAVES
    )
    return z - DEPTH


def normals(points, faces):
    n = np.zeros_like(points)
    corners = points[faces]
    flat = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    for i in range(3):
        np.add.at(n, faces[:, i], flat)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def grid(rows, columns):
    """Two triangles for each cell of a grid of points."""
    a = (np.arange(rows - 1)[:, None] * columns + np.arange(columns - 1)).ravel()
    return np.concatenate(
        [np.stack([a, a + 1, a + columns + 1], 1), np.stack([a, a + columns + 1, a + columns], 1)]
    )


def surface(x, y, z, uv, both=False):
    """A mesh from arrays of points, seen from one side or both."""
    points = np.stack([x, y, z], -1).reshape(-1, 3)
    faces, uv = grid(*x.shape), np.stack(uv, -1).reshape(-1, 2)
    n = normals(points, faces)
    if both:
        faces = np.concatenate([faces, faces[:, ::-1] + len(points)])
        points, n, uv = np.concatenate([points] * 2), np.concatenate([n, -n]), np.tile(uv, (2, 1))
    return points, n, uv, faces


def join(meshes):
    first = np.cumsum([0] + [len(m[0]) for m in meshes])
    parts = [np.concatenate([m[i] for m in meshes]) for i in range(3)]
    return (*parts, np.concatenate([m[3] + k for m, k in zip(meshes, first, strict=False)]))


def sand():
    x, y = np.meshgrid(np.linspace(-SIZE / 2, SIZE / 2, 65), np.linspace(-SIZE / 2, SIZE / 2, 65))
    return surface(x, y, seabed(x, y), (x / 6, y / 6))


def rock(x, y, radius):
    around, up = np.meshgrid(np.linspace(0, 2 * np.pi, 15), np.linspace(-np.pi / 2, np.pi / 2, 9))
    d = np.stack([np.cos(up) * np.cos(around), np.cos(up) * np.sin(around), np.sin(up)], -1)
    bumps = sum(0.13 * np.sin(d @ random.normal(size=3) * 3 + random.uniform(0, 6)) for _ in "1234")
    d *= (radius * (1 + bumps))[..., None]
    p = d * [1, random.uniform(0.7, 1.2), random.uniform(0.55, 0.8)] + [x, y, seabed(x, y)]
    return surface(*np.moveaxis(p, -1, 0), (around * radius / 2, up * radius / 2))


def leaf(x, y, height):
    """A ribbon that stands upright and bends."""
    t, side = np.meshgrid(np.linspace(0, 1, 7), [-1, 1], indexing="ij")
    a, phase = random.uniform(0, 2 * np.pi, 2)
    width = 0.13 * np.sin(np.pi * np.clip(t * 0.9 + 0.1, 0, 1)) ** 0.6 * side
    twist = a + 2.5 * t
    bend = 0.35 * height * t**1.6
    px = x + bend * np.cos(phase) * 0.6 + 0.12 * np.sin(7 * t + phase) + width * np.cos(twist)
    py = y + bend * np.sin(phase) * 0.6 + width * np.sin(twist)
    return surface(px, py, seabed(x, y) + height * t, (side * 0.1 + 0.5, t * height), True)


def wreck(x, y, yaw):
    """The hull of a wooden boat, 11 m long, on its side."""
    along, around = np.meshgrid(np.linspace(-1, 1, 25), np.linspace(-1, 1, 13), indexing="ij")
    beam = 1.7 * (1 - np.abs(along) ** 2.6) ** 0.8 + 0.04
    px, py = 5.5 * along + 0.7 * around**2 * along, beam * np.sin(around * np.pi / 2)
    pz = -1.7 * np.cos(around * np.pi / 2) * (1 - 0.25 * along**4) + 0.5 * along**2
    hull = np.stack([px, py, pz], -1)
    parts = [(hull, (along * 5.5, around * 3))]
    for k in range(-4, 5):  # ribs that are left of the deck
        s, w = np.meshgrid(np.linspace(-1, 1, 7), [-0.08, 0.08], indexing="ij")
        b = 1.7 * (1 - abs(k / 5.0) ** 2.6) ** 0.8
        beam_ = np.stack([k * 1.1 + w, s * b, 0.12 - 0.1 * s**2 + 0.5 * (k / 5) ** 2], -1)
        parts.append((beam_, (s, w)))
    c, s = np.cos(0.5), np.sin(0.5)
    tilt = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    c, s = np.cos(yaw), np.sin(yaw)
    turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    at = np.array([x, y, seabed(x, y) + 1.2])
    return join(
        [surface(*np.moveaxis(p @ (turn @ tilt).T + at, -1, 0), uv, True) for p, uv in parts]
    )


def texture(dark, light, stretch=(1, 1), size=256):
    """A picture without seams, made of noise. ``stretch`` gives it a direction."""
    f = np.stack(np.meshgrid(np.fft.fftfreq(size), np.fft.fftfreq(size), indexing="ij"), -1)
    f = np.linalg.norm(f * stretch, axis=-1)
    f[0, 0] = 1
    white = np.fft.fft2(random.normal(size=(size, size)))
    z = np.fft.ifft2(np.where(f < 1, white / (f + 0.01) ** 1.1, 0)).real
    z = np.clip((z - z.mean()) / z.std() / 5 + 0.5, 0, 1)[..., None]
    picture = Image.fromarray(np.uint8(np.array(dark) * (1 - z) + np.array(light) * z))
    file = io.BytesIO()
    picture.save(file, "JPEG", quality=80)
    return file.getvalue()


def scatter(count, inner, outer):
    r, a = np.sqrt(random.uniform(inner**2, outer**2, count)), random.uniform(0, 2 * np.pi, count)
    return zip(r * np.cos(a), r * np.sin(a), strict=True)


def glb(parts):
    """The file format is described at https://registry.khronos.org/glTF."""
    blob, views, accessors, meshes, materials, images = b"", [], [], [], [], []

    def store(data):
        nonlocal blob
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)})
        blob += data + b"\0" * (-len(data) % 4)
        return len(views) - 1

    def accessor(a, kind, component):
        extra = {"min": a.min(0).tolist(), "max": a.max(0).tolist()} if a.ndim == 2 else {}
        accessors.append({"bufferView": store(a.tobytes()), "componentType": component,
                          "count": len(a), "type": kind, **extra})  # fmt: skip
        return len(accessors) - 1

    y_up = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float32)
    for name, ((points, n, uv, faces), picture) in parts.items():
        images.append({"bufferView": store(picture), "mimeType": "image/jpeg"})
        k = len(images) - 1
        look = {"baseColorTexture": {"index": k}, "metallicFactor": 0, "roughnessFactor": 1}
        materials.append({"name": name, "pbrMetallicRoughness": look})
        attributes = {
            "POSITION": accessor(np.float32(points) @ y_up.T, "VEC3", 5126),
            "NORMAL": accessor(np.float32(n) @ y_up.T, "VEC3", 5126),
            "TEXCOORD_0": accessor(np.float32(uv), "VEC2", 5126),
        }
        index = accessor(np.uint16(faces.ravel()), "SCALAR", 5123)
        meshes.append({"name": name, "primitives": [
            {"attributes": attributes, "indices": index, "material": k}]})  # fmt: skip
    number = range(len(meshes))
    text = json.dumps({
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": list(number)}],
        "nodes": [{"mesh": k} for k in number], "meshes": meshes, "materials": materials,
        "textures": [{"source": k, "sampler": 0} for k in number], "samplers": [{}],
        "images": images, "accessors": accessors, "bufferViews": views,
        "buffers": [{"byteLength": len(blob)}],
    }).encode()  # fmt: skip
    text += b" " * (-len(text) % 4)
    chunks = struct.pack("<I4s", len(text), b"JSON") + text
    chunks += struct.pack("<I4s", len(blob), b"BIN\0") + blob
    return struct.pack("<4sII", b"glTF", 2, 12 + len(chunks)) + chunks


if __name__ == "__main__":
    rocks = [rock(x, y, random.uniform(0.3, 1.0)) for x, y in scatter(45, 5, 50)]
    rocks += [rock(9 + dx, 6 + dy, 1.6) for dx, dy in [(0, 0), (1.8, 1), (0.4, 2.2)]]
    kelp = []
    for x, y in [(7, -6), (-8, 7), (15, 10), (-12, -9), (3, 16), (22, -5), *scatter(12, 18, 45)]:
        for dx, dy in random.normal(0, 0.9, (18, 2)):
            kelp.append(leaf(x + dx, y + dy, random.uniform(2, 5.5)))
    file = Path(__file__).with_name("scenery.glb")
    file.write_bytes(glb({
        "sand": (sand(), texture((150, 130, 92), (222, 204, 160))),
        "rocks": (join(rocks), texture((52, 56, 54), (138, 134, 120))),
        "kelp": (join(kelp), texture((38, 62, 18), (120, 140, 48), (6, 1))),
        "wreck": (wreck(16, 1, 0.7), texture((40, 30, 24), (122, 96, 70), (8, 1))),
    }))  # fmt: skip
    print(f"{file}: {file.stat().st_size / 1000:.0f} kB")
