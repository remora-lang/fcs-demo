#!/usr/bin/env python3
"""Generate the stereo arena: world SDF + procedural textures.

Stereo matching (SGBM) needs surface texture: on a flat, single-colour wall
every pixel looks the same, so no disparity can be found. This script paints
every wall, the floor, the pillars and the crates with random, non-repeating
texture (multi-scale noise, irregular blocks and paint splotches), with a
texture image per wall sized to its proportions so it is not stretched.

Outputs (both committed, so you only need to re-run this after editing it):
  stereo-sim/worlds/stereo_walls.sdf
  stereo-sim/models/arena_textures/materials/textures/*.jpg

Run inside the container (needs numpy + OpenCV):
  python3 ~/fcs-demo/stereo-sim/scripts/generate_world.py
"""
import os

import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
TEX_DIR = os.path.join(ROOT, 'models', 'arena_textures', 'materials', 'textures')
TEX_URI = 'model://arena_textures/materials/textures'
WORLD_FILE = os.path.join(ROOT, 'worlds', 'stereo_walls.sdf')

PPM = 128         # texture pixels per metre on walls (dense enough for close-range matching)
H = 3.0           # wall height [m]
T = 0.3           # wall thickness [m]
A = 15.0          # half-size of the arena [m]

TINTS = {
    'concrete': (0.75, 0.72, 0.68), 'red': (0.85, 0.25, 0.20), 'blue': (0.25, 0.42, 0.85),
    'green': (0.25, 0.68, 0.32), 'yellow': (0.95, 0.80, 0.25), 'orange': (0.95, 0.55, 0.20),
    'purple': (0.60, 0.35, 0.78), 'white': (0.90, 0.90, 0.88), 'wood': (0.62, 0.45, 0.28),
    'floor': (0.60, 0.60, 0.58),
}
_written = {}


def noise(rng, w, h, scales=(96, 48, 24, 12, 6, 3)):
    """Multi-scale value noise in [0, 1]."""
    out = np.zeros((h, w), np.float32)
    total = 0.0
    for i, s in enumerate(scales):
        amp = 0.6 ** i
        small = rng.random((max(2, h // s + 2), max(2, w // s + 2))).astype(np.float32)
        out += amp * cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
        total += amp
    out /= total
    return np.clip((out - out.min()) / (np.ptp(out) + 1e-6), 0, 1)


def make_texture(name, w_m, h_m, tint, seed, ppm=PPM, blocks=True, grid_every=None):
    """Write a texture of w_m x h_m metres and return its model:// URI."""
    key = (name, w_m, h_m)
    if key in _written:
        return _written[key]
    w, h = max(64, int(w_m * ppm)), max(64, int(h_m * ppm))
    rng = np.random.default_rng(seed)
    shade = 0.55 + 0.6 * (noise(rng, w, h) - 0.5)
    if blocks:
        # Irregular blocks (random widths per course) with per-block brightness.
        y = 0
        while y < h:
            bh = int(rng.integers(int(0.18 * ppm), int(0.35 * ppm)))
            x = -int(rng.integers(0, int(0.5 * ppm)))
            while x < w:
                bw = int(rng.integers(int(0.25 * ppm), int(0.9 * ppm)))
                shade[y:y + bh, max(x, 0):x + bw] *= rng.uniform(0.75, 1.25)
                x += bw
                cv2.line(shade, (x, y), (x, y + bh), 0.35, max(1, ppm // 40))
            y += bh
            cv2.line(shade, (0, y), (w, y), 0.35, max(1, ppm // 40))
    # Paint splotches: strong, unique features that make matching unambiguous.
    # Mostly small ones, so close-up views still contain several features.
    for _ in range(int(w * h / (ppm * ppm) * 40)):
        c = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        r = int(max(2, min(ppm // 6, rng.pareto(1.5) * ppm / 40 + 2)))
        cv2.circle(shade, c, r, float(rng.uniform(0.15, 1.4)), -1, lineType=cv2.LINE_AA)
    if grid_every:
        step = int(grid_every * ppm)
        for p in range(0, max(w, h) + 1, step):
            cv2.line(shade, (p, 0), (p, h), 0.25, 3)
            cv2.line(shade, (0, p), (w, p), 0.25, 3)
    shade = cv2.GaussianBlur(shade, (3, 3), 0)
    rgb = np.clip(shade[..., None] * np.array(tint, np.float32)[None, None, :], 0, 1)
    bgr = (rgb[..., ::-1] * 255).astype(np.uint8)
    fname = f'{name}.jpg'
    cv2.imwrite(os.path.join(TEX_DIR, fname), bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])
    _written[key] = f'{TEX_URI}/{fname}'
    return _written[key]


def material(tex_uri):
    return (f'<material><ambient>1 1 1 1</ambient><diffuse>1 1 1 1</diffuse><specular>0.05 0.05 0.05 1</specular>'
            f'<pbr><metal><albedo_map>{tex_uri}</albedo_map><roughness>0.9</roughness><metalness>0</metalness>'
            f'</metal></pbr></material>')


def box(name, x, y, z, sx, sy, sz, tex_uri, yaw=0.0, collide=True):
    col = f'<collision name="collision"><geometry><box><size>{sx} {sy} {sz}</size></box></geometry></collision>' if collide else ''
    return f'''
    <model name="{name}">
      <static>true</static>
      <pose>{x} {y} {z} 0 0 {yaw}</pose>
      <link name="link">
        {col}
        <visual name="visual"><geometry><box><size>{sx} {sy} {sz}</size></box></geometry>{material(tex_uri)}</visual>
      </link>
    </model>'''


def wall(name, color, seed, along, c, a0, a1, h=H, z0=0.0):
    """Wall running along 'x' (at y=c) or 'y' (at x=c) from a0 to a1."""
    length = abs(a1 - a0)
    tex = make_texture(f'wall_{name}', length, h, TINTS[color], seed)
    mid = (a0 + a1) / 2
    if along == 'x':
        return box(f'wall_{name}', mid, c, z0 + h / 2, length, T, h, tex)
    return box(f'wall_{name}', c, mid, z0 + h / 2, T, length, h, tex)


def pillar(name, x, y, seed, r=0.4, h=H):
    tex = make_texture('pillar', 2 * np.pi * r, h, TINTS['white'], seed, ppm=192)
    return f'''
    <model name="{name}">
      <static>true</static>
      <pose>{x} {y} {h / 2} 0 0 0</pose>
      <link name="link">
        <collision name="collision"><geometry><cylinder><radius>{r}</radius><length>{h}</length></cylinder></geometry></collision>
        <visual name="visual"><geometry><cylinder><radius>{r}</radius><length>{h}</length></cylinder></geometry>{material(tex)}</visual>
      </link>
    </model>'''


def main():
    os.makedirs(TEX_DIR, exist_ok=True)
    for f in os.listdir(TEX_DIR):
        if f.endswith('.jpg'):
            os.remove(os.path.join(TEX_DIR, f))
    L = 2 * A + T
    parts = [
        wall('north', 'concrete', 1, 'x', A, -L / 2, L / 2),
        wall('south', 'concrete', 2, 'x', -A, -L / 2, L / 2),
        wall('east', 'concrete', 3, 'y', A, -A, A),
        wall('west', 'concrete', 4, 'y', -A, -A, A),
        wall('red', 'red', 5, 'y', 8, -5, 5),
        wall('blue', 'blue', 6, 'x', 8, -A, 3),
        wall('green', 'green', 7, 'x', -7, -3, A),
        wall('yellow', 'yellow', 8, 'y', -7, -A, -2),
        wall('orange_low', 'orange', 9, 'y', 10, 8, A, h=1.2),
        wall('arch_left', 'purple', 10, 'y', 0, 8, 10.5),
        wall('arch_right', 'purple', 11, 'y', 0, 12.5, A),
        wall('arch_lintel', 'purple', 12, 'y', 0, 10.5, 12.5, h=1.0, z0=2.0),
        pillar('pillar_1', 10, 3, 20), pillar('pillar_2', 10, -3, 20),
        pillar('pillar_3', -4, 3, 20), pillar('pillar_4', -11, -11, 20),
    ]
    crate_tex = make_texture('crate', 1.2, 1.2, TINTS['wood'], 30, ppm=256)
    for i, (x, y, s, yaw) in enumerate([(3, -3, 0.8, 0.3), (-3, -4, 1.0, 0.7), (12, -11, 1.2, 0.2), (-11, 12, 0.8, 1.1)]):
        parts.append(box(f'crate_{i + 1}', x, y, s / 2, s, s, s, crate_tex, yaw))
    # Textured floor inside the arena (visual only; the ground plane collides).
    floor_tex = make_texture('floor', 2 * A, 2 * A, TINTS['floor'], 40, ppm=48, blocks=False, grid_every=3.0)
    parts.append(box('floor', 0, 0, -0.009, 2 * A, 2 * A, 0.02, floor_tex, collide=False))

    world = f'''<?xml version="1.0" encoding="UTF-8"?>
<!--
  stereo_walls: 30 m x 30 m walled arena for the stereo-camera x500 demo.
  GENERATED by stereo-sim/scripts/generate_world.py - edit that script instead.

  Same layout as sim/worlds/fcs_walls.sdf, but every surface carries a random
  procedural texture so that stereo matching (SGBM) has features to lock on to.
  Gazebo frame is ENU (x = east, y = north). The quadcopter spawns at the
  origin facing east, toward the red wall 8 m ahead (its face is at x = 7.85;
  the stereo camera sits about 0.33 m ahead of the vehicle origin).
  Shadows are off: software (CPU) rendering in a container is too slow with them.
-->
<sdf version="1.9">
  <world name="stereo_walls">
    <physics type="ode">
      <max_step_size>0.004</max_step_size>
      <real_time_factor>1.0</real_time_factor>
      <real_time_update_rate>250</real_time_update_rate>
    </physics>
    <gravity>0 0 -9.8</gravity>
    <magnetic_field>6e-06 2.3e-05 -4.2e-05</magnetic_field>
    <atmosphere type="adiabatic"/>
    <scene>
      <grid>false</grid>
      <ambient>0.6 0.6 0.6 1</ambient>
      <background>0.62 0.78 0.92 1</background>
      <shadows>false</shadows>
    </scene>
    <!-- Simulated GPS location: chosen where the magnetic declination is ~0.
         PX4's Gazebo magnetometer bridge (v1.16) flips the sign of the field's
         east component, so at a location with declination d PX4's heading is
         off by about 2d (about 6 deg at PX4's default Zurich location). At d = 0
         the heading is right, which the SLAM map depends on. -->
    <spherical_coordinates>
      <surface_model>EARTH_WGS84</surface_model>
      <world_frame_orientation>ENU</world_frame_orientation>
      <latitude_deg>47.4</latitude_deg>
      <longitude_deg>-3.55</longitude_deg>
      <elevation>0</elevation>
    </spherical_coordinates>

    <light name="sun" type="directional">
      <pose>0 0 50 0 0 0</pose>
      <cast_shadows>false</cast_shadows>
      <intensity>1</intensity>
      <direction>-0.4 0.3 -0.85</direction>
      <diffuse>0.8 0.8 0.8 1</diffuse>
      <specular>0.1 0.1 0.1 1</specular>
    </light>

    <model name="ground_plane">
      <static>true</static>
      <link name="link">
        <collision name="collision">
          <geometry><plane><normal>0 0 1</normal><size>200 200</size></plane></geometry>
        </collision>
        <visual name="visual">
          <geometry><plane><normal>0 0 1</normal><size>200 200</size></plane></geometry>
          <material>
            <ambient>0.45 0.46 0.45 1</ambient>
            <diffuse>0.45 0.46 0.45 1</diffuse>
          </material>
        </visual>
      </link>
    </model>
{''.join(parts)}

    <!-- Fixed overhead camera: top-down map view, north up, east right. -->
    <model name="overview_camera">
      <static>true</static>
      <pose>0 0 32 0 1.5708 1.5708</pose>
      <link name="link">
        <sensor name="overview" type="camera">
          <topic>overview/image</topic>
          <always_on>1</always_on>
          <update_rate>4</update_rate>
          <camera>
            <horizontal_fov>0.98</horizontal_fov>
            <image><width>480</width><height>480</height><format>R8G8B8</format></image>
            <clip><near>1</near><far>100</far></clip>
          </camera>
        </sensor>
      </link>
    </model>

    <!-- The quadcopter. PX4 attaches to it by name (PX4_GZ_MODEL_NAME). -->
    <include>
      <uri>model://x500_stereo</uri>
      <name>x500_stereo_0</name>
      <pose>0 0 0 0 0 0</pose>
    </include>
  </world>
</sdf>
'''
    with open(WORLD_FILE, 'w') as f:
        f.write(world)
    print(f'wrote {WORLD_FILE} and {len(_written)} textures in {TEX_DIR}')


if __name__ == '__main__':
    main()
