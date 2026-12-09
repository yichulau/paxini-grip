"""Project 3D points into OpenSCAD PNG pixels (gimbal camera, as OpenSCAD's export.cc)."""
import numpy as np

def basis(rx, ry, rz):
    rx, ry, rz = np.radians([rx, ry, rz])
    cx, sx = np.cos(rx), np.sin(rx); cy, sy = np.cos(ry), np.sin(ry); cz, sz = np.cos(rz), np.sin(rz)
    # view direction (camera looks along -Z_cam); rows of rotation: from export.cc
    right = np.array([cz*cy, sz*cy, -sy])
    up = np.array([cz*sy*sx - sz*cx, sz*sy*sx + cz*cx, cy*sx])
    fwd = np.array([cz*sy*cx + sz*sx, sz*sy*cx - cz*sx, cy*cx])
    return right, up, fwd

def project(p, cam, W, H, fov=22.5):
    tx, ty, tz, rx, ry, rz, dist = cam
    right, up, fwd = basis(rx, ry, rz)
    viewer = np.array([tx, ty, tz]) + dist * fwd
    p = np.asarray(p, float)
    v = p - viewer
    z = v @ fwd            # negative in front
    h = H / 2 / np.tan(np.radians(fov) / 2)
    x = v @ right; y = v @ up
    px = W / 2 + h * x / (-z)
    py = H / 2 - h * y / (-z)
    return px, py

def ortho_project(p, cam, W, H, fov=22.5):
    tx, ty, tz, rx, ry, rz, dist = cam
    right, up, fwd = basis(rx, ry, rz)
    p = np.asarray(p, float) - np.array([tx, ty, tz])
    h = H / 2 / np.tan(np.radians(fov) / 2) / dist
    return W / 2 + h * (p @ right), H / 2 - h * (p @ up)
