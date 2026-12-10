"""MJCF assembly, pure ElementTree (no mujoco needed, so it is tested anywhere).

- `world_xml`: the floor plane, one static body of collision boxes (geom group 1, invisible to
  the renderer, seen by the range scan) and the two props parked below the floor.
- `merge_under`: a vendor model's world body moved under one of ours, every name prefixed, its
  assets, defaults, actuators, equalities and contact exclusions merged, its world cameras dropped.
- `diff_base`: a two-wheel base with casters, a riser and a top plate, carrying a merged head or
  a primitive stand-in head.
- `edit_wheeled_quadruped`: wheel collision meshes swapped for cylinders, a front camera added.
"""

from __future__ import annotations

import copy
import math
import struct
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

# attributes that name something, or refer to a named thing
NAME_ATTRS = ("name", "class", "childclass", "mesh", "material", "texture", "hfield", "joint", "joint1", "joint2",
              "body", "body1", "body2", "site", "geom", "geom1", "geom2", "tendon", "actuator", "target",
              "objname", "camera", "skin", "refsite", "cranksite", "slidersite", "jointinparent")
SKIP_VALUES = ("main", "world")
GROUP_WORLD = 1


def fmt(*v: float) -> str:
    return " ".join(f"{x:.6g}" for x in v)


def prefix_names(root: ET.Element, prefix: str) -> None:
    """Prefix every name and every reference to a name under `root`, in place."""
    for el in root.iter():
        for a in NAME_ATTRS:
            v = el.get(a)
            if v is None or v in SKIP_VALUES:
                continue
            if a == "objname" and el.get("objtype") in (None, "world"):
                continue
            el.set(a, prefix + v)


@dataclass
class Merged:
    """A vendor model cut into the parts that merge into another model."""

    bodies: list[ET.Element]
    assets: list[ET.Element]
    defaults: Optional[ET.Element]
    actuators: list[ET.Element]
    equalities: list[ET.Element]
    excludes: list[ET.Element]
    sensors: list[ET.Element]
    compiler: dict[str, str]
    childclass: Optional[str]


def split_vendor(xml_text: str, prefix: str, mesh_dir: Optional[Path | str] = None,
                 drop_cameras: Iterable[str] = ("studio_close",)) -> Merged:
    """Parse a vendor MJCF, prefix it, and cut it into the parts `merge_under` needs. Mesh and
    texture files are made absolute against `mesh_dir` (the asset cache)."""
    root = ET.fromstring(xml_text)
    comp = root.find("compiler")
    compiler = dict(comp.attrib) if comp is not None else {}
    meshdir = compiler.get("meshdir", "")
    prefix_names(root, prefix)
    wb = root.find("worldbody")
    bodies = []
    for child in list(wb if wb is not None else []):
        if child.tag == "camera" and child.get("name", "")[len(prefix):] in drop_cameras:
            continue
        if child.tag in ("light",):
            continue
        if child.tag == "geom" and child.get("type") == "plane":
            continue  # the vendor's floor: ours is used
        bodies.append(child)
    assets = []
    for a in root.findall("asset"):
        for el in a:
            f = el.get("file")
            if f is not None and mesh_dir is not None:
                base = Path(mesh_dir) / meshdir if el.tag == "mesh" else Path(mesh_dir)
                el.set("file", str((base / f).resolve()))
            assets.append(el)
    # the vendor's root default becomes a named class its bodies use
    d = root.find("default")
    childclass = None
    if d is not None:
        d = copy.deepcopy(d)
        if d.get("class") in (None, "main"):
            d.set("class", prefix + "main")
        childclass = d.get("class")
    sec = lambda tag: [el for s in root.findall(tag) for el in s]  # noqa: E731
    excludes = [el for el in sec("contact") if el.tag == "exclude"]
    return Merged(bodies, assets, d, sec("actuator"), sec("equality"), excludes, sec("sensor"), compiler, childclass)


def merge_under(model: ET.Element, parent_body: str, part: Merged) -> ET.Element:
    """Put `part`'s bodies under the body named `parent_body` of `model` and merge the rest."""
    parent = next((b for b in model.iter("body") if b.get("name") == parent_body), None)
    if parent is None:
        raise ValueError(f"no body named {parent_body!r}")
    for b in part.bodies:
        if part.childclass and b.tag == "body" and b.get("childclass") is None:
            b.set("childclass", part.childclass)
        parent.append(b)
    _section(model, "asset").extend(part.assets)
    if part.defaults is not None:
        _section(model, "default").append(part.defaults)
    _section(model, "actuator").extend(part.actuators)
    if part.equalities:
        _section(model, "equality").extend(part.equalities)
    if part.excludes:
        _section(model, "contact").extend(part.excludes)
    if part.sensors:
        _section(model, "sensor").extend(part.sensors)
    if part.compiler.get("angle") == "radian":
        comp = model.find("compiler")
        if comp is not None and comp.get("angle", "radian") != "radian":
            raise ValueError("the vendor model uses radians: keep the base model in radians too")
    return model


def _section(model: ET.Element, tag: str) -> ET.Element:
    s = model.find(tag)
    if s is None:
        s = ET.SubElement(model, tag)
    return s


def sub(parent: ET.Element, tag: str, **attrs) -> ET.Element:
    return ET.SubElement(parent, tag, {k: str(v) for k, v in attrs.items() if v is not None})


def new_model(name: str) -> ET.Element:
    m = ET.Element("mujoco", model=name)
    sub(m, "compiler", angle="radian", autolimits="true")
    sub(m, "option", timestep="0.002", integrator="implicitfast")
    vis = sub(m, "visual")
    sub(vis, "headlight", active="0")
    sub(m, "default")
    sub(m, "asset")
    sub(m, "worldbody")
    return m


# ----------------------------------------------------------------------------- the world


def world_xml(rects: list[tuple[int, int, int, int]], spec, height: float = 1.2, barrier_max: float = 2.4) -> str:
    """The world as an MJCF document: floor, boxes (one per rectangle of cells), props."""
    m = ET.Element("mujoco", model="world")
    wb = sub(m, "worldbody")
    sub(wb, "geom", name="floor", type="plane", size="0 0 0.05", friction="1.0 0.005 0.0001", group=0,
        rgba="0.5 0.5 0.5 0")
    body = sub(wb, "body", name="world_boxes")
    for k, (x0, y0, x1, y1) in enumerate(rects):
        cx = spec.origin[0] + (x0 + x1) / 2 * spec.res
        cy = spec.origin[1] + (y0 + y1) / 2 * spec.res
        sub(body, "geom", name=f"wbox{k}", type="box", size=fmt((x1 - x0) * spec.res / 2, (y1 - y0) * spec.res / 2,
                                                                 height / 2),
            # Opaque on purpose: mj_ray skips geoms whose alpha is 0, and the range scan must see
            # these. The renderer hides group 1 per frame (splat.MujocoView).
            pos=fmt(cx, cy, height / 2), group=GROUP_WORLD, contype=1, conaffinity=1, rgba="0.4 0.4 0.4 1",
            friction="1.0 0.005 0.0001")
    for name, size, mass in (("prop_box", (0.2, 0.2, 0.225), 2.0), ("prop_barrier", (barrier_max / 2, 0.125, 0.225), 4.0)):
        # Parked resting on the floor far outside the grid and beyond scan range until dropped
        # (below z = 0 the floor plane, a half-space, pushes them up into the world boxes).
        park = (spec.origin[0] - 50.0 - 5.0 * len(name), spec.origin[1] - 50.0, size[2])
        b = sub(wb, "body", name=name, pos=fmt(*park))
        sub(b, "freejoint", name=name + "_free")
        sub(b, "geom", name=name + "_geom", type="box", size=fmt(*size), mass=mass, group=GROUP_WORLD,
            contype=1, conaffinity=1, rgba="0.85 0.45 0.1 1", friction="1.0 0.005 0.0001")
    ET.indent(m)
    return ET.tostring(m, encoding="unicode")


def add_world(model: ET.Element, world_text: str) -> ET.Element:
    w = ET.fromstring(world_text)
    _section(model, "worldbody").extend(list(w.find("worldbody")))
    return model


# ----------------------------------------------------------------------------- a diff-drive base


@dataclass
class DiffBaseParams:
    chassis_r: float = 0.16
    chassis_h: float = 0.10
    chassis_z: float = 0.085
    chassis_mass: float = 4.0
    wheel_r: float = 0.05
    wheel_hw: float = 0.015
    half_track: float = 0.13
    wheel_mass: float = 0.2
    # The motor's reflected inertia on each wheel joint, kg m^2. Without it the wheel alone (2e-4)
    # against `wheel_kv` has a time constant near 1e-4 s, far under the 2 ms step, and the base
    # turned 12 % past its wheels spinning up and a third of them stopping (odometry 16.5 deg,
    # base 4 deg): the localiser could not keep up after a turn.
    wheel_armature: float = 0.005
    caster_r: float = 0.02
    caster_x: float = 0.12
    caster_mass: float = 0.05
    riser_r: float = 0.025
    riser_height_m: float = 0.25
    riser_mass: float = 0.3
    plate_r: float = 0.09
    plate_t: float = 0.01
    plate_mass: float = 0.2
    envelope_r: float = 0.10
    envelope_h: float = 0.28
    wheel_kv: float = 2.0
    wheel_ctrl: float = 12.0
    wheel_force: float = 3.0
    scan_height: float = 0.18


def diff_base(name: str, p: DiffBaseParams = DiffBaseParams()) -> ET.Element:
    """The base: free-jointed chassis, two driven wheels (velocity actuators), two sliding
    casters, a riser and a top plate (body `top_plate`), a collision-only head envelope, a gyro
    and a scan site."""
    m = new_model(name)
    wb = m.find("worldbody")
    top = p.chassis_z + p.chassis_h / 2
    base = sub(wb, "body", name="base", pos=fmt(0, 0, p.wheel_r + 0.005))
    sub(base, "freejoint", name="base_free")
    sub(base, "geom", name="chassis", type="cylinder", size=fmt(p.chassis_r, p.chassis_h / 2),
        pos=fmt(0, 0, p.chassis_z - p.wheel_r), mass=p.chassis_mass, group=0, rgba="0.2 0.22 0.25 1")
    sub(base, "site", name="imu", pos="0 0 0")
    sub(base, "site", name="scan", pos=fmt(0, 0, p.scan_height - p.wheel_r))
    for side, y in (("left", p.half_track), ("right", -p.half_track)):
        w = sub(base, "body", name=f"{side}_wheel", pos=fmt(0, y, 0))
        sub(w, "joint", name=f"{side}_wheel_joint", type="hinge", axis="0 1 0", damping=0.01,
            armature=p.wheel_armature)
        # The wheel touches the floor through a sphere of the wheel's radius: one contact under the
        # hub, so the base turns on the track the odometry assumes. A flat cylinder touched at one
        # rim edge (left inner, right outer), which skewed the track: the base turned 6 % less than
        # its wheels said on a spin and 16 % less on an arc. The cylinder stays, for looks only.
        sub(w, "geom", name=f"{side}_wheel_geom", type="sphere", size=fmt(p.wheel_r), mass=p.wheel_mass,
            friction="1.0 0.005 0.0001", condim=3, group=3, rgba="0 0 0 0")
        sub(w, "geom", name=f"{side}_wheel_look", type="cylinder", size=fmt(p.wheel_r, p.wheel_hw),
            euler=fmt(math.pi / 2, 0, 0), mass=0, contype=0, conaffinity=0, group=0, rgba="0.1 0.1 0.1 1")
    for k, x in enumerate((p.caster_x, -p.caster_x)):
        sub(base, "geom", name=f"caster{k}", type="sphere", size=fmt(p.caster_r),
            # priority 1: MuJoCo mixes two geoms' friction by the larger, so without it the floor's
            # 1.0 holds the casters and the base drags (it turned at 10 % of the command).
            pos=fmt(x, 0, p.caster_r - p.wheel_r), mass=p.caster_mass, friction="0.01 0.005 0.0001", priority=1,
            group=0)
    riser = sub(base, "body", name="riser", pos=fmt(0, 0, top - p.wheel_r))
    sub(riser, "geom", name="riser_geom", type="cylinder", size=fmt(p.riser_r, p.riser_height_m / 2),
        pos=fmt(0, 0, p.riser_height_m / 2), mass=p.riser_mass, group=2, rgba="0.6 0.6 0.62 1")
    plate = sub(riser, "body", name="top_plate", pos=fmt(0, 0, p.riser_height_m))
    sub(plate, "geom", name="plate_geom", type="cylinder", size=fmt(p.plate_r, p.plate_t / 2),
        pos=fmt(0, 0, p.plate_t / 2), mass=p.plate_mass, group=2, rgba="0.9 0.9 0.92 1")
    sub(plate, "geom", name="head_envelope", type="capsule", size=fmt(p.envelope_r, p.envelope_h / 2 - p.envelope_r),
        pos=fmt(0, 0, p.plate_t + p.envelope_h / 2), mass=0.001, group=3, rgba="0 0 0 0")
    act = _section(m, "actuator")
    for side in ("left", "right"):
        sub(act, "velocity", name=f"{side}_wheel_vel", joint=f"{side}_wheel_joint", kv=p.wheel_kv,
            ctrlrange=fmt(-p.wheel_ctrl, p.wheel_ctrl), forcerange=fmt(-p.wheel_force, p.wheel_force))
    sens = _section(m, "sensor")
    sub(sens, "gyro", name="imu_gyro", site="imu")
    return m


def standin_head(model: ET.Element, parent: str = "top_plate", plate_t: float = 0.01) -> ET.Element:
    """A primitive head (no third-party mesh): a body capsule, a sphere head on a yaw and a pitch
    hinge with position actuators, two antennas, and a camera named `eye_camera`."""
    plate = next(b for b in model.iter("body") if b.get("name") == parent)
    body = sub(plate, "body", name="head_yaw", pos=fmt(0, 0, plate_t))
    sub(body, "joint", name="yaw_body", type="hinge", axis="0 0 1", range="-2.79 2.79", damping=0.2)
    sub(body, "geom", name="torso", type="capsule", size="0.06 0.05", pos="0 0 0.11", mass=0.3,
        contype=0, conaffinity=0, group=2, rgba="0.95 0.95 0.95 1")
    head = sub(body, "body", name="head", pos="0 0 0.2")
    sub(head, "joint", name="head_pitch", type="hinge", axis="0 1 0", range="-0.4 0.4", damping=0.05)
    sub(head, "geom", name="head_geom", type="sphere", size="0.07", mass=0.2, contype=0, conaffinity=0, group=2,
        rgba="0.95 0.95 0.95 1")
    for side, y in (("left", 0.035), ("right", -0.035)):
        a = sub(head, "body", name=f"{side}_antenna_body", pos=fmt(0, y, 0.06))
        sub(a, "joint", name=f"{side}_antenna", type="hinge", axis="1 0 0", range="-1 1", damping=0.01)
        sub(a, "geom", type="capsule", size="0.006 0.04", pos="0 0 0.04", mass=0.01, contype=0, conaffinity=0,
            group=2, rgba="0.15 0.15 0.15 1")
    sub(head, "camera", name="eye_camera", pos="0.07 0 0", xyaxes="0 -1 0 0 0 1", fovy=80)
    act = _section(model, "actuator")
    for j, kp in (("yaw_body", 10.0), ("head_pitch", 5.0), ("left_antenna", 1.0), ("right_antenna", 1.0)):
        sub(act, "position", name=j + "_pos", joint=j, kp=kp, kv=0.1, forcerange="-20 20")
    return model


# ----------------------------------------------------------------------------- the wheeled quadruped


def stl_bbox(path: Path | str) -> tuple[np.ndarray, np.ndarray]:
    """Min and max corners of a binary or ASCII STL."""
    data = Path(path).read_bytes()
    if len(data) > 84:
        n = struct.unpack_from("<I", data, 80)[0]
        if 84 + 50 * n == len(data):
            rec = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]),
                                count=n, offset=84)
            v = rec["v"].reshape(-1, 3)
            return v.min(0), v.max(0)
    pts = [[float(x) for x in line.split()[1:4]] for line in data.decode("ascii", "replace").splitlines()
           if line.strip().startswith("vertex")]
    v = np.asarray(pts)
    return v.min(0), v.max(0)


def wheel_cylinder(lo: np.ndarray, hi: np.ndarray, axis: int = 1) -> tuple[float, float]:
    """Radius and half-width of a wheel from its mesh's bounding box (axis = the spin axis)."""
    ext = hi - lo
    other = [i for i in range(3) if i != axis]
    return float(max(ext[other]) / 2.0), float(ext[axis] / 2.0)


def quat_rotate(q: Iterable[float], v: Iterable[float]) -> np.ndarray:
    """`v` turned by the quaternion `q`, MuJoCo's order (w, x, y, z), normalised first as MuJoCo
    does."""
    q = np.asarray(list(q), dtype=float)
    q = q / np.linalg.norm(q)
    w, u = q[0], q[1:]
    v = np.asarray(list(v), dtype=float)
    return v + 2.0 * w * np.cross(u, v) + 2.0 * np.cross(u, np.cross(u, v))


def edit_wheeled_quadruped(xml_text: str, mesh_dir: Optional[Path | str], wheel_r: float, wheel_hw: float,
                           base_body: str = "base_link", camera_pos: str = "0.33 0 0.05", fovy: float = 80.0,
                           wheel_centre: Iterable[float] = (0.0, 0.0, 0.0)) -> ET.Element:
    """Swap each wheel body's collision mesh for a cylinder about y (smooth rolling) and add a
    camera `front_cam` looking along +x. Mesh files are made absolute against `mesh_dir`.

    `wheel_centre` is the centre of the wheel in its mesh's own frame (the middle of the mesh's
    bounding box). The cylinder goes where the mesh drew it: at the geom's position plus that
    centre turned by the geom's `quat`. A wheel mesh modelled off its origin (the Go2-W's sits 5 cm
    along its axis, outboard once turned) otherwise rolls on a cylinder inside the picture."""
    centre = np.asarray(list(wheel_centre), dtype=float)
    root = ET.fromstring(xml_text)
    comp = root.find("compiler")
    if comp is not None and mesh_dir is not None:
        comp.set("meshdir", str((Path(mesh_dir) / comp.get("meshdir", "")).resolve()))
    for b in root.iter("body"):
        if "wheel" not in (b.get("name") or ""):
            continue
        meshes = [g for g in b.findall("geom") if g.get("mesh") is not None]
        coll = [g for g in meshes if g.get("class") in ("collision", "foot")]
        pictures = [g for g in meshes if g not in coll]
        for g in pictures:
            # a mesh that is not in a collision class is a picture: it must not touch anything
            # (the vendor's plain wheel mesh inherits contype 1 from the root class)
            if g.get("class") != "visual":
                g.set("contype", "0")
                g.set("conaffinity", "0")
        for g in coll:
            if not pictures:
                # keep the mesh as a picture, collide with a cylinder
                vis = copy.deepcopy(g)
                vis.set("class", "visual")
                for a in ("contype", "conaffinity", "priority", "condim", "friction", "group", "size"):
                    vis.attrib.pop(a, None)
                b.insert(list(b).index(g), vis)
                pictures.append(vis)
            if centre.any():
                if any(g.get(a) is not None for a in ("euler", "axisangle", "xyaxes", "zaxis")):
                    raise ValueError(f"wheel geom in {b.get('name')!r}: only a quat turns a mesh off its centre here")
                pos = np.array([float(x) for x in g.get("pos", "0 0 0").split()], dtype=float)
                g.set("pos", fmt(*(pos + quat_rotate([float(x) for x in g.get("quat", "1 0 0 0").split()], centre))))
            for a in ("mesh", "type", "quat", "euler", "axisangle", "xyaxes", "zaxis"):
                g.attrib.pop(a, None)
            g.set("type", "cylinder")
            g.set("size", fmt(wheel_r, wheel_hw))
            g.set("euler", fmt(math.pi / 2, 0, 0))
    base = next((b for b in root.iter("body") if b.get("name") == base_body), None)
    if base is None:
        raise ValueError(f"no body named {base_body!r}")
    sub(base, "camera", name="front_cam", pos=camera_pos, xyaxes="0 -1 0 0 0 1", fovy=fovy)
    sub(base, "site", name="scan", pos="0 0 0")
    return root


def to_text(model: ET.Element) -> str:
    m = copy.deepcopy(model)
    ET.indent(m)
    return ET.tostring(m, encoding="unicode")
