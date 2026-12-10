"""MJCF surgery on miniature vendor-shaped models written here: prefixing, merging under the
base, the world boxes, and the wheeled-quadruped edit. Pure ElementTree, no mujoco."""

import struct
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from agentic_sim import mjcf
from agentic_sim.occupancy import GridSpec

HEAD = """<mujoco model="head">
  <compiler angle="radian" meshdir="assets"/>
  <default><geom contype="0"/><default class="collision"><geom group="3"/></default></default>
  <asset><mesh name="shell" file="shell.stl"/></asset>
  <worldbody>
    <light name="sun" pos="0 0 3"/>
    <geom name="ground" type="plane" size="1 1 0.1"/>
    <camera name="studio_close" pos="1 0 0"/>
    <body name="body_base"><joint name="yaw_body" axis="0 0 1"/>
      <geom name="g" type="mesh" mesh="shell"/>
      <body name="head"><site name="tip"/><camera name="eye" pos="0.05 0 0"/></body>
    </body>
  </worldbody>
  <equality><weld name="w" body1="body_base" body2="head"/></equality>
  <contact><exclude body1="body_base" body2="head"/></contact>
  <actuator><position name="yaw" joint="yaw_body"/></actuator>
  <sensor><framepos name="tip_pos" objtype="site" objname="tip"/></sensor>
</mujoco>"""

QUAD = """<mujoco model="quad">
  <compiler angle="radian" meshdir="assets"/>
  <default><default class="q"><geom friction="0.4"/>
    <default class="visual"><geom type="mesh" contype="0" conaffinity="0" group="2"/></default>
    <default class="collision"><geom group="3"/><default class="foot"><geom size="0.02" priority="1"/></default></default>
  </default></default>
  <asset><mesh file="wheel.stl"/><mesh name="body" file="body.obj"/></asset>
  <worldbody>
    <body name="base_link" childclass="q"><freejoint/>
      <geom mesh="body" class="visual"/>
      <body name="FL_wheel_link"><joint name="FL_wheel_joint" axis="0 1 0"/>
        <geom type="mesh" mesh="wheel" quat="0 1 0 0"/>
        <geom type="mesh" mesh="wheel" class="foot" quat="0 1 0 0"/>
      </body>
      <body name="FR_wheel_link"><joint name="FR_wheel_joint" axis="0 1 0"/>
        <geom type="mesh" mesh="wheel" class="foot"/>
      </body>
    </body>
  </worldbody>
</mujoco>"""


def names(root):
    return {el.get("name") for el in root.iter() if el.get("name")}


def test_split_prefixes_names_and_references(tmp_path):
    part = mjcf.split_vendor(HEAD, "rm_", tmp_path)
    tags = [b.tag for b in part.bodies]
    assert tags == ["body"]  # light, vendor floor and the studio camera dropped
    b = part.bodies[0]
    assert b.get("name") == "rm_body_base"
    assert {"rm_head", "rm_eye", "rm_tip"} <= names(b)
    assert part.equalities[0].get("body1") == "rm_body_base"
    assert part.excludes[0].get("body2") == "rm_head"
    assert part.actuators[0].get("joint") == "rm_yaw_body"
    assert part.sensors[0].get("objname") == "rm_tip"
    assert part.assets[0].get("file") == str((tmp_path / "assets" / "shell.stl").resolve())
    assert part.childclass == "rm_main"


def test_merge_under_the_plate(tmp_path):
    model = mjcf.diff_base("companion")
    mjcf.merge_under(model, "top_plate", mjcf.split_vendor(HEAD, "rm_", tmp_path))
    plate = next(b for b in model.iter("body") if b.get("name") == "top_plate")
    child = plate.find("body[@name='rm_body_base']")
    assert child is not None and child.get("childclass") == "rm_main"
    text = mjcf.to_text(model)
    ET.fromstring(text)  # well formed
    for n in ("left_wheel_joint", "right_wheel_joint", "left_wheel_vel", "imu_gyro", "scan", "rm_yaw"):
        assert n in names(model)
    with pytest.raises(ValueError):
        mjcf.merge_under(model, "nowhere", mjcf.split_vendor(HEAD, "x_", tmp_path))


def test_standin_head_has_a_camera():
    model = mjcf.diff_base("companion")
    mjcf.standin_head(model)
    assert {"eye_camera", "yaw_body", "head_pitch"} <= names(model)


def test_world_boxes_and_props():
    spec = GridSpec((-1.0, -1.0), 40, 40, 0.05)
    text = mjcf.world_xml([(0, 0, 40, 1), (10, 10, 12, 20)], spec)
    root = ET.fromstring(text)
    boxes = [g for g in root.iter("geom") if (g.get("name") or "").startswith("wbox")]
    assert len(boxes) == 2
    sx, sy, _ = (float(v) for v in boxes[1].get("size").split())
    assert sx == pytest.approx(0.05) and sy == pytest.approx(0.25)
    assert {"prop_box", "prop_barrier"} <= names(root)
    model = mjcf.diff_base("companion")
    mjcf.add_world(model, text)
    assert "floor" in names(model)


def test_wheeled_quadruped_edit(tmp_path):
    root = mjcf.edit_wheeled_quadruped(QUAD, tmp_path, 0.09, 0.03)
    fl = next(b for b in root.iter("body") if b.get("name") == "FL_wheel_link")
    geoms = fl.findall("geom")
    pictures = [g for g in geoms if g.get("mesh")]
    cyl = [g for g in geoms if g.get("type") == "cylinder"]
    assert len(pictures) == 1 and len(cyl) == 1
    assert pictures[0].get("contype") == "0" and pictures[0].get("conaffinity") == "0"
    assert cyl[0].get("size") == mjcf.fmt(0.09, 0.03) and cyl[0].get("quat") is None
    fr = next(b for b in root.iter("body") if b.get("name") == "FR_wheel_link")
    kinds = [(g.get("class"), g.get("type")) for g in fr.findall("geom")]
    assert ("visual", "mesh") in kinds and ("foot", "cylinder") in kinds
    assert "front_cam" in names(root) and "scan" in names(root)
    assert root.find("compiler").get("meshdir") == str((tmp_path / "assets").resolve())
    with pytest.raises(ValueError):
        mjcf.edit_wheeled_quadruped(QUAD, tmp_path, 0.09, 0.03, base_body="trunk")


def test_a_wheel_cylinder_sits_where_its_mesh_was_drawn(tmp_path):
    """A wheel mesh modelled 5 cm along its axis from its origin: the cylinder goes to the mesh's
    centre as the geom drew it, turned by the geom's quat (the left wheel is the mesh flipped about
    x, so its centre lands outboard at +y), and the pictures stay where they were."""
    root = mjcf.edit_wheeled_quadruped(QUAD, tmp_path, 0.09, 0.03, wheel_centre=(0.0, -0.05, 0.0))

    def cyl_pos(body):
        b = next(b for b in root.iter("body") if b.get("name") == body)
        (g,) = [g for g in b.findall("geom") if g.get("type") == "cylinder"]
        assert all(g.get(a) is None for a in ("quat", "mesh"))
        return [float(x) for x in g.get("pos").split()], [g.get("pos") for g in b.findall("geom") if g.get("mesh")]

    fl, fl_pictures = cyl_pos("FL_wheel_link")
    fr, fr_pictures = cyl_pos("FR_wheel_link")
    assert fl == pytest.approx([0.0, 0.05, 0.0], abs=1e-9) and fr == pytest.approx([0.0, -0.05, 0.0], abs=1e-9)
    assert fl_pictures == [None] and fr_pictures == [None]
    assert mjcf.quat_rotate((2.0, 0.0, 0.0, 2.0), (1.0, 0.0, 0.0)) == pytest.approx([0.0, 1.0, 0.0])
    turned = QUAD.replace('class="foot" quat="0 1 0 0"', 'class="foot" euler="3.14159 0 0"')
    with pytest.raises(ValueError):
        mjcf.edit_wheeled_quadruped(turned, tmp_path, 0.09, 0.03, wheel_centre=(0.0, -0.05, 0.0))


def test_stl_bbox_binary_and_ascii(tmp_path):
    tri = np.array([[[0, -0.03, 0], [0.09, 0.03, 0], [0, 0, -0.09]]], dtype="<f4")
    b = tmp_path / "w.stl"
    with open(b, "wb") as f:
        f.write(b"\0" * 80 + struct.pack("<I", 1) + np.zeros(3, "<f4").tobytes() + tri.tobytes() + b"\0\0")
    lo, hi = mjcf.stl_bbox(b)
    assert lo.tolist() == pytest.approx([0, -0.03, -0.09]) and hi.tolist() == pytest.approx([0.09, 0.03, 0])
    a = tmp_path / "a.stl"
    a.write_text("solid w\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 2 3\nvertex -1 0 0\n"
                 "endloop\nendfacet\nendsolid w\n")
    lo, hi = mjcf.stl_bbox(a)
    assert lo.tolist() == [-1, 0, 0] and hi.tolist() == [1, 2, 3]
    r, hw = mjcf.wheel_cylinder(np.array([-0.09, -0.03, -0.09]), np.array([0.09, 0.03, 0.09]))
    assert r == pytest.approx(0.09) and hw == pytest.approx(0.03)
