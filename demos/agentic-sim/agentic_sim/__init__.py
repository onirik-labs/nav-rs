"""The agentic simulation demo.

A Claude agent drives a simulated wheeled robot through the nav_rs stack over MCP: it explores a
scanned room, names what it sees, runs a mission through a speed zone, answers a blocked report,
watches the localiser correct a wheel slip and repairs a refused goal. MuJoCo is the physics, a
Gaussian splat is the picture, and every twist the wheels receive has passed the nav_rs guard.

Heavy dependencies (mujoco, torch, gsplat, mcp, the agent SDK, Pillow) are imported lazily, inside
the functions that need them: every module imports with numpy alone, so the pure parts are tested
on any machine. `navlink` is the only module that imports nav_rs.
"""

__all__ = ["__version__"]
__version__ = "0.0.0"
