"""A costmap and a plan as numpy arrays, drawn with matplotlib when it is installed.

    python examples/plot_plan.py                 # prints the arrays' shapes and the plan
    python examples/plot_plan.py --save plan.png # also draws them (needs matplotlib)

The costmap is a `CostGrid`: `cost.data` is a `uint8` array of shape `(height, width)`, row 0 at
`cost.origin`'s y, so `imshow(..., origin="lower")` draws it the right way up. A plan is an
`(N, 2)` float array of waypoints in metres.
"""

import argparse

import numpy as np

import nav_rs

START = (-2.0, 0.0, 0.0)
GOAL = (2.0, 0.0, 0.0)


def main(save=None):
    footprint = nav_rs.reference_footprint()
    world = nav_rs.room(6.0, 0.05, [(-0.1, -3.0, 0.1, 1.5)])
    cost = nav_rs.costmap(world, {"footprint": footprint})
    path = nav_rs.plan(cost, START, GOAL, plan={"footprint": footprint})
    data = np.asarray(cost)
    result = {
        "shape": data.shape,
        "dtype": str(cost.data.dtype),
        "res": cost.res,
        "origin": cost.origin,
        "path_shape": path.shape,
        "length_m": nav_rs.path_length(path),
        "first_blocked": nav_rs.first_blocked(path, cost, footprint),
        "saved": None,
    }
    if save is not None:
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib is not installed: nothing drawn")
            return result
        x0, y0 = cost.origin
        extent = (x0, x0 + cost.width * cost.res, y0, y0 + cost.height * cost.res)
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.imshow(cost.data, origin="lower", extent=extent, cmap="Greys")
        ax.plot(path[:, 0], path[:, 1], "-o", markersize=3)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        fig.savefig(save, dpi=100)
        plt.close(fig)
        result["saved"] = save
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--save", metavar="FILE", help="draw the costmap and the plan to FILE")
    args = parser.parse_args()
    for key, value in main(args.save).items():
        print(f"{key}: {value}")
