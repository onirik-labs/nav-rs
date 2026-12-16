//! The two grids the stack speaks: log-odds in (`LogitGrid`, int8) and cost out (`CostGrid`,
//! uint8). Each is a numpy array with its placement: shape `(height, width)`, `data[iy, ix]`,
//! row 0 the lowest y, cell `(0, 0)`'s lower-left corner at `origin`: plot with
//! `imshow(..., origin="lower")`.

use nav_rs::Grid;
use numpy::ndarray::Array2;
use numpy::{PyArray2, PyReadonlyArray2};
use pyo3::prelude::*;

use crate::convert::{self, value_error};

fn checked<T: Copy + numpy::Element>(
    data: PyReadonlyArray2<'_, T>,
    res: f64,
    origin: (f64, f64),
) -> PyResult<Grid<T>> {
    let view = data.as_array();
    let (height, width) = view.dim();
    if width == 0 || height == 0 {
        return Err(value_error("a grid has at least one cell"));
    }
    if !(res.is_finite() && res > 0.0) {
        return Err(value_error(format!(
            "res {res} must be a positive number of metres"
        )));
    }
    // Bounded as a point is: cell arithmetic far past that saturates.
    convert::point("origin", [origin.0, origin.1])?;
    Ok(Grid {
        origin_x: origin.0,
        origin_y: origin.1,
        res,
        width,
        height,
        // Logical (row-major) order whatever the array's strides.
        data: view.iter().copied().collect(),
    })
}

fn array<'py, T: numpy::Element + Copy>(py: Python<'py>, g: &Grid<T>) -> Bound<'py, PyArray2<T>> {
    let arr =
        Array2::from_shape_vec((g.height, g.width), g.data.clone()).expect("height * width cells");
    PyArray2::from_owned_array(py, arr)
}

macro_rules! grid_class {
    ($name:ident, $cell:ty, $what:literal, {$($extra:tt)*}) => {
        #[doc = $what]
        #[pyclass(frozen, module = "nav_rs")]
        #[derive(Clone)]
        pub struct $name {
            pub(crate) g: Grid<$cell>,
        }

        impl $name {
            pub(crate) fn wrap(g: Grid<$cell>) -> Self {
                Self { g }
            }
        }

        #[pymethods]
        impl $name {
            #[new]
            #[pyo3(signature = (data, res, origin=(0.0, 0.0)))]
            fn new(data: PyReadonlyArray2<'_, $cell>, res: f64, origin: (f64, f64)) -> PyResult<Self> {
                checked(data, res, origin).map(Self::wrap)
            }

            /// The cells as a new array of shape `(height, width)`.
            #[getter]
            fn data<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<$cell>> {
                array(py, &self.g)
            }

            #[getter]
            fn res(&self) -> f64 {
                self.g.res
            }

            /// `(x, y)` of cell `(0, 0)`'s lower-left corner, metres.
            #[getter]
            fn origin(&self) -> (f64, f64) {
                (self.g.origin_x, self.g.origin_y)
            }

            #[getter]
            fn width(&self) -> usize {
                self.g.width
            }

            #[getter]
            fn height(&self) -> usize {
                self.g.height
            }

            /// The `(ix, iy)` of the cell holding `(x, y)`, or `None` off the grid.
            fn cell_of(&self, x: f64, y: f64) -> Option<(usize, usize)> {
                self.g.cell_of(x, y)
            }

            /// The centre of cell `(ix, iy)`, metres.
            fn center(&self, ix: usize, iy: usize) -> PyResult<(f64, f64)> {
                if ix >= self.g.width || iy >= self.g.height {
                    return Err(value_error(format!("cell ({ix}, {iy}) is off the grid")));
                }
                Ok(self.g.center(ix, iy))
            }

            /// The value under `(x, y)`, or `None` off the grid.
            fn at(&self, x: f64, y: f64) -> Option<$cell> {
                self.g.at_xy(x, y)
            }

            #[pyo3(signature = (dtype=None, copy=None))]
            fn __array__<'py>(
                &self,
                py: Python<'py>,
                dtype: Option<Bound<'py, PyAny>>,
                copy: Option<bool>,
            ) -> PyResult<Bound<'py, PyAny>> {
                let _ = copy; // always a copy: the grid is frozen
                let a = array(py, &self.g).into_any();
                match dtype {
                    Some(d) => a.call_method1("astype", (d,)),
                    None => Ok(a),
                }
            }

            fn __repr__(&self) -> String {
                format!(
                    concat!(stringify!($name), "({}x{} cells, res={}, origin=({}, {}))"),
                    self.g.width, self.g.height, self.g.res, self.g.origin_x, self.g.origin_y
                )
            }

            $($extra)*
        }
    };
}

grid_class!(
    LogitGrid,
    i8,
    "Log-odds cells, int8: occupied above 0, seen free at 0 or below, `-128` never observed.",
    {
        /// A `nav_msgs/OccupancyGrid`'s cells (`-1` unknown, above 50 occupied) as log-odds.
        #[staticmethod]
        #[pyo3(signature = (data, res, origin=(0.0, 0.0)))]
        fn from_occupancy(
            data: PyReadonlyArray2<'_, i8>,
            res: f64,
            origin: (f64, f64),
        ) -> PyResult<Self> {
            let g = checked(data, res, origin)?;
            let mut decoded = nav_rs::explore::decode(
                g.width as u32,
                g.height as u32,
                res as f32,
                origin,
                &g.data,
            )
            .map_err(value_error)?;
            // `decode` takes the f32 of a ROS message; the caller's own resolution is exact.
            decoded.res = res;
            Ok(Self::wrap(decoded))
        }
    }
);
grid_class!(
    CostGrid,
    u8,
    "Costs, uint8, nav2's scale: 0 free, 253 inscribed, 254 lethal, 255 no information.",
    {}
);
