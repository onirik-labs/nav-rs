//! Wheel dead reckoning: encoder ticks in, an SE(2) pose and its covariance out.

use nav_odometry::{
    AnyIntegrator, DiffDriveGeometry, DiffDriveKinematics, Kiwi3Geometry, Kiwi3Kinematics, Model,
    OdomConfig, WheelOdom,
};
use numpy::PyArray2;
use pyo3::prelude::*;

use crate::convert::value_error;

/// One integrated reading.
#[pyclass(frozen, get_all, module = "nav_rs")]
pub struct Odometry {
    /// The reading's stamp, ns since the Unix epoch.
    pub ts_ns: u64,
    /// `(x, y, theta)`, metres and radians, from where the integrator started.
    pub pose: (f64, f64, f64),
    /// `(vx, vy, wz)` in the body frame (x forward, y left).
    pub twist: (f64, f64, f64),
    /// Metres travelled so far.
    pub distance_m: f64,
    /// Any wheel moved by `moving_min_ticks` or more since the last reading.
    pub moving: bool,
    cov: [[f64; 3]; 3],
}

impl From<WheelOdom> for Odometry {
    fn from(o: WheelOdom) -> Self {
        Self {
            ts_ns: o.ts_ns,
            pose: (o.pose.x_m, o.pose.y_m, o.pose.theta_rad),
            twist: (o.twist.vx, o.twist.vy, o.twist.wz),
            distance_m: o.distance_m,
            moving: o.moving,
            cov: o.cov,
        }
    }
}

#[pymethods]
impl Odometry {
    /// The `(3, 3)` covariance of `(x, y, theta)`.
    #[getter]
    fn cov<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        let flat = self.cov.iter().flatten().copied().collect();
        let arr = numpy::ndarray::Array2::from_shape_vec((3, 3), flat).expect("3x3");
        PyArray2::from_owned_array(py, arr)
    }

    fn __repr__(&self) -> String {
        format!(
            "Odometry(pose=({:.3}, {:.3}, {:.3}), distance_m={:.3}, moving={})",
            self.pose.0, self.pose.1, self.pose.2, self.distance_m, self.moving
        )
    }
}

/// Tick-differencing odometry for a two-wheel differential base (`Integrator.diff_drive`, ticks
/// `[left, right]`) or a three-omniwheel one (`Integrator.kiwi3`, ticks in servo order).
///
/// Stamps are nanoseconds since the Unix epoch and must increase; one from a clock that starts
/// at zero is refused.
#[pyclass(module = "nav_rs")]
pub struct Integrator {
    inner: AnyIntegrator,
}

fn config(ticks_per_rev: u32, moving_min_ticks: u32) -> PyResult<OdomConfig> {
    let cfg = OdomConfig {
        ticks_per_rev,
        moving_min_ticks,
        ..OdomConfig::default()
    };
    cfg.validate().map_err(value_error)?;
    Ok(cfg)
}

#[pymethods]
impl Integrator {
    #[staticmethod]
    #[pyo3(signature = (wheel_radius_m, track_width_m, ticks_per_rev=4096, moving_min_ticks=1))]
    fn diff_drive(
        wheel_radius_m: f64,
        track_width_m: f64,
        ticks_per_rev: u32,
        moving_min_ticks: u32,
    ) -> PyResult<Self> {
        let kin = DiffDriveKinematics::new(DiffDriveGeometry {
            wheel_radius_m,
            track_width_m,
        })
        .map_err(value_error)?;
        Ok(Self {
            inner: AnyIntegrator::new(
                Model::DiffDrive(kin),
                config(ticks_per_rev, moving_min_ticks)?,
            ),
        })
    }

    /// `wheel_angles_rad` runs from the body x axis to each wheel's position vector.
    #[staticmethod]
    #[pyo3(signature = (wheel_radius_m, base_radius_m, wheel_angles_rad, ticks_per_rev=4096, moving_min_ticks=1))]
    fn kiwi3(
        wheel_radius_m: f64,
        base_radius_m: f64,
        wheel_angles_rad: [f64; 3],
        ticks_per_rev: u32,
        moving_min_ticks: u32,
    ) -> PyResult<Self> {
        let kin = Kiwi3Kinematics::new(Kiwi3Geometry {
            wheel_angles_rad,
            wheel_radius_m,
            base_radius_m,
        })
        .map_err(value_error)?;
        Ok(Self {
            inner: AnyIntegrator::new(Model::Kiwi3(kin), config(ticks_per_rev, moving_min_ticks)?),
        })
    }

    /// How many tick channels a reading reads.
    #[getter]
    fn wheels(&self) -> usize {
        self.inner.wheels()
    }

    /// Fold one reading in: `ticks` are the encoders' counts, the model's channels first.
    fn update(&mut self, ts_ns: u64, ticks: Vec<i32>) -> PyResult<Odometry> {
        self.inner
            .update(ts_ns, &ticks)
            .map(Into::into)
            .map_err(value_error)
    }
}
