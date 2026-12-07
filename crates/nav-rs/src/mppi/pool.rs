//! Helper threads for the `parallel` feature, and who takes the next chunk of a solve.

#[cfg(feature = "parallel")]
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
#[cfg(feature = "parallel")]
use std::sync::{Arc, Condvar, Mutex};
#[cfg(all(test, feature = "parallel"))]
use std::time::Duration;

#[cfg(feature = "parallel")]
use super::rollout::{Job, Lanes};
#[cfg(feature = "parallel")]
use super::{BoxRules, CHUNK, MppiParams, Target, WindowPoint};
#[cfg(feature = "parallel")]
use crate::controller::Mover;
use crate::follow::DiffTwist;
#[cfg(feature = "parallel")]
use crate::follow::Limits;
#[cfg(feature = "parallel")]
use crate::{Grid, Pose2};

/// Who takes the next chunk of one solve: a counter shared with the helpers when there are any,
/// else the caller's own.
pub(super) struct Claims {
    #[cfg(feature = "parallel")]
    shared: Option<Arc<Shared>>,
    local: usize,
}

impl Claims {
    /// No helpers: every chunk is the caller's.
    pub(super) fn alone() -> Self {
        Self {
            #[cfg(feature = "parallel")]
            shared: None,
            local: 0,
        }
    }

    /// Chunks taken off `shared`'s counter, the helpers' too.
    #[cfg(feature = "parallel")]
    pub(super) fn with(shared: Arc<Shared>) -> Self {
        Self {
            shared: Some(shared),
            local: 0,
        }
    }

    /// The next chunk nobody has taken (may be past the last).
    pub(super) fn take(&mut self) -> usize {
        #[cfg(feature = "parallel")]
        if let Some(sh) = &self.shared {
            return sh.next.fetch_add(1, Ordering::Relaxed);
        }
        self.local += 1;
        self.local - 1
    }

    /// Stop the helpers taking more; how many chunks were taken, uncapped.
    pub(super) fn close(&mut self) -> usize {
        #[cfg(feature = "parallel")]
        if let Some(sh) = &self.shared {
            return sh.next.swap(usize::MAX / 2, Ordering::Relaxed);
        }
        self.local
    }

    /// A helper's finished chunk `c` copied into `controls` and `costs`; false when none finished
    /// it.
    #[cfg(feature = "parallel")]
    pub(super) fn copy_done(
        &self,
        c: usize,
        controls: &mut [DiffTwist],
        costs: &mut [f64],
    ) -> bool {
        let theirs = self
            .shared
            .as_ref()
            .filter(|sh| sh.done[c].load(Ordering::Acquire));
        theirs
            .and_then(|sh| sh.out[c].lock().ok())
            .map(|out| {
                controls.copy_from_slice(&out.0);
                costs.copy_from_slice(&out.1);
            })
            .is_some()
    }

    /// No helpers: no chunk is finished but the caller's.
    #[cfg(not(feature = "parallel"))]
    pub(super) fn copy_done(
        &self,
        _c: usize,
        _controls: &mut [DiffTwist],
        _costs: &mut [f64],
    ) -> bool {
        false
    }
}

/// A solve's inputs, owned, for helper threads: a helper may still be scoring after the solve
/// returned, so it borrows nothing of the caller's. Never built without the `parallel` feature.
#[cfg(feature = "parallel")]
pub(super) struct Shared {
    pub(super) solve: u64,
    pub(super) p: MppiParams,
    pub(super) lim: Limits,
    pub(super) pose: Pose2,
    pub(super) current: DiffTwist,
    pub(super) mean: Vec<DiffTwist>,
    pub(super) window: Vec<WindowPoint>,
    pub(super) goal: Option<(f64, f64, f64)>,
    pub(super) detour: Option<Grid<f32>>,
    pub(super) warm: Vec<DiffTwist>,
    pub(super) movers: Vec<Mover>,
    pub(super) body: Option<BoxRules>,
    pub(super) crop: Option<Grid<u8>>,
    /// The next chunk to take, the caller's and the helpers' alike.
    pub(super) next: AtomicUsize,
    /// Per chunk: set once a helper's results are in `out`.
    pub(super) done: Vec<AtomicBool>,
    pub(super) out: Vec<Mutex<(Vec<DiffTwist>, Vec<f64>)>>,
    /// A helper's pause before each chunk it takes: the late-helper test.
    #[cfg(all(test, feature = "parallel"))]
    pub(super) delay: Duration,
}

#[cfg(feature = "parallel")]
impl Shared {
    /// Score chunks until none is left, as a helper.
    fn help(&self, lanes: &mut Lanes) {
        let target = Target {
            window: &self.window,
            goal: self.goal,
            detour: self.detour.as_ref(),
            warm: &self.warm,
            movers: &self.movers,
            body: self.body.as_ref(),
        };
        let job = Job {
            solve: self.solve,
            p: &self.p,
            lim: &self.lim,
            pose: self.pose,
            current: self.current,
            mean: &self.mean,
            target: &target,
            crop: self.crop.as_ref(),
        };
        let (k, h) = (self.p.samples, self.p.steps);
        loop {
            let c = self.next.fetch_add(1, Ordering::Relaxed);
            if c >= self.done.len() {
                return;
            }
            let (i0, i1) = (c * CHUNK, ((c + 1) * CHUNK).min(k));
            #[cfg(test)]
            std::thread::sleep(self.delay);
            if let Ok(mut out) = self.out[c].lock() {
                let (ctl, cost) = &mut *out;
                ctl.resize((i1 - i0) * h, DiffTwist::ZERO);
                cost.resize(i1 - i0, 0.0);
                job.score(i0, ctl, cost, lanes);
            }
            self.done[c].store(true, Ordering::Release);
        }
    }
}

/// Helper threads for [`Mppi::solve`], parked between solves. The caller never waits on one: it
/// takes chunks off the same counter, and scores itself any a helper took and has not finished.
/// A woken thread can run milliseconds late on a loaded machine, so a wait would set the tail.
///
/// [`Mppi::solve`]: super::Mppi::solve
#[cfg(feature = "parallel")]
pub(super) struct Pool {
    slot: Arc<(Mutex<PoolState>, Condvar)>,
}

#[cfg(feature = "parallel")]
#[derive(Default)]
struct PoolState {
    job: Option<Arc<Shared>>,
    /// Bumped with every job, so a helper takes each once.
    seq: u64,
    quit: bool,
}

#[cfg(feature = "parallel")]
impl Pool {
    pub(super) fn new(helpers: usize) -> Self {
        let slot = Arc::new((Mutex::new(PoolState::default()), Condvar::new()));
        for _ in 0..helpers {
            let slot = Arc::clone(&slot);
            std::thread::Builder::new()
                .name("mppi-helper".into())
                .spawn(move || {
                    let (mut seen, mut lanes) = (0, Lanes::default());
                    loop {
                        let job = {
                            let (m, cv) = &*slot;
                            let Ok(mut st) = m.lock() else { return };
                            while !st.quit && st.seq == seen {
                                let Ok(g) = cv.wait(st) else { return };
                                st = g;
                            }
                            if st.quit {
                                return;
                            }
                            seen = st.seq;
                            st.job.clone()
                        };
                        if let Some(job) = job {
                            job.help(&mut lanes);
                        }
                    }
                })
                .expect("spawning an MPPI helper thread");
        }
        Self { slot }
    }

    pub(super) fn post(&self, job: Arc<Shared>) {
        let (m, cv) = &*self.slot;
        if let Ok(mut st) = m.lock() {
            st.job = Some(job);
            st.seq += 1;
            cv.notify_all();
        }
    }
}

#[cfg(feature = "parallel")]
impl Drop for Pool {
    fn drop(&mut self) {
        let (m, cv) = &*self.slot;
        if let Ok(mut st) = m.lock() {
            st.quit = true;
            st.job = None;
        }
        cv.notify_all();
    }
}

#[cfg(feature = "parallel")]
impl std::fmt::Debug for Pool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Pool")
    }
}
