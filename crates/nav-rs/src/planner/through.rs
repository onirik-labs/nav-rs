//! [`Through`]: a gap that a box fits at one heading only, crossed on one straight leg fitted to
//! it. [`SpinAStar`] knows sixteen headings and puts the turn centre on cell centres: between two
//! jambs each of those costs a base the few centimetres it has to spare.

use std::f64::consts::PI;
use std::fmt;

use crate::footprint::{Cell, Footprint, Points, obstacles_in};
use crate::guard::{arc_held, spare};
use crate::{Grid, Pose2, wrap};

use super::check::{segment_cells, segment_samples};
use super::spin::{LEG_YAW_TOL_RAD, Reached, both_ways};
use super::{PlanError, PlanOpts, Planner, SpinAStar, Unreached, clear, plan};

/// The angle between two beams of a scanner with 500 beams a turn.
pub const SCAN_STEP_RAD: f64 = 0.72 * PI / 180.0;

/// The leg begins this far before the stretch without room to turn, for the follower to settle on
/// its line...
const LEAD_M: f64 = 1.0;
/// ...or, where that does not go, nearer by steps of this.
const LEAD_STEP_M: f64 = 0.1;
/// Past the stretch, room to turn is looked for this far along the leg.
const EXIT_M: f64 = 1.0;
/// Ways looked for to the spots a leg may begin at, each a whole search. One that ends beside its
/// spot is rare, so the next lead mostly does.
const WAYS_MAX: usize = 3;
/// Headings tried, a degree apart, to either side of the way through the stretch.
const FIT_DEG: i32 = 45;

/// A [`SpinAStar`] that, where it finds [`PlanError::NoPath`], tries one straight leg through a
/// stretch without room to turn. Any plan [`SpinAStar`] makes is returned as it is.
///
/// The leg's heading and place are fitted to what stands beside the stretch, and the outline is
/// checked along it every quarter cell, grown by [`Through::track_m`] and by what a scan may have
/// missed between two beams. It begins a metre before the stretch where there is room for that; a
/// base that already stands nearer turns onto it where it stands or a little on, if it can. The
/// legs before and after it are [`SpinAStar`]'s, on the map alone, and every leg is driven
/// forwards. A way through two such stretches, one after the other, is not found.
#[derive(Clone, Debug)]
pub struct Through {
    pub spin: SpinAStar,
    /// How far off its line the base may be while it drives the leg, metres.
    pub track_m: f64,
    /// The angle between two of the sensor's beams. Something may stand between them this much
    /// times the range nearer than what they hit, so what is farther from the start needs more
    /// room. 0 for a map that has no such gaps; [`SCAN_STEP_RAD`] is the default.
    pub scan_step_rad: f64,
}

/// No plan, and what kept the base from going through.
#[derive(Clone, Debug, PartialEq)]
pub struct Refused {
    /// [`SpinAStar`]'s own answer.
    pub unreached: Unreached,
    /// The stretch with the least room to spare on the way of the turn centre alone. `None` when
    /// that has no way either, or no stretch without room to turn.
    pub tight: Option<Tight>,
}

/// A stretch that no straight leg was found through.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tight {
    /// The middle of its narrowest place.
    pub at: (f64, f64),
    /// The room there across the straight leg that has the most, metres...
    pub room_m: f64,
    /// ...and what the base needs on it.
    pub need_m: f64,
    pub why: TightWhy,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum TightWhy {
    /// Less room than the base needs.
    Narrow,
    /// Room enough, but the base cannot get, or turn, onto a clear leg.
    NoEntry,
    /// Room enough, but none for a whole turn past it on the leg.
    NoExit,
    /// Room enough, but no way to the goal from the far side.
    NoWayOn,
}

impl fmt::Display for Tight {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let why = match self.why {
            TightWhy::Narrow => "too narrow",
            TightWhy::NoEntry => "no way onto a straight line through it",
            TightWhy::NoExit => "no room to turn past it",
            TightWhy::NoWayOn => "no way on to the goal past it",
        };
        write!(
            f,
            "{why}: {:.2} m of room at ({:.2}, {:.2}), {:.2} m needed",
            self.room_m, self.at.0, self.at.1, self.need_m
        )
    }
}

/// A point the outline must stay off, and how much the outline is grown for it.
#[derive(Clone, Copy, Debug)]
struct Post {
    x: f64,
    y: f64,
    grow: f64,
}

/// A stretch of the turn centre's way without room to turn.
#[derive(Clone, Copy, Debug)]
struct Stretch {
    from: (f64, f64),
    to: (f64, f64),
    /// Where on it something is nearest.
    waist: (f64, f64),
}

/// A line through a stretch: its heading, and how far left of the waist it passes.
#[derive(Clone, Copy, Debug)]
struct Line {
    yaw: f64,
    off: f64,
    /// Room to spare on the tighter side, twice: under 0 the base does not fit.
    slack: f64,
    room: f64,
    /// The middle between what stands nearest on both sides.
    middle: (f64, f64),
}

/// Points as `(ahead, left)` of `o`, seen along `yaw`.
fn frame(o: (f64, f64), yaw: f64) -> impl Fn((f64, f64)) -> (f64, f64) {
    let (s, c) = yaw.sin_cos();
    move |p| {
        let (dx, dy) = (p.0 - o.0, p.1 - o.1);
        (c * dx + s * dy, -s * dx + c * dy)
    }
}

/// One point by [`frame`].
fn along(o: (f64, f64), yaw: f64, p: (f64, f64)) -> (f64, f64) {
    frame(o, yaw)(p)
}

/// The point `ahead` and `left` of `o` along `yaw`: [`along`] back.
fn at(o: (f64, f64), yaw: f64, (ahead, left): (f64, f64)) -> (f64, f64) {
    let (s, c) = yaw.sin_cos();
    (o.0 + c * ahead - s * left, o.1 + s * ahead + c * left)
}

fn bearing(a: (f64, f64), b: (f64, f64)) -> f64 {
    (b.1 - a.1).atan2(b.0 - a.0)
}

fn dist(a: (f64, f64), b: (f64, f64)) -> f64 {
    (a.0 - b.0).hypot(a.1 - b.1)
}

impl Through {
    pub fn new(spin: SpinAStar, track_m: f64) -> Self {
        Self {
            spin,
            track_m,
            scan_step_rad: SCAN_STEP_RAD,
        }
    }

    /// Refuse what no leg can be checked with; with such a set only [`SpinAStar`] plans.
    pub fn validate(&self) -> Result<(), String> {
        crate::check::non_negative(&[
            ("track_m", self.track_m),
            ("scan_step_rad", self.scan_step_rad),
        ])?;
        self.spin.opts.validate()
    }

    /// [`SpinAStar::plan_or_nearest`], and the leg where that finds no path. `seen` are the points
    /// the sensors see from the start, in the map's frame: the leg is judged at them in place of
    /// the centres of their cells, as by [`Points`]. It may be empty, but a cell's centre is up to
    /// 0.7 of a cell off what stands in it, so a gap may read that much too narrow at both sides.
    pub fn plan_or_nearest(
        &mut self,
        cost: &Grid<u8>,
        seen: &[(f64, f64)],
        start: Pose2,
        goal: Pose2,
    ) -> Result<Vec<(f64, f64)>, Refused> {
        let unreached = match self.spin.plan_or_nearest(cost, start, goal) {
            Ok(path) => return Ok(path),
            Err(unreached) => unreached,
        };
        let boxed = !self.spin.opts.footprint.is_circle();
        let tight = if boxed && unreached.error == PlanError::NoPath && self.validate().is_ok() {
            match self.cross(cost, seen, start, goal) {
                Ok(path) => return Ok(path),
                Err(tight) => tight,
            }
        } else {
            None
        };
        Err(Refused { unreached, tight })
    }

    /// The tightest stretch first: it is the one [`SpinAStar`] most likely stopped at.
    fn cross(
        &mut self,
        cost: &Grid<u8>,
        seen: &[(f64, f64)],
        start: Pose2,
        goal: Pose2,
    ) -> Result<Vec<(f64, f64)>, Option<Tight>> {
        let reached = self.spin.take_reached();
        let from = (start.x_m, start.y_m);
        let fp = self.spin.opts.footprint;
        let centre = PlanOpts {
            footprint: Footprint::Circle {
                radius_m: fp.inscribed_m(),
            },
            ..self.spin.opts
        };
        let way = plan(cost, from, (goal.x_m, goal.y_m), &centre).map_err(|_| None)?;
        let seen = Points::new(cost, seen.iter().copied());
        let mut found: Vec<(Stretch, Vec<Post>, Line)> = stretches(cost, &fp, &way)
            .into_iter()
            .map(|s| {
                let posts = self.posts(cost, &seen, from, &s);
                let line = self.fit(&posts, &s, 0.0, None);
                (s, posts, line)
            })
            .collect();
        found.sort_by(|a, b| a.2.slack.total_cmp(&b.2.slack));
        let mut tightest = None;
        for (s, posts, line) in found {
            let why = if line.slack <= 0.0 {
                TightWhy::Narrow
            } else {
                match self.lead_through(cost, &posts, &s, &reached, start, goal) {
                    Ok(path) => return Ok(path),
                    Err(why) => why,
                }
            };
            tightest.get_or_insert(Tight {
                at: line.middle,
                room_m: line.room,
                need_m: line.room - line.slack,
                why,
            });
        }
        Err(tightest)
    }

    /// What stands within reach of a leg through `s`.
    fn posts(&self, cost: &Grid<u8>, seen: &Points, from: (f64, f64), s: &Stretch) -> Vec<Post> {
        let pad = LEAD_M.max(EXIT_M) + 2.0 * self.spin.legs_outline().circumscribed_m();
        let (a, b) = (s.from, s.to);
        let bounds = [
            a.0.min(b.0) - pad,
            a.0.max(b.0) + pad,
            a.1.min(b.1) - pad,
            a.1.max(b.1) + pad,
        ];
        obstacles_in(cost, Some(seen), bounds)
            .into_iter()
            .map(|(_, x, y)| Post {
                x,
                y,
                grow: self.track_m + self.scan_step_rad * dist(from, (x, y)),
            })
            .collect()
    }

    /// The line with the most room for a leg from `lead` before the stretch to its end, through
    /// `on` if given. Along a straight leg what stands beside it keeps its distance, so the free
    /// offsets are read off at once.
    fn fit(&self, posts: &[Post], s: &Stretch, lead: f64, on: Option<(f64, f64)>) -> Line {
        let Footprint::Rect {
            x_min_m,
            x_max_m,
            y_min_m,
            y_max_m,
        } = self.spin.legs_outline()
        else {
            unreachable!("a circle needs no leg");
        };
        let reach = self.spin.opts.footprint.circumscribed_m();
        let try_yaw = |yaw: f64| {
            let seen = frame(s.waist, yaw);
            let first = on.map_or(seen(s.from).0 - lead, |p| seen(p).0);
            let last = seen(s.to).0;
            // The offsets free so far, and what bounds them.
            let (mut lo, mut hi) = (-reach, reach);
            let (mut right, mut left) = (None, None);
            for p in posts {
                let (x, y) = seen((p.x, p.y));
                if x < first + x_min_m - p.grow || x > last + x_max_m + p.grow {
                    continue;
                }
                if y > 0.0 && y - p.grow - y_max_m < hi {
                    (hi, left) = (y - p.grow - y_max_m, Some((p.x, p.y)));
                }
                if y <= 0.0 && y + p.grow - y_min_m > lo {
                    (lo, right) = (y + p.grow - y_min_m, Some((p.x, p.y)));
                }
            }
            let mid = (lo + hi) / 2.0;
            let off = on.map_or(mid, |p| seen(p).1);
            // Across the line; an open side as far as it was looked at.
            let y = |p: Option<(f64, f64)>, open: f64| p.map_or(open, |p| seen(p).1);
            let (yl, yr) = (y(left, hi + y_max_m), y(right, lo + y_min_m));
            Line {
                yaw,
                off,
                slack: hi - lo - 2.0 * (off - mid).abs(),
                room: yl - yr,
                middle: left
                    .zip(right)
                    .map_or(s.waist, |(l, r)| ((l.0 + r.0) / 2.0, (l.1 + r.1) / 2.0)),
            }
        };
        let ahead = bearing(s.from, s.to);
        (-FIT_DEG..=FIT_DEG)
            .map(|d| try_yaw(wrap(ahead + f64::from(d).to_radians())))
            // The first of equals.
            .reduce(|best, l| if l.slack > best.slack { l } else { best })
            .expect("a heading")
    }

    /// A leg through `s` with the ways to it and on from it.
    fn lead_through(
        &mut self,
        cost: &Grid<u8>,
        posts: &[Post],
        s: &Stretch,
        reached: &Reached,
        start: Pose2,
        goal: Pose2,
    ) -> Result<Vec<(f64, f64)>, TightWhy> {
        let from = (start.x_m, start.y_m);
        let steps = (LEAD_M / LEAD_STEP_M).round() as i32;
        let mut leads: Vec<Option<f64>> = (0..=steps)
            .rev()
            .map(|k| Some(f64::from(k) * LEAD_STEP_M))
            .collect();
        if dist(from, s.from) < LEAD_M {
            // Nearer than that: from where the base stands, else from a spot on the way, and only
            // then by turning round for a longer lead.
            let own = -along(s.from, bearing(s.from, s.to), from).0;
            leads.sort_by_key(|l| l.is_some_and(|l| l > own));
            leads.insert(0, None);
        }
        let mut why = TightWhy::NoEntry;
        let mut ways = 0;
        for lead in leads {
            let line = self.fit(
                posts,
                s,
                lead.unwrap_or(0.0),
                lead.is_none().then_some(from),
            );
            if line.slack <= 0.0 {
                continue;
            }
            let yaw = line.yaw;
            let on_line = |x: f64| at(s.waist, yaw, (x, line.off));
            let entry = match lead {
                None => from,
                Some(l) => on_line(along(s.waist, yaw, s.from).0 - l),
            };
            let Some(exit) = self.exit(cost, |d| on_line(along(s.waist, yaw, s.to).0 + d)) else {
                why = TightWhy::NoExit;
                continue;
            };
            why = TightWhy::NoEntry;
            let facing = |(x_m, y_m), theta_rad| Pose2 {
                x_m,
                y_m,
                theta_rad,
            };
            // A search is dear: none for a spot the first one did not get to...
            let gets_there = match lead {
                None => self.turns_here(cost, posts, start, yaw),
                Some(_) => self.spin.gets_to(reached, facing(entry, yaw)),
            };
            if !gets_there || !self.leg_clear(cost, posts, entry, exit, yaw) {
                continue;
            }
            // ...nor past an exit it did, where it found no way on either.
            if self.spin.gets_to(reached, facing(exit, f64::NAN)) {
                return Err(TightWhy::NoWayOn);
            }
            if ways == WAYS_MAX {
                break;
            }
            ways += 1;
            let onto = match lead {
                None => Some(vec![from]),
                Some(_) => self.way_onto(cost, start, entry, yaw),
            };
            let Some(mut path) = onto else {
                continue;
            };
            let past = facing(exit, yaw);
            let on = self.spin.plan(cost, past, goal);
            // From another lead the way on would start at the same spot.
            path.extend(on.map_err(|_| TightWhy::NoWayOn)?);
            path.dedup();
            return Ok(path);
        }
        Err(why)
    }

    /// The first spot along `on_line`, a cell apart, with room for a whole turn.
    fn exit(&self, cost: &Grid<u8>, on_line: impl Fn(f64) -> (f64, f64)) -> Option<(f64, f64)> {
        let fp = spare(self.spin.opts.footprint, cost);
        (0..=(EXIT_M / cost.res) as usize)
            .map(|k| on_line(k as f64 * cost.res))
            .find(|q| {
                cost.at_xy(q.0, q.1).is_some_and(clear) && fp.turn_hit(cost, q.0, q.1).is_none()
            })
    }

    /// Whether the outline, as grown for each of `posts`, stays off them from `a` to `b`, which must
    /// lie ahead of a base facing `yaw`.
    fn leg_clear(
        &self,
        cost: &Grid<u8>,
        posts: &[Post],
        a: (f64, f64),
        b: (f64, f64),
        yaw: f64,
    ) -> bool {
        let fp = self.spin.legs_outline();
        let n = segment_samples(a, b, cost.res);
        along(a, yaw, b).0 > 0.0
            && segment_cells(cost, a, b).all(|c| c.is_some_and(clear))
            && (0..=n).all(|k| {
                let t = k as f64 / n as f64;
                let q = (a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1));
                let seen = frame(q, yaw);
                posts.iter().all(|p| {
                    let (x, y) = seen((p.x, p.y));
                    !fp.contains_grown(x, y, p.grow)
                })
            })
    }

    /// Whether the base may turn onto `yaw` where it stands, by the guard's own sweep.
    fn turns_here(&self, cost: &Grid<u8>, posts: &[Post], start: Pose2, yaw: f64) -> bool {
        let cells: Vec<Cell> = posts.iter().map(|p| (0, p.x, p.y)).collect();
        let fp = spare(self.spin.opts.footprint, cost);
        let (from, spot) = (start.theta_rad, (start.x_m, start.y_m));
        wrap(yaw - from).abs() <= LEG_YAW_TOL_RAD
            || both_ways(from, yaw)
                .into_iter()
                .any(|by| !arc_held(&fp, &cells, cost.res, spot, from, by, by))
    }

    /// The way to `entry` itself, where the base can turn onto `yaw`. `None` too where it ends on the
    /// centre of the entry's cell: the leg would not start on its line.
    fn way_onto(
        &mut self,
        cost: &Grid<u8>,
        start: Pose2,
        entry: (f64, f64),
        yaw: f64,
    ) -> Option<Vec<(f64, f64)>> {
        let to = Pose2 {
            x_m: entry.0,
            y_m: entry.1,
            theta_rad: yaw,
        };
        let tol = std::mem::replace(&mut self.spin.opts.goal_tolerance_m, 0.0);
        let way = self.spin.plan(cost, start, to);
        self.spin.opts.goal_tolerance_m = tol;
        way.ok().filter(|w| w.last() == Some(&entry))
    }
}

impl Planner for Through {
    /// With no points seen: every cell is judged at its centre.
    fn plan(
        &mut self,
        cost: &Grid<u8>,
        start: Pose2,
        goal: Pose2,
    ) -> Result<Vec<(f64, f64)>, PlanError> {
        self.plan_or_nearest(cost, &[], start, goal)
            .map_err(|r| r.unreached.error)
    }
}

/// The runs of `way` where a corner would touch something in a whole turn.
fn stretches(cost: &Grid<u8>, fp: &Footprint, way: &[(f64, f64)]) -> Vec<Stretch> {
    let fp = spare(*fp, cost);
    let tight = |&(x, y): &(f64, f64)| fp.turn_hit(cost, x, y).is_some();
    let mut out = Vec::new();
    let mut i = 0;
    while i < way.len() {
        let n = way[i..].iter().take_while(|p| tight(p)).count();
        if n > 0 {
            let room = |p: &(f64, f64)| {
                crate::costmap::nearest_lethal_m(cost, p.0, p.1, fp.circumscribed_m())
            };
            let run = &way[i..i + n];
            out.push(Stretch {
                // The spots before and after, which have room, give one of a single spot a way.
                from: way[i.saturating_sub(1)],
                to: way[(i + n).min(way.len() - 1)],
                waist: *run
                    .iter()
                    .min_by(|a, b| room(a).total_cmp(&room(b)))
                    .expect("not empty"),
            });
        }
        i += n + 1;
    }
    out
}

#[cfg(test)]
mod tests;
