/// Default Niri spring damping ratio (`1.0` = critically damped, no bounce).
pub const DEFAULT_SPRING_DAMPING_RATIO: f64 = 1.0;
/// Default Niri spring stiffness (`800.0` = crisp, fluid horizontal view movement).
pub const DEFAULT_SPRING_STIFFNESS: f64 = 800.0;
/// Default Niri spring convergence threshold (`0.0001`).
pub const DEFAULT_SPRING_EPSILON: f64 = 0.0001;
/// Default animation slowdown multiplier (`1.0` = normal speed).
pub const DEFAULT_ANIMATION_SLOWDOWN: f64 = 1.0;

pub const MIN_SPRING_DAMPING_RATIO: f64 = 0.1;
pub const MAX_SPRING_DAMPING_RATIO: f64 = 10.0;
pub const MIN_SPRING_STIFFNESS: f64 = 1.0;
pub const MAX_SPRING_STIFFNESS: f64 = 10_000.0;
pub const MIN_SPRING_EPSILON: f64 = 0.00001;
pub const MAX_SPRING_EPSILON: f64 = 0.1;
pub const MIN_ANIMATION_SLOWDOWN: f64 = 0.1;
pub const MAX_ANIMATION_SLOWDOWN: f64 = 10.0;
/// Upper bound for physical spring settling duration in milliseconds.
pub const MAX_SPRING_DURATION_MS: u64 = 2000;

/// Physical damped harmonic oscillator parameters matching Niri's `spring` config.
///
/// Models a unit-mass spring: `x'' + 2 * damping_ratio * sqrt(stiffness) * x' + stiffness * x = 0`.
/// - `damping_ratio < 1.0`: underdamped (gentle overshoot / bounce, e.g. `0.8`).
/// - `damping_ratio == 1.0`: critically damped (fastest smooth settle without bounce).
/// - `damping_ratio > 1.0`: overdamped (heavier, slower approach without bounce).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SpringParams {
    pub damping_ratio: f64,
    pub stiffness: f64,
    pub epsilon: f64,
}

impl Default for SpringParams {
    fn default() -> Self {
        Self {
            damping_ratio: DEFAULT_SPRING_DAMPING_RATIO,
            stiffness: DEFAULT_SPRING_STIFFNESS,
            epsilon: DEFAULT_SPRING_EPSILON,
        }
    }
}

impl SpringParams {
    pub const fn new(damping_ratio: f64, stiffness: f64, epsilon: f64) -> Self {
        Self {
            damping_ratio,
            stiffness,
            epsilon,
        }
    }

    /// Return sanitized parameters clamped to safe finite ranges.
    pub fn sanitized(self) -> Self {
        let damping_ratio = if self.damping_ratio.is_finite() {
            self.damping_ratio
                .clamp(MIN_SPRING_DAMPING_RATIO, MAX_SPRING_DAMPING_RATIO)
        } else {
            DEFAULT_SPRING_DAMPING_RATIO
        };
        let stiffness = if self.stiffness.is_finite() {
            self.stiffness
                .clamp(MIN_SPRING_STIFFNESS, MAX_SPRING_STIFFNESS)
        } else {
            DEFAULT_SPRING_STIFFNESS
        };
        let epsilon = if self.epsilon.is_finite() {
            self.epsilon.clamp(MIN_SPRING_EPSILON, MAX_SPRING_EPSILON)
        } else {
            DEFAULT_SPRING_EPSILON
        };
        Self {
            damping_ratio,
            stiffness,
            epsilon,
        }
    }

    /// Evaluate normalized unit-step progress (`0.0 -> 1.0`) at time `t_sec` in seconds.
    /// May briefly exceed `1.0` when `damping_ratio < 1.0` (underdamped bounce).
    pub fn unit_progress(self, t_sec: f64) -> f64 {
        if t_sec <= 0.0 || !t_sec.is_finite() {
            return 0.0;
        }
        let solver = SpringSolver::new(self, -1.0, 0.0);
        1.0 + solver.displacement(t_sec)
    }

    /// Natural settling duration in milliseconds for a unit-step spring,
    /// bounded by `max_ms`.
    pub fn unit_settling_duration_ms(self, max_ms: u64) -> u64 {
        let solver = SpringSolver::new(self, -1.0, 0.0);
        solver.settling_duration_ms(max_ms)
    }
}

/// Sanitize a global slowdown factor into `[MIN_ANIMATION_SLOWDOWN, MAX_ANIMATION_SLOWDOWN]`.
pub fn sanitize_slowdown(slowdown: f64) -> f64 {
    if slowdown.is_finite() {
        slowdown.clamp(MIN_ANIMATION_SLOWDOWN, MAX_ANIMATION_SLOWDOWN)
    } else {
        DEFAULT_ANIMATION_SLOWDOWN
    }
}

/// Scale a millisecond duration by a global slowdown multiplier, keeping `0` instant.
/// When `slowdown == 1.0`, returns `duration_ms` unchanged.
pub fn scale_duration_ms(duration_ms: u64, slowdown: f64, max_ms: u64) -> u64 {
    if duration_ms == 0 {
        return 0;
    }
    let s = sanitize_slowdown(slowdown);
    if (s - DEFAULT_ANIMATION_SLOWDOWN).abs() <= 1e-9 {
        return duration_ms;
    }
    ((duration_ms as f64 * s).round() as u64).clamp(1, max_ms.max(duration_ms))
}

/// Exact closed-form analytical solver for a unit-mass damped harmonic oscillator.
/// Evaluates in O(1) time per frame with zero allocations.
#[derive(Debug, Clone, Copy)]
pub struct SpringSolver {
    omega0: f64,
    epsilon: f64,
    scale: f64,
    regime: SpringRegime,
}

#[derive(Debug, Clone, Copy)]
enum SpringRegime {
    Underdamped {
        gamma: f64,
        omega_d: f64,
        c1: f64,
        c2: f64,
    },
    CriticallyDamped {
        c1: f64,
        c2: f64,
    },
    Overdamped {
        r1: f64,
        r2: f64,
        c1: f64,
        c2: f64,
    },
}

impl SpringSolver {
    /// Construct an analytical solver for initial displacement `x0 = start - target`
    /// and initial velocity `v0` (in the same units per second).
    pub fn new(params: SpringParams, x0: f64, v0: f64) -> Self {
        let p = params.sanitized();
        let omega0 = p.stiffness.sqrt();
        let zeta = p.damping_ratio;
        let x0 = if x0.is_finite() { x0 } else { 0.0 };
        let v0 = if v0.is_finite() { v0 } else { 0.0 };
        let scale = x0.abs().max((v0 / omega0).abs()).max(1.0);

        let regime = if (zeta - 1.0).abs() <= 1e-6 {
            SpringRegime::CriticallyDamped {
                c1: x0,
                c2: v0 + omega0 * x0,
            }
        } else if zeta < 1.0 {
            let gamma = zeta * omega0;
            let omega_d = omega0 * (1.0 - zeta * zeta).sqrt();
            let c1 = x0;
            let c2 = (v0 + gamma * x0) / omega_d;
            SpringRegime::Underdamped {
                gamma,
                omega_d,
                c1,
                c2,
            }
        } else {
            let s = omega0 * (zeta * zeta - 1.0).sqrt();
            let r1 = -zeta * omega0 + s;
            let r2 = -zeta * omega0 - s;
            let c1 = (v0 - r2 * x0) / (r1 - r2);
            let c2 = x0 - c1;
            SpringRegime::Overdamped { r1, r2, c1, c2 }
        };

        Self {
            omega0,
            epsilon: p.epsilon,
            scale,
            regime,
        }
    }

    /// Displacement `x(t)` from target at time `t_sec >= 0`.
    pub fn displacement(&self, t_sec: f64) -> f64 {
        let t = t_sec.max(0.0);
        match self.regime {
            SpringRegime::Underdamped {
                gamma,
                omega_d,
                c1,
                c2,
            } => {
                let decay = (-gamma * t).exp();
                let (sin_wt, cos_wt) = (omega_d * t).sin_cos();
                decay * (c1 * cos_wt + c2 * sin_wt)
            }
            SpringRegime::CriticallyDamped { c1, c2 } => {
                (-self.omega0 * t).exp() * (c1 + c2 * t)
            }
            SpringRegime::Overdamped { r1, r2, c1, c2 } => c1 * (r1 * t).exp() + c2 * (r2 * t).exp(),
        }
    }

    /// Instantaneous velocity `x'(t)` at time `t_sec >= 0`.
    pub fn velocity(&self, t_sec: f64) -> f64 {
        let t = t_sec.max(0.0);
        match self.regime {
            SpringRegime::Underdamped {
                gamma,
                omega_d,
                c1,
                c2,
            } => {
                let decay = (-gamma * t).exp();
                let (sin_wt, cos_wt) = (omega_d * t).sin_cos();
                decay
                    * ((c2 * omega_d - c1 * gamma) * cos_wt
                        - (c1 * omega_d + c2 * gamma) * sin_wt)
            }
            SpringRegime::CriticallyDamped { c1, c2 } => {
                (-self.omega0 * t).exp() * (c2 - self.omega0 * (c1 + c2 * t))
            }
            SpringRegime::Overdamped { r1, r2, c1, c2 } => {
                c1 * r1 * (r1 * t).exp() + c2 * r2 * (r2 * t).exp()
            }
        }
    }

    /// Normalized mechanical-energy amplitude `sqrt(x^2 + (v/omega0)^2) / scale`.
    /// Monotonically non-increasing for all damping ratios > 0, so zero-crossings
    /// during underdamped oscillation never trigger premature completion.
    fn normalized_amplitude(&self, t_sec: f64) -> f64 {
        let x = self.displacement(t_sec);
        let v_norm = self.velocity(t_sec) / self.omega0;
        x.hypot(v_norm) / self.scale
    }

    /// Compute the exact settling duration in milliseconds where the spring's
    /// energy amplitude drops below `epsilon`, clamped to `[16, max_ms]`.
    pub fn settling_duration_ms(&self, max_ms: u64) -> u64 {
        if max_ms == 0 {
            return 0;
        }
        let max_t = max_ms as f64 / 1000.0;
        if self.normalized_amplitude(max_t) > self.epsilon {
            return max_ms;
        }
        let mut lo = 0.0_f64;
        let mut hi = max_t;
        for _ in 0..16 {
            let mid = 0.5 * (lo + hi);
            if self.normalized_amplitude(mid) <= self.epsilon {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        ((hi * 1000.0).ceil() as u64).clamp(16.min(max_ms), max_ms)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Easing {
    /// Linear interpolation (constant speed).
    Linear,
    /// Smooth deceleration (starts fast, ends slow).
    #[default]
    EaseOut,
    /// Smooth acceleration (starts slow, ends fast).
    EaseIn,
    /// Smooth acceleration and deceleration.
    EaseInOut,
    /// Physical spring curve matching Niri (configurable damping_ratio, stiffness, epsilon).
    Spring,
}

/// Dimensionless spring decay factor over `[0, 1]` (`omega_0 * T`).
/// Used by unit-interval `Easing::Spring.apply(t)` callers without custom `SpringParams`.
const SPRING_ALPHA: f64 = 9.9;

impl Easing {
    /// Eases progress after clamping it to 0.0–1.0.
    pub fn apply(&self, t: f64) -> f64 {
        let t = t.clamp(0.0, 1.0);
        match self {
            Easing::Linear => t,
            Easing::EaseOut => 1.0 - (1.0 - t).powi(3),
            Easing::EaseIn => t.powi(3),
            Easing::EaseInOut => {
                if t < 0.5 {
                    4.0 * t.powi(3)
                } else {
                    1.0 - (-2.0 * t + 2.0).powi(3) / 2.0
                }
            }
            Easing::Spring => {
                let norm = 1.0 - (1.0 + SPRING_ALPHA) * (-SPRING_ALPHA).exp();
                ((1.0 - (1.0 + SPRING_ALPHA * t) * (-SPRING_ALPHA * t).exp()) / norm)
                    .clamp(0.0, 1.0)
            }
        }
    }

    /// Derivative `d(apply(t))/dt` at `t` in `[0, 1]`.
    pub fn derivative(&self, t: f64) -> f64 {
        let t = t.clamp(0.0, 1.0);
        match self {
            Easing::Linear => 1.0,
            Easing::EaseOut => 3.0 * (1.0 - t).powi(2),
            Easing::EaseIn => 3.0 * t.powi(2),
            Easing::EaseInOut => {
                if t < 0.5 {
                    12.0 * t.powi(2)
                } else {
                    6.0 * (1.0 - t).powi(2)
                }
            }
            Easing::Spring => {
                let norm = 1.0 - (1.0 + SPRING_ALPHA) * (-SPRING_ALPHA).exp();
                (SPRING_ALPHA * SPRING_ALPHA * t * (-SPRING_ALPHA * t).exp()) / norm
            }
        }
    }
}

/// Duration of scroll animations in milliseconds.
pub const DEFAULT_ANIMATION_DURATION_MS: u64 = 200;

#[derive(Debug, Clone)]
pub struct ScrollAnimation {
    pub start_offset: f64,
    pub target_offset: f64,
    /// Animation duration in milliseconds.
    pub duration_ms: u64,
    /// Elapsed time in milliseconds.
    pub elapsed_ms: u64,
    pub easing: Easing,
    /// Initial velocity in pixels per normalized duration `[0, 1]` (legacy normalized spring)
    /// or pixels per second (when `spring_solver` is `Some`).
    pub initial_velocity: f64,
    /// Analytical Niri spring solver when driven by physical `SpringParams`.
    spring_solver: Option<SpringSolver>,
    /// Global slowdown multiplier (`1.0` = normal).
    slowdown: f64,
}

impl ScrollAnimation {
    pub fn new(start: f64, target: f64, duration_ms: u64, easing: Easing) -> Self {
        Self {
            start_offset: start,
            target_offset: target,
            duration_ms,
            elapsed_ms: 0,
            easing,
            initial_velocity: 0.0,
            spring_solver: None,
            slowdown: DEFAULT_ANIMATION_SLOWDOWN,
        }
    }

    pub fn with_velocity(
        start: f64,
        target: f64,
        duration_ms: u64,
        easing: Easing,
        initial_velocity_px_per_sec: f64,
    ) -> Self {
        let mut initial_velocity = if duration_ms == 0 {
            0.0
        } else {
            initial_velocity_px_per_sec * (duration_ms as f64 / 1000.0)
        };
        // A critically-damped retarget continuing toward `target` must not
        // launch with synthetic momentum larger than `SPRING_ALPHA * |d0|`,
        // which would overshoot the destination column and snap back.
        let d0 = start - target;
        if easing == Easing::Spring && d0 * initial_velocity < 0.0 {
            let max_same_dir = SPRING_ALPHA * d0.abs();
            initial_velocity = initial_velocity.clamp(-max_same_dir, max_same_dir);
        }
        Self {
            start_offset: start,
            target_offset: target,
            duration_ms,
            elapsed_ms: 0,
            easing,
            initial_velocity,
            spring_solver: None,
            slowdown: DEFAULT_ANIMATION_SLOWDOWN,
        }
    }

    /// Create an animation using Niri's physical spring parameters and global slowdown.
    ///
    /// When `duration_ms == 0`, the animation snaps instantly even for `Easing::Spring`.
    /// When `easing == Easing::Spring` and `duration_ms > 0`, the duration is derived
    /// physically from `spring` (scaled by `slowdown` and bounded by `MAX_SPRING_DURATION_MS`).
    pub fn with_spring(
        start: f64,
        target: f64,
        duration_ms: u64,
        easing: Easing,
        initial_velocity_px_per_sec: f64,
        spring: SpringParams,
        slowdown: f64,
    ) -> Self {
        let slowdown = sanitize_slowdown(slowdown);
        if duration_ms == 0 {
            return Self::new(start, target, 0, easing);
        }
        if easing != Easing::Spring {
            let scaled = scale_duration_ms(duration_ms, slowdown, MAX_SPRING_DURATION_MS);
            return Self {
                slowdown,
                ..Self::with_velocity(start, target, scaled, easing, initial_velocity_px_per_sec)
            };
        }

        let spring = spring.sanitized();
        let omega0 = spring.stiffness.sqrt();
        let d0 = start - target;
        // Convert screen-time px/s into unscaled spring-time velocity.
        let mut v0 = if initial_velocity_px_per_sec.is_finite() {
            initial_velocity_px_per_sec * slowdown
        } else {
            0.0
        };
        if spring.damping_ratio >= 1.0 && d0 * v0 < 0.0 {
            // Critically/overdamped retarget continuing toward `target`: cap
            // momentum so rapid repeated taps stay monotonic without overshoot.
            let max_same_dir = omega0 * d0.abs();
            v0 = v0.clamp(-max_same_dir, max_same_dir);
        } else if spring.damping_ratio < 1.0 {
            // Underdamped spring: allow natural bounce, but cap extreme spam
            // momentum so repeated key presses stay controlled.
            let cap = 3.0 * omega0 * d0.abs().max(200.0);
            v0 = v0.clamp(-cap, cap);
        }

        let solver = SpringSolver::new(spring, d0, v0);
        let natural_ms = solver.settling_duration_ms(MAX_SPRING_DURATION_MS);
        let physical_duration_ms =
            scale_duration_ms(natural_ms, slowdown, MAX_SPRING_DURATION_MS);

        Self {
            start_offset: start,
            target_offset: target,
            duration_ms: physical_duration_ms,
            elapsed_ms: 0,
            easing,
            initial_velocity: v0,
            spring_solver: Some(solver),
            slowdown,
        }
    }

    pub fn is_complete(&self) -> bool {
        self.elapsed_ms >= self.duration_ms
    }

    /// Get the current progress (0.0 to 1.0).
    pub fn progress(&self) -> f64 {
        if self.duration_ms == 0 {
            return 1.0;
        }
        (self.elapsed_ms as f64 / self.duration_ms as f64).clamp(0.0, 1.0)
    }

    pub fn current_offset(&self) -> f64 {
        if self.is_complete() {
            return self.target_offset;
        }
        if let Some(solver) = self.spring_solver {
            let t_sec = (self.elapsed_ms as f64 / 1000.0) / self.slowdown;
            return self.target_offset + solver.displacement(t_sec);
        }
        let u = self.progress();
        if self.easing == Easing::Spring && self.initial_velocity != 0.0 {
            let d0 = self.start_offset - self.target_offset;
            let vu = self.initial_velocity;
            let raw = |s: f64| {
                self.target_offset + (-SPRING_ALPHA * s).exp() * (d0 + (vu + SPRING_ALPHA * d0) * s)
            };
            let residual = raw(1.0) - self.target_offset;
            return raw(u) - u * u * residual;
        }
        let eased_progress = self.easing.apply(u);
        self.start_offset + (self.target_offset - self.start_offset) * eased_progress
    }

    /// Current instantaneous velocity in pixels per second.
    pub fn current_velocity_per_sec(&self) -> f64 {
        if self.duration_ms == 0 || self.is_complete() {
            return 0.0;
        }
        if let Some(solver) = self.spring_solver {
            let t_sec = (self.elapsed_ms as f64 / 1000.0) / self.slowdown;
            return solver.velocity(t_sec) / self.slowdown;
        }
        let u = self.progress();
        let vel_per_u = if self.easing == Easing::Spring && self.initial_velocity != 0.0 {
            let d0 = self.start_offset - self.target_offset;
            let vu = self.initial_velocity;
            let a = SPRING_ALPHA;
            let c1 = vu + a * d0;
            let residual = (-a).exp() * (d0 + c1);
            (-a * d0 + c1 - a * c1 * u) * (-a * u).exp() - 2.0 * u * residual
        } else {
            (self.target_offset - self.start_offset) * self.easing.derivative(u)
        };
        vel_per_u / (self.duration_ms as f64 / 1000.0)
    }

    /// Advances by milliseconds; returns whether the animation is still running.
    pub fn tick(&mut self, delta_ms: u64) -> bool {
        self.elapsed_ms = self.elapsed_ms.saturating_add(delta_ms);
        !self.is_complete()
    }

    pub fn target(&self) -> f64 {
        self.target_offset
    }
}
