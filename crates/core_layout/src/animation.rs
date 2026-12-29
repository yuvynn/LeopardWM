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
    /// Critically damped spring curve matching Niri / Pond (damping-ratio 1.0).
    Spring,
}

/// Dimensionless spring decay factor over `[0, 1]` (`omega_0 * T`).
/// Matches Niri's critically damped spring (`damping-ratio = 1.0`, `stiffness = 800..1000`,
/// `epsilon = 0.0001..0.0005`) over ~300-350ms.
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
                ((1.0 - (1.0 + SPRING_ALPHA * t) * (-SPRING_ALPHA * t).exp()) / norm).clamp(0.0, 1.0)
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
    /// Initial velocity in pixels per normalized duration `[0, 1]`.
    /// Non-zero when a spring animation is retargeted mid-flight.
    pub initial_velocity: f64,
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
