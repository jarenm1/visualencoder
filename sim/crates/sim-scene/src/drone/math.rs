//! Host-side quaternion and sampling math, plus the seeded random stream of catalogue generation.
use glam::Vec3;

/// SplitMix64 increment (the golden-ratio gamma) and the two finalizer multipliers.
const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_MIX_A: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_MIX_B: u64 = 0x94D0_49BB_1331_11EB;
/// Salts the style into a stream key so each split draws independent streams.
const STYLE_SALT: u64 = 0x51;
/// `unit` keeps the high 24 bits, which fit a f32 mantissa exactly: 2^24 steps in [0, 1).
const UNIT_SHIFT: u32 = 40;
const UNIT_STEPS: f32 = 16_777_216.0;

/// Radical inverse of `n` in `base` (van der Corput sequence), in [0, 1).
pub(super) fn radical_inverse(mut n: u64, base: u64) -> f32 {
    let inv = 1.0 / base as f32;
    let mut scale = inv;
    let mut value = 0.0;
    while n > 0 {
        value += (n % base) as f32 * scale;
        n /= base;
        scale *= inv;
    }
    value
}

/// Hamilton product for xyzw quaternions: returns a * b.
pub(super) fn quat_mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}

pub(super) fn quat_axis_angle(axis: Vec3, angle: f32) -> [f32; 4] {
    let (s, c) = ((0.5 * angle).sin(), (0.5 * angle).cos());
    let v = axis * s;
    [v.x, v.y, v.z, c]
}

fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(SPLITMIX_MIX_A);
    z = (z ^ (z >> 27)).wrapping_mul(SPLITMIX_MIX_B);
    z ^ (z >> 31)
}

/// SplitMix64 stream. Host-only; never used on device.
pub(super) struct Rng(u64);

impl Rng {
    pub(super) fn stream(seed: u64, style: u32, index: u64) -> Self {
        Self(mix(mix(seed ^ mix(u64::from(style) + STYLE_SALT)) ^ index))
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(SPLITMIX_GAMMA);
        mix(self.0)
    }

    /// Uniform in [0, 1) from the high 24 bits.
    pub(super) fn unit(&mut self) -> f32 {
        (self.next_u64() >> UNIT_SHIFT) as f32 / UNIT_STEPS
    }

    pub(super) fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit()
    }

    pub(super) fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }

    /// Uniform point in the ball of the given radius, by rejection sampling.
    pub(super) fn in_ball(&mut self, radius: f32) -> Vec3 {
        loop {
            let v = Vec3::new(self.range(-1.0, 1.0), self.range(-1.0, 1.0), self.range(-1.0, 1.0));
            if v.length_squared() <= 1.0 {
                return v * radius;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quaternion_product_matches_glam() {
        let a = quat_axis_angle(Vec3::X, 0.2);
        let b = quat_axis_angle(Vec3::Y, 0.7);
        let ours = quat_mul(a, b);
        let reference = (glam::Quat::from_array(a) * glam::Quat::from_array(b)).to_array();
        for (x, y) in ours.iter().zip(reference) {
            assert!((x - y).abs() < 1e-6);
        }
    }
}
