//! Reproducible prediction intervals. The two fixed simulation protocols
//! use PCG64 and a 256-layer normal ziggurat compatible with NumPy's
//! default_rng. See NOTICE for the NumPy, Julia and PCG licenses.

use std::sync::LazyLock;

const RADIUS: f64 = 3.654_152_885_361_009;
const STRIP_AREA: f64 = 0.004_928_673_233_974_654;
const MANTISSA: f64 = (1_u64 << 52) as f64;

struct Strip {
    width: f64,
    ceiling: f64,
    inner: u64,
}

static NORMAL: LazyLock<[Strip; 256]> = LazyLock::new(|| {
    // All strips include identical mass. Recompute the boundaries by
    // inverting the Gaussian kernel instead of storing a table of constants.
    let mut x = [0.; 256];
    let density = |z: f64| (-0.5 * z * z).exp();
    x[255] = RADIUS;
    x[0] = STRIP_AREA / density(RADIUS);
    for j in (1..255).rev() {
        x[j] = (-2. * (density(x[j + 1]) + STRIP_AREA / x[j + 1]).ln()).sqrt();
    }
    std::array::from_fn(|j| {
        let previous = match j {
            0 => RADIUS,
            1 => 0.,
            _ => x[j - 1],
        };
        Strip {
            width: x[j] / MANTISSA,
            ceiling: if j == 0 { 1. } else { density(x[j]) },
            inner: (previous / x[j] * MANTISSA) as u64,
        }
    })
});

pub struct Stream {
    state: u128,
    increment: u128,
}

impl Stream {
    // Initial stream parameters from numpy.random.PCG64(seed).state['state'].
    pub fn theta() -> Self {
        Self {
            state: 35399562948360463058890781895381311971,
            increment: 87136372517582989555478159403783844777,
        }
    }
    pub fn ces() -> Self {
        Self {
            state: 207833532711051698738587646355624148094,
            increment: 194290289479364712180083596243593368443,
        }
    }
    fn word(&mut self) -> u64 {
        self.state = self
            .state
            .wrapping_mul(47026247687942121848144207491837523525)
            .wrapping_add(self.increment);
        let mixed = ((self.state >> 64) as u64) ^ (self.state as u64);
        mixed.rotate_right((self.state >> 122) as u32)
    }
    fn uniform(&mut self) -> f64 {
        (self.word() >> 11) as f64 / (1_u64 << 53) as f64
    }

    pub fn gaussian(&mut self) -> f64 {
        loop {
            let word = self.word();
            let index = (word & 255) as usize;
            let position = (word >> 9) & ((1_u64 << 52) - 1);
            let strip = &NORMAL[index];
            let x = (position as f64) * strip.width * if (word & 256) == 0 { 1. } else { -1. };
            if position < strip.inner {
                return x;
            }
            if index == 0 {
                loop {
                    let tail = -(-self.uniform()).ln_1p() / RADIUS;
                    let vertical = -(-self.uniform()).ln_1p();
                    if 2. * vertical > tail * tail {
                        return (RADIUS + tail) * if position & 256 == 0 { 1. } else { -1. };
                    }
                }
            }
            let height =
                strip.ceiling + (NORMAL[index - 1].ceiling - strip.ceiling) * self.uniform();
            if height < (-0.5 * x * x).exp() {
                return x;
            }
        }
    }
}

pub fn quantiles(samples: &mut [f64], levels: &[f64], out: &mut [Vec<f64>], point: f64) {
    samples.sort_unstable_by(f64::total_cmp);
    for (&level, row) in levels.iter().zip(out.iter_mut()) {
        let pos = level * (samples.len() - 1) as f64;
        let lo = samples[pos.floor() as usize];
        let hi = samples[pos.ceil() as usize];
        row.push(if level == 0.5 {
            point
        } else {
            lo + pos.fract() * (hi - lo)
        });
    }
}

#[cfg(test)]
mod tests {
    use super::{quantiles, Stream};

    #[test]
    fn quantiles_interpolate_between_draws_and_preserve_the_point_forecast() {
        let mut samples = [4., 0., 6., 2.];
        let mut result = [vec![], vec![], vec![]];

        quantiles(&mut samples, &[0.25, 0.5, 0.75], &mut result, 3.5);

        assert_eq!(result, [vec![1.5], vec![3.5], vec![4.5]]);
    }

    #[test]
    fn seeded_streams_stay_in_sync_through_tail_rejections() {
        for (model, mut stream, expected) in [
            ("Theta", Stream::theta(), 0.22864219959011586),
            ("CES", Stream::ces(), -1.2954535350286405),
        ] {
            let draws = std::iter::repeat_with(|| stream.gaussian());
            let millionth = draws.take(1_000_000).last().unwrap();

            assert!((millionth - expected).abs() < 1e-12, "{model}: {millionth}");
        }
    }
}
