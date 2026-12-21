/// Minimal complex number used by the matrix utilities.
#[derive(Clone, Copy, Debug, Default)]
pub struct Complex {
    pub re: f64,
    pub im: f64,
}

impl Complex {
    pub fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
    pub fn zero() -> Self {
        Self { re: 0.0, im: 0.0 }
    }
    pub fn one() -> Self {
        Self { re: 1.0, im: 0.0 }
    }
    pub fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }
    pub fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
    #[allow(clippy::should_implement_trait)]
    pub fn add(self, other: Self) -> Self {
        Self::new(self.re + other.re, self.im + other.im)
    }
    #[allow(clippy::should_implement_trait)]
    pub fn mul(self, other: Self) -> Self {
        Self::new(
            self.re * other.re - self.im * other.im,
            self.re * other.im + self.im * other.re,
        )
    }
    pub fn scale(self, s: f64) -> Self {
        Self::new(self.re * s, self.im * s)
    }
}

/// Dense complex matrix with row-major storage.
#[derive(Clone, Debug)]
pub struct CMatrix {
    pub n: usize,
    pub data: Vec<Complex>,
}

impl CMatrix {
    pub fn zeros(n: usize) -> Self {
        Self {
            n,
            data: vec![Complex::zero(); n * n],
        }
    }

    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n);
        for i in 0..n {
            m.set(i, i, Complex::one());
        }
        m
    }

    pub fn get(&self, r: usize, c: usize) -> Complex {
        self.data[r * self.n + c]
    }

    pub fn set(&mut self, r: usize, c: usize, val: Complex) {
        self.data[r * self.n + c] = val;
    }

    pub fn matmul(&self, other: &Self) -> Self {
        let n = self.n;
        let mut out = Self::zeros(n);
        for i in 0..n {
            for k in 0..n {
                let a = self.get(i, k);
                if a.re == 0.0 && a.im == 0.0 {
                    continue;
                }
                for j in 0..n {
                    let cur = out.get(i, j);
                    out.set(i, j, cur.add(a.mul(other.get(k, j))));
                }
            }
        }
        out
    }

    pub fn add(&self, other: &Self) -> Self {
        let mut out = Self::zeros(self.n);
        for i in 0..self.data.len() {
            out.data[i] = self.data[i].add(other.data[i]);
        }
        out
    }

    pub fn scale(&self, s: f64) -> Self {
        let mut out = Self::zeros(self.n);
        for i in 0..self.data.len() {
            out.data[i] = self.data[i].scale(s);
        }
        out
    }

    /// Matrix exponential via scaling-and-squaring + Taylor series.
    /// Suitable for small skew-Hermitian generators (A = -i H dt).
    pub fn expm(&self) -> Self {
        let n = self.n;
        let norm: f64 = self.data.iter().map(|c| c.norm_sqr()).sum::<f64>().sqrt();
        let s = if norm > 0.5 {
            (norm / 0.5).log2().ceil().max(0.0) as u32
        } else {
            0
        };
        let scale_factor = 1.0 / ((1u64 << s) as f64);
        let a_scaled = self.scale(scale_factor);

        let mut term = CMatrix::identity(n);
        let mut result = CMatrix::identity(n);
        for k in 1..=10 {
            term = term.matmul(&a_scaled).scale(1.0 / (k as f64));
            result = result.add(&term);
        }

        for _ in 0..s {
            result = result.matmul(&result);
        }
        result
    }

    /// Computes both U = exp(A) and the directional Frechet derivative L_exp(A, E)
    /// using the 2n x 2n block identity:
    ///   exp([A E; 0 A]) = [exp(A) L_exp(A,E); 0 exp(A)].
    pub fn expm_frechet(a: &Self, e: &Self) -> (Self, Self) {
        let n = a.n;
        let mut block = CMatrix::zeros(2 * n);
        for r in 0..n {
            for c in 0..n {
                block.set(r, c, a.get(r, c));
                block.set(r, n + c, e.get(r, c));
                block.set(n + r, n + c, a.get(r, c));
            }
        }
        let exp_block = block.expm();
        let mut u = CMatrix::zeros(n);
        let mut du = CMatrix::zeros(n);
        for r in 0..n {
            for c in 0..n {
                u.set(r, c, exp_block.get(r, c));
                du.set(r, c, exp_block.get(r, n + c));
            }
        }
        (u, du)
    }
}
