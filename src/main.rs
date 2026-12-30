struct Rng {
    s: u64,
}

impl Rng {
    #[inline(always)]
    fn next(&mut self) -> f32 {
        let mut x = self.s;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.s = x;
        ((x >> 40) as f32) * (1.0 / 16777216.0)
    }

    #[inline(always)]
    fn range(&mut self, scale: f32) -> f32 {
        (self.next() * 2.0 - 1.0) * scale
    }
}

struct Net {
    sizes: Vec<usize>,
    wo: Vec<usize>,
    bo: Vec<usize>,
    ao: Vec<usize>,
    w: Vec<f32>,
    b: Vec<f32>,
    gw: Vec<f32>,
    gb: Vec<f32>,
    mw: Vec<f32>,
    vw: Vec<f32>,
    mb: Vec<f32>,
    vb: Vec<f32>,
    act: Vec<f32>,
    delta: Vec<f32>,
    t: i32,
}

impl Net {
    fn new(sizes: &[usize], seed: u64) -> Self {
        let nl = sizes.len() - 1;
        let mut wo = Vec::with_capacity(nl);
        let mut bo = Vec::with_capacity(nl);
        let mut ao = Vec::with_capacity(sizes.len());
        let mut nw = 0usize;
        let mut nb = 0usize;
        let mut na = 0usize;

        for l in 0..sizes.len() {
            ao.push(na);
            na += sizes[l];
        }
        for l in 0..nl {
            wo.push(nw);
            bo.push(nb);
            nw += sizes[l] * sizes[l + 1];
            nb += sizes[l + 1];
        }

        let mut rng = Rng { s: seed };
        let mut w = Vec::with_capacity(nw);
        for l in 0..nl {
            let scale = (6.0 / (sizes[l] + sizes[l + 1]) as f32).sqrt();
            let count = sizes[l] * sizes[l + 1];
            for _ in 0..count {
                w.push(rng.range(scale));
            }
        }

        Self {
            sizes: sizes.to_vec(),
            wo,
            bo,
            ao,
            w,
            b: vec![0.0; nb],
            gw: vec![0.0; nw],
            gb: vec![0.0; nb],
            mw: vec![0.0; nw],
            vw: vec![0.0; nw],
            mb: vec![0.0; nb],
            vb: vec![0.0; nb],
            act: vec![0.0; na],
            delta: vec![0.0; nb],
            t: 0,
        }
    }

    #[inline(always)]
    fn sig(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    #[inline(always)]
    fn dot(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        let mut i = 0usize;
        while i + 4 <= n {
            s0 = a[i].mul_add(b[i], s0);
            s1 = a[i + 1].mul_add(b[i + 1], s1);
            s2 = a[i + 2].mul_add(b[i + 2], s2);
            s3 = a[i + 3].mul_add(b[i + 3], s3);
            i += 4;
        }
        let mut s = (s0 + s1) + (s2 + s3);
        while i < n {
            s = a[i].mul_add(b[i], s);
            i += 1;
        }
        s
    }

    fn forward(&mut self, input: &[f32]) -> &[f32] {
        let nl = self.sizes.len() - 1;
        self.act[0..self.sizes[0]].copy_from_slice(input);

        for l in 0..nl {
            let in_n = self.sizes[l];
            let out_n = self.sizes[l + 1];
            let w_off = self.wo[l];
            let b_off = self.bo[l];
            let a_in = self.ao[l];
            let a_out = self.ao[l + 1];
            let last = l == nl - 1;

            for j in 0..out_n {
                let row = w_off + j * in_n;
                let z = self.b[b_off + j] + Self::dot(&self.w[row..row + in_n], &self.act[a_in..a_in + in_n]);
                self.act[a_out + j] = if last { Self::sig(z) } else { z.tanh() };
            }
        }

        let last_off = self.ao[nl];
        &self.act[last_off..last_off + self.sizes[nl]]
    }

    fn backward(&mut self, input: &[f32], target: &[f32]) -> f32 {
        let nl = self.sizes.len() - 1;
        self.forward(input);

        let out_n = self.sizes[nl];
        let out_a = self.ao[nl];
        let out_b = self.bo[nl - 1];
        let mut loss = 0.0f32;
        for j in 0..out_n {
            let y = self.act[out_a + j].clamp(1e-7, 1.0 - 1e-7);
            let t = target[j];
            loss -= t.mul_add(y.ln(), (1.0 - t) * (1.0 - y).ln());
            self.delta[out_b + j] = y - t;
        }

        for l in (0..nl).rev() {
            let in_n = self.sizes[l];
            let cur_n = self.sizes[l + 1];
            let w_off = self.wo[l];
            let b_off = self.bo[l];
            let a_in = self.ao[l];

            for j in 0..cur_n {
                let d = self.delta[b_off + j];
                self.gb[b_off + j] += d;
                let row = w_off + j * in_n;
                for i in 0..in_n {
                    self.gw[row + i] = d.mul_add(self.act[a_in + i], self.gw[row + i]);
                }
            }

            if l > 0 {
                let prev_b = self.bo[l - 1];
                for i in 0..in_n {
                    self.delta[prev_b + i] = 0.0;
                }
                for j in 0..cur_n {
                    let d = self.delta[b_off + j];
                    let row = w_off + j * in_n;
                    for i in 0..in_n {
                        self.delta[prev_b + i] = self.w[row + i].mul_add(d, self.delta[prev_b + i]);
                    }
                }
                for i in 0..in_n {
                    let a = self.act[a_in + i];
                    self.delta[prev_b + i] *= 1.0 - a * a;
                }
            }
        }

        loss
    }

    fn adamw(&mut self, lr: f32, inv_batch: f32, wd: f32) {
        let b1 = 0.9f32;
        let b2 = 0.999f32;
        let eps = 1e-8f32;
        self.t += 1;
        let bc1 = 1.0 / (1.0 - b1.powi(self.t));
        let bc2 = 1.0 / (1.0 - b2.powi(self.t));
        let decay = 1.0 - lr * wd;

        for i in 0..self.w.len() {
            let g = self.gw[i] * inv_batch;
            let m = b1.mul_add(self.mw[i], (1.0 - b1) * g);
            let v = b2.mul_add(self.vw[i], (1.0 - b2) * g * g);
            self.mw[i] = m;
            self.vw[i] = v;
            self.w[i] = self.w[i] * decay - lr * (m * bc1) / ((v * bc2).sqrt() + eps);
            self.gw[i] = 0.0;
        }

        for i in 0..self.b.len() {
            let g = self.gb[i] * inv_batch;
            let m = b1.mul_add(self.mb[i], (1.0 - b1) * g);
            let v = b2.mul_add(self.vb[i], (1.0 - b2) * g * g);
            self.mb[i] = m;
            self.vb[i] = v;
            self.b[i] -= lr * (m * bc1) / ((v * bc2).sqrt() + eps);
            self.gb[i] = 0.0;
        }
    }
}

fn main() {
    let data: [([f32; 2], [f32; 1]); 4] = [
        ([0.0, 0.0], [0.0]),
        ([0.0, 1.0], [1.0]),
        ([1.0, 0.0], [1.0]),
        ([1.0, 1.0], [0.0]),
    ];

    let mut net = Net::new(&[2, 16, 16, 1], 0x9E37_79B9_7F4A_7C15);
    let epochs = 600usize;
    let lr_max = 0.03f32;
    let lr_min = 0.001f32;
    let inv_batch = 1.0 / data.len() as f32;

    for e in 0..epochs {
        let p = e as f32 / epochs as f32;
        let lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + (core::f32::consts::PI * p).cos());
        let mut loss = 0.0f32;
        for (x, y) in &data {
            loss += net.backward(x, y);
        }
        net.adamw(lr, inv_batch, 1e-4);
        if e % 150 == 0 || e == epochs - 1 {
            println!("epoch={e} loss={:.6}", loss * inv_batch);
        }
    }

    for (x, y) in &data {
        let out = net.forward(x)[0];
        println!("[{}, {}] -> {:.6} (target {})", x[0], x[1], out, y[0]);
    }
}
