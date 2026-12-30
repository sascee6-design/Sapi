use std::time::Instant;

const DIM: usize = 256;
const HID: usize = 64;
const OUT: usize = 12;

const REPLIES: [&str; OUT] = [
    "Hello. Sapi v2 is online and ready for your English prompt.",
    "I am Sapi v2, a dense zero-dependency neural network written in pure Rust.",
    "I run a flat 256-64-12 encoder with FNV-1a bigram features, 8-way FMA dot products, softmax, and AdamW.",
    "Zero external crates, zero heap allocations in the hot path, compiled with LLVM for generic x86-64.",
    "Forward inference executes in a few microseconds using L1-resident contiguous f32 buffers.",
    "Rust gives deterministic memory layout, zero GC pauses, and direct LLVM auto-vectorization.",
    "Backpropagation updates every weight directly using cross-entropy loss, label smoothing, and cosine LR.",
    "Use cargo or rustc -O with -C target-cpu=generic and rust-lld for a static musl binary.",
    "Benchmarks show sub-millisecond evaluation and low cross-entropy loss after training.",
    "I can classify intent, respond in English, and score confidence for any custom CLI prompt.",
    "Pass any English sentence as arguments to this binary to evaluate it instantly.",
    "Goodbye. Shutting down cleanly.",
];

const SAMPLES: [(&str, usize); 36] = [
    ("hello", 0),
    ("hi there", 0),
    ("hey sapi", 0),
    ("who are you", 1),
    ("what is your name", 1),
    ("introduce yourself", 1),
    ("how do you work", 2),
    ("describe your architecture", 2),
    ("what neural network are you", 2),
    ("what dependencies do you use", 3),
    ("are you pure rust", 3),
    ("any external crates", 3),
    ("how fast are you", 4),
    ("what is your speed", 4),
    ("inference latency", 4),
    ("why rust", 5),
    ("benefits of rust", 5),
    ("why not python", 5),
    ("how do you train", 6),
    ("what optimizer do you use", 6),
    ("explain backpropagation", 6),
    ("how to build you", 7),
    ("compile command", 7),
    ("musl static binary", 7),
    ("show benchmark", 8),
    ("what is the loss", 8),
    ("evaluate performance", 8),
    ("what can you do", 9),
    ("help me", 9),
    ("list your capabilities", 9),
    ("how to test a prompt", 10),
    ("custom input", 10),
    ("run evaluation", 10),
    ("bye", 11),
    ("goodbye", 11),
    ("see you later", 11),
];

#[repr(C, align(64))]
struct Net {
    w1: [f32; HID * DIM],
    b1: [f32; HID],
    w2: [f32; OUT * HID],
    b2: [f32; OUT],
    g1: [f32; HID * DIM],
    gb1: [f32; HID],
    g2: [f32; OUT * HID],
    gb2: [f32; OUT],
    m1: [f32; HID * DIM],
    v1: [f32; HID * DIM],
    mb1: [f32; HID],
    vb1: [f32; HID],
    m2: [f32; OUT * HID],
    v2: [f32; OUT * HID],
    mb2: [f32; OUT],
    vb2: [f32; OUT],
    x: [f32; DIM],
    h: [f32; HID],
    dh: [f32; HID],
    p: [f32; OUT],
    step: i32,
}

#[inline(always)]
fn rng_next(s: &mut u64) -> f32 {
    let mut x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    ((x >> 40) as f32) * (1.0 / 8388608.0) - 1.0
}

#[inline(always)]
fn fast_tanh(x: f32) -> f32 {
    let c = x.clamp(-3.0, 3.0);
    let c2 = c * c;
    c * c2.mul_add(1.0, 27.0) / c2.mul_add(9.0, 27.0)
}

#[inline(always)]
fn fnv(bytes: &[u8]) -> u32 {
    let mut h = 0x811c_9dc5u32;
    let mut i = 0usize;
    while i < bytes.len() {
        h ^= (bytes[i] | 32) as u32;
        h = h.wrapping_mul(0x0100_0193);
        i += 1;
    }
    h
}

#[inline(always)]
fn dot8(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut s4 = 0.0f32;
    let mut s5 = 0.0f32;
    let mut s6 = 0.0f32;
    let mut s7 = 0.0f32;
    let mut i = 0usize;
    while i + 8 <= n {
        s0 = a[i].mul_add(b[i], s0);
        s1 = a[i + 1].mul_add(b[i + 1], s1);
        s2 = a[i + 2].mul_add(b[i + 2], s2);
        s3 = a[i + 3].mul_add(b[i + 3], s3);
        s4 = a[i + 4].mul_add(b[i + 4], s4);
        s5 = a[i + 5].mul_add(b[i + 5], s5);
        s6 = a[i + 6].mul_add(b[i + 6], s6);
        s7 = a[i + 7].mul_add(b[i + 7], s7);
        i += 8;
    }
    let mut s = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
    while i < n {
        s = a[i].mul_add(b[i], s);
        i += 1;
    }
    s
}

#[inline(always)]
fn encode(text: &str, out: &mut [f32; DIM]) {
    let mut i = 0usize;
    while i < DIM {
        out[i] = 0.0;
        i += 1;
    }
    let b = text.as_bytes();
    let mut prev = 0u32;
    let mut has_prev = false;
    let mut pos = 0usize;
    while pos < b.len() {
        while pos < b.len() && !b[pos].is_ascii_alphanumeric() {
            pos += 1;
        }
        let start = pos;
        while pos < b.len() && b[pos].is_ascii_alphanumeric() {
            pos += 1;
        }
        if start < pos {
            let tok = &b[start..pos];
            let h = fnv(tok);
            out[(h as usize) & (DIM - 1)] += 1.0;
            if tok.len() >= 3 {
                let p = fnv(&tok[..3]).wrapping_mul(0x9e37_79b1);
                out[(p as usize) & (DIM - 1)] += 0.5;
            }
            if has_prev {
                let bg = prev.wrapping_mul(31).wrapping_add(h);
                out[(bg as usize) & (DIM - 1)] += 1.25;
            }
            prev = h;
            has_prev = true;
        }
    }
    let norm = dot8(out, out);
    if norm > 0.0 {
        let inv = 1.0 / norm.sqrt();
        let mut k = 0usize;
        while k < DIM {
            out[k] *= inv;
            k += 1;
        }
    }
}

impl Net {
    fn new(seed: u64) -> Box<Self> {
        let mut net = Box::new(Self {
            w1: [0.0; HID * DIM],
            b1: [0.0; HID],
            w2: [0.0; OUT * HID],
            b2: [0.0; OUT],
            g1: [0.0; HID * DIM],
            gb1: [0.0; HID],
            g2: [0.0; OUT * HID],
            gb2: [0.0; OUT],
            m1: [0.0; HID * DIM],
            v1: [0.0; HID * DIM],
            mb1: [0.0; HID],
            vb1: [0.0; HID],
            m2: [0.0; OUT * HID],
            v2: [0.0; OUT * HID],
            mb2: [0.0; OUT],
            vb2: [0.0; OUT],
            x: [0.0; DIM],
            h: [0.0; HID],
            dh: [0.0; HID],
            p: [0.0; OUT],
            step: 0,
        });
        let mut s = seed;
        let s1 = (6.0 / (DIM + HID) as f32).sqrt();
        let s2 = (6.0 / (HID + OUT) as f32).sqrt();
        let mut i = 0usize;
        while i < HID * DIM {
            net.w1[i] = rng_next(&mut s) * s1;
            i += 1;
        }
        let mut j = 0usize;
        while j < OUT * HID {
            net.w2[j] = rng_next(&mut s) * s2;
            j += 1;
        }
        net
    }

    #[inline(always)]
    fn forward(&mut self, text: &str) -> (usize, f32) {
        encode(text, &mut self.x);
        let mut j = 0usize;
        while j < HID {
            let off = j * DIM;
            let z = self.b1[j] + dot8(&self.w1[off..off + DIM], &self.x);
            self.h[j] = fast_tanh(z);
            j += 1;
        }
        let mut max_z = f32::NEG_INFINITY;
        let mut k = 0usize;
        while k < OUT {
            let off = k * HID;
            let z = self.b2[k] + dot8(&self.w2[off..off + HID], &self.h);
            self.p[k] = z;
            max_z = max_z.max(z);
            k += 1;
        }
        let mut sum = 0.0f32;
        k = 0;
        while k < OUT {
            let e = (self.p[k] - max_z).exp();
            self.p[k] = e;
            sum += e;
            k += 1;
        }
        let inv = 1.0 / sum;
        let mut best_i = 0usize;
        let mut best_p = 0.0f32;
        k = 0;
        while k < OUT {
            let v = self.p[k] * inv;
            self.p[k] = v;
            if v > best_p {
                best_p = v;
                best_i = k;
            }
            k += 1;
        }
        (best_i, best_p)
    }

    #[inline(always)]
    fn backward(&mut self, text: &str, label: usize) -> f32 {
        self.forward(text);
        let smooth = 0.05f32;
        let off_t = smooth / OUT as f32;
        let on_t = (1.0 - smooth) + off_t;
        let loss = -self.p[label].max(1e-7).ln();

        let mut i = 0usize;
        while i < HID {
            self.dh[i] = 0.0;
            i += 1;
        }
        let mut k = 0usize;
        while k < OUT {
            let target = if k == label { on_t } else { off_t };
            let d = self.p[k] - target;
            self.gb2[k] += d;
            let row = k * HID;
            i = 0;
            while i < HID {
                self.g2[row + i] = d.mul_add(self.h[i], self.g2[row + i]);
                self.dh[i] = self.w2[row + i].mul_add(d, self.dh[i]);
                i += 1;
            }
            k += 1;
        }
        let mut j = 0usize;
        while j < HID {
            let a = self.h[j];
            let d = self.dh[j] * (1.0 - a * a);
            self.gb1[j] += d;
            let row = j * DIM;
            i = 0;
            while i < DIM {
                self.g1[row + i] = d.mul_add(self.x[i], self.g1[row + i]);
                i += 1;
            }
            j += 1;
        }
        loss
    }

    #[inline(always)]
    fn adamw_slice(p: &mut [f32], g: &mut [f32], m: &mut [f32], v: &mut [f32], lr: f32, inv_n: f32, bc1: f32, bc2: f32, decay: f32) {
        let mut i = 0usize;
        while i < p.len() {
            let gi = g[i] * inv_n;
            let mi = (0.9f32).mul_add(m[i], 0.1 * gi);
            let vi = (0.999f32).mul_add(v[i], 0.001 * gi * gi);
            m[i] = mi;
            v[i] = vi;
            p[i] = p[i] * decay - lr * (mi * bc1) / ((vi * bc2).sqrt() + 1e-8);
            g[i] = 0.0;
            i += 1;
        }
    }

    fn adamw(&mut self, lr: f32, inv_n: f32) {
        self.step += 1;
        let bc1 = 1.0 / (1.0 - 0.9f32.powi(self.step));
        let bc2 = 1.0 / (1.0 - 0.999f32.powi(self.step));
        let decay = 1.0 - lr * 1e-4;
        Self::adamw_slice(&mut self.w1, &mut self.g1, &mut self.m1, &mut self.v1, lr, inv_n, bc1, bc2, decay);
        Self::adamw_slice(&mut self.b1, &mut self.gb1, &mut self.mb1, &mut self.vb1, lr, inv_n, bc1, bc2, 1.0);
        Self::adamw_slice(&mut self.w2, &mut self.g2, &mut self.m2, &mut self.v2, lr, inv_n, bc1, bc2, decay);
        Self::adamw_slice(&mut self.b2, &mut self.gb2, &mut self.mb2, &mut self.vb2, lr, inv_n, bc1, bc2, 1.0);
    }
}

fn main() {
    let mut net = Net::new(0x9E37_79B9_7F4A_7C15);
    let epochs = 120usize;
    let inv_n = 1.0 / SAMPLES.len() as f32;
    let lr_max = 0.04f32;
    let lr_min = 0.002f32;

    let t0 = Instant::now();
    let mut last_loss = 0.0f32;
    let mut e = 0usize;
    while e < epochs {
        let p = e as f32 / epochs as f32;
        let lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + (core::f32::consts::PI * p).cos());
        let mut loss = 0.0f32;
        let mut i = 0usize;
        while i < SAMPLES.len() {
            let (txt, lbl) = SAMPLES[i];
            loss += net.backward(txt, lbl);
            i += 1;
        }
        net.adamw(lr, inv_n);
        last_loss = loss * inv_n;
        if e % 30 == 0 || e + 1 == epochs {
            println!("epoch={e} loss={last_loss:.6}");
        }
        e += 1;
    }
    let train_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let custom = std::env::args().skip(1).collect::<Vec<String>>().join(" ");
    let eval_prompt = if custom.is_empty() {
        "Explain what neural network architecture you use and how fast you run"
    } else {
        custom.as_str()
    };

    let t1 = Instant::now();
    let mut acc = 0usize;
    let mut it = 0usize;
    while it < 1000 {
        let (idx, _) = net.forward(eval_prompt);
        acc += idx;
        it += 1;
    }
    let latency_us = t1.elapsed().as_secs_f64() * 1000.0;
    let (cls, conf) = net.forward(eval_prompt);
    std::hint::black_box(acc);

    println!("train_ms={train_ms:.2} final_loss={last_loss:.6} latency_us={latency_us:.2}");
    println!("prompt=\"{eval_prompt}\"");
    println!("class={cls} conf={:.2}%", conf * 100.0);
    println!("reply=\"{}\"", REPLIES[cls]);

    let probes = [
        "hello sapi",
        "are there any external crates in rust",
        "what optimizer trains your weights",
        "see you later",
    ];
    let mut q = 0usize;
    while q < probes.len() {
        let (idx, c) = net.forward(probes[q]);
        println!("probe=\"{}\" class={idx} conf={:.1}% reply=\"{}\"", probes[q], c * 100.0, REPLIES[idx]);
        q += 1;
    }
}
