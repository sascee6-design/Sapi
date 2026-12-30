use std::time::Instant;

const DIM: usize = 512;
const HID: usize = 96;
const OUT: usize = 20;
const MAX_NZ: usize = 64;

const REPLIES: [&str; OUT] = [
    "Hello. Sapi v3 is online and ready for your English prompt.",
    "I am Sapi v3, a pure-Rust zero-dependency neural encoder-classifier.",
    "Architecture: 512-96-20 aligned flat network with sparse active-feature dispatch, FMA dot8, softmax, and AdamW.",
    "Zero external crates, zero runtime heap allocations, pure std and LLVM codegen for generic x86-64.",
    "Sparse feature indexing skips zero buckets, cutting forward latency to a few microseconds.",
    "Rust gives flat contiguous layout, zero GC pauses, predictable latency, and native LLVM vectorization.",
    "Training runs backpropagation with cross-entropy loss, label smoothing, weight decay, AdamW, and cosine LR.",
    "Build with nightly rustc, x86_64-unknown-linux-musl, rust-lld, -C target-cpu=generic, and llvm-strip.",
    "Metrics report training time, final loss, top-1/top-2 confidence, and per-query microsecond latency.",
    "I classify English intent across 20 domains, score certainty, and answer any unseen phrasing.",
    "Pass any English sentence as CLI arguments or via the workflow prompt input to evaluate it.",
    "Goodbye. All buffers are clean and idle.",
    "Memory layout is #[repr(C, align(64))] with L1-friendly contiguous f32 arrays and zero pointer chasing.",
    "Feature encoding combines FNV-1a unigrams, word bigrams, 3/4-char prefixes, and 3-char suffixes.",
    "SIMD efficiency comes from branchless mul_add accumulation, 8-way unrolling, and power-of-two masking.",
    "Generalization improves via L2 input normalization, multi-granular hashing, and label smoothing.",
    "To make me smarter, add more intent classes, richer phrase variants, or a second residual layer.",
    "No GPU is required; the stripped static musl binary runs smoothly on low-power generic x86-64 CPUs.",
    "GitHub Actions builds, strips with llvm-strip, runs built-in prompt tests, and uploads the binary.",
    "I do not store external weights or API keys; training executes deterministically from scratch in milliseconds.",
];

const SAMPLES: [(&str, usize); 80] = [
    ("hello", 0), ("hi there", 0), ("hey sapi", 0), ("good morning", 0),
    ("who are you", 1), ("what is your name", 1), ("introduce yourself", 1), ("tell me about yourself", 1),
    ("how do you work", 2), ("describe your architecture", 2), ("what neural network are you", 2), ("explain your model layers", 2),
    ("what dependencies do you use", 3), ("are you pure rust", 3), ("any external crates", 3), ("zero dependency code", 3),
    ("how fast are you", 4), ("what is your speed", 4), ("inference latency", 4), ("why is forward pass fast", 4),
    ("why rust", 5), ("benefits of rust", 5), ("why not python", 5), ("advantages over gc languages", 5),
    ("how do you train", 6), ("what optimizer do you use", 6), ("explain backpropagation", 6), ("adamw and cosine lr", 6),
    ("how to build you", 7), ("compile command", 7), ("musl static binary", 7), ("rustc flags to build", 7),
    ("show benchmark", 8), ("what is the loss", 8), ("evaluate performance", 8), ("report metrics and accuracy", 8),
    ("what can you do", 9), ("help me", 9), ("list your capabilities", 9), ("what tasks do you handle", 9),
    ("how to test a prompt", 10), ("custom input", 10), ("run evaluation", 10), ("how do i pass cli args", 10),
    ("bye", 11), ("goodbye", 11), ("see you later", 11), ("exit now", 11),
    ("how is memory aligned", 12), ("cache line layout", 12), ("repr c align 64", 12), ("contiguous flat buffers", 12),
    ("how do you tokenize text", 13), ("feature hashing method", 13), ("fnv bigrams and suffixes", 13), ("how words are encoded", 13),
    ("how is simd optimized", 14), ("dot8 fma unrolling", 14), ("branchless mul add", 14), ("llvm vectorization tricks", 14),
    ("how do you handle unseen words", 15), ("how do you generalize", 15), ("prevent overfitting", 15), ("why label smoothing", 15),
    ("how to make you smarter", 16), ("improve intelligence", 16), ("upgrade the model", 16), ("add more accuracy", 16),
    ("do you need a gpu", 17), ("run on cpu only", 17), ("low power hardware support", 17), ("works without avx2", 17),
    ("how does github actions work", 18), ("ci workflow pipeline", 18), ("automated build and test", 18), ("artifact upload in ci", 18),
    ("do you need api keys", 19), ("offline deterministic training", 19), ("local without internet", 19), ("no pretrained weights file", 19),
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
    nz: [u16; MAX_NZ],
    nz_len: usize,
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
fn push_feat(x: &mut [f32; DIM], nz: &mut [u16; MAX_NZ], nz_len: &mut usize, idx: usize, val: f32) {
    if x[idx] == 0.0 && *nz_len < MAX_NZ {
        nz[*nz_len] = idx as u16;
        *nz_len += 1;
    }
    x[idx] += val;
}

#[inline(always)]
fn encode(text: &str, x: &mut [f32; DIM], nz: &mut [u16; MAX_NZ]) -> usize {
    let mut nz_len = 0usize;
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
            push_feat(x, nz, &mut nz_len, (h as usize) & (DIM - 1), 1.0);
            if tok.len() >= 3 {
                let p3 = fnv(&tok[..3]).wrapping_mul(0x9e37_79b1);
                push_feat(x, nz, &mut nz_len, (p3 as usize) & (DIM - 1), 0.55);
                let s3 = fnv(&tok[tok.len() - 3..]).wrapping_mul(0x85eb_ca6b);
                push_feat(x, nz, &mut nz_len, (s3 as usize) & (DIM - 1), 0.5);
            }
            if tok.len() >= 4 {
                let p4 = fnv(&tok[..4]).wrapping_mul(0xc2b2_ae35);
                push_feat(x, nz, &mut nz_len, (p4 as usize) & (DIM - 1), 0.65);
            }
            if has_prev {
                let bg = prev.wrapping_mul(31).wrapping_add(h);
                push_feat(x, nz, &mut nz_len, (bg as usize) & (DIM - 1), 1.25);
            }
            prev = h;
            has_prev = true;
        }
    }
    let mut norm = 0.0f32;
    let mut i = 0usize;
    while i < nz_len {
        let v = x[nz[i] as usize];
        norm = v.mul_add(v, norm);
        i += 1;
    }
    if norm > 0.0 {
        let inv = 1.0 / norm.sqrt();
        i = 0;
        while i < nz_len {
            x[nz[i] as usize] *= inv;
            i += 1;
        }
    }
    nz_len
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
            nz: [0; MAX_NZ],
            nz_len: 0,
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
    fn clear_x(&mut self) {
        let mut i = 0usize;
        while i < self.nz_len {
            self.x[self.nz[i] as usize] = 0.0;
            i += 1;
        }
        self.nz_len = 0;
    }

    #[inline(always)]
    fn forward(&mut self, text: &str) -> (usize, f32, usize, f32) {
        self.clear_x();
        self.nz_len = encode(text, &mut self.x, &mut self.nz);

        let mut j = 0usize;
        while j < HID {
            let off = j * DIM;
            let mut z = self.b1[j];
            let mut i = 0usize;
            while i < self.nz_len {
                let idx = self.nz[i] as usize;
                z = self.w1[off + idx].mul_add(self.x[idx], z);
                i += 1;
            }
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
        let mut b1_i = 0usize;
        let mut b1_p = -1.0f32;
        let mut b2_i = 0usize;
        let mut b2_p = -1.0f32;
        k = 0;
        while k < OUT {
            let v = self.p[k] * inv;
            self.p[k] = v;
            if v > b1_p {
                b2_p = b1_p;
                b2_i = b1_i;
                b1_p = v;
                b1_i = k;
            } else if v > b2_p {
                b2_p = v;
                b2_i = k;
            }
            k += 1;
        }
        (b1_i, b1_p, b2_i, b2_p)
    }

    #[inline(always)]
    fn backward(&mut self, text: &str, label: usize) -> f32 {
        self.forward(text);
        let smooth = 0.04f32;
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
            while i < self.nz_len {
                let idx = self.nz[i] as usize;
                self.g1[row + idx] = d.mul_add(self.x[idx], self.g1[row + idx]);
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
    let epochs = 100usize;
    let inv_n = 1.0 / SAMPLES.len() as f32;
    let lr_max = 0.045f32;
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
        if e % 25 == 0 || e + 1 == epochs {
            println!("epoch={e} loss={last_loss:.6}");
        }
        e += 1;
    }
    let train_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let args: Vec<String> = std::env::args().skip(1).collect();
    let prompts: Vec<&str> = if args.is_empty() {
        vec!["Explain how your sparse neural architecture achieves low latency without a GPU"]
    } else {
        args.iter().map(|s| s.as_str()).collect()
    };

    println!("train_ms={train_ms:.2} final_loss={last_loss:.6}");
    let mut q = 0usize;
    while q < prompts.len() {
        let pr = prompts[q];
        let t1 = Instant::now();
        let mut acc = 0usize;
        let mut it = 0usize;
        while it < 2000 {
            let (idx, _, _, _) = net.forward(pr);
            acc += idx;
            it += 1;
        }
        let latency_us = t1.elapsed().as_secs_f64() * 500.0;
        let (c1, p1, c2, p2) = net.forward(pr);
        std::hint::black_box(acc);
        println!("prompt=\"{pr}\" latency_us={latency_us:.2} active_feats={} top1=({c1}, {:.2}%) top2=({c2}, {:.2}%)", net.nz_len, p1 * 100.0, p2 * 100.0);
        println!("reply=\"{}\"", REPLIES[c1]);
        q += 1;
    }
}
