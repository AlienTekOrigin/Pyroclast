//! `pyroclast probe`: measures the hardware facts the engine's design depends on.
use crate::hip::*;
use std::sync::atomic::{AtomicU32, Ordering::*};
use std::time::Instant;

static CODE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/probe.co"));

/// kernel, threads, tokens per group, rows per group, columns, rows
static GEMMS: &[(&str, u32, usize, usize, i32, i32)] = &[("p_gemm", 128, 128, 128, 3072, 18432), ("p_gemm", 128, 128, 128, 4096, 3072)];

pub fn run() -> Result<(), String> {
    init()?;
    let m = Module::load(CODE)?;
    let s = Stream::new();
    let (free, total) = mem_info();
    println!("GPU            {} | {:.1} of {:.1} GiB free by HIP's count", device_name(), gib(free), gib(total));
    let ev = Event::new();

    // --- WMMA operand layout. Claim: A lane l, component k = A[l % 16][k] (both halves hold a copy), B the same with
    // B's columns as rows, C lane l, component i = C[2 * i + l / 16][l % 16]. Checked with one-hot inputs. ---
    let wm = m.get("p_wmma");
    let (ha, hb) = (host_alloc(1024, true) as *mut u16, host_alloc(1024, true) as *mut u16);
    let hc = host_alloc(1024, true) as *mut f32;
    let mut ok = true;
    for (r, k, c) in [(0, 0, 0), (3, 5, 9), (15, 12, 2), (7, 15, 15), (10, 8, 7), (1, 9, 8)] {
        unsafe {
            std::ptr::write_bytes(ha, 0, 512);
            std::ptr::write_bytes(hb, 0, 512);
            for half in 0..2 {
                *ha.add((half * 16 + r) * 16 + k) = 0x3C00;
                *hb.add((half * 16 + c) * 16 + k) = 0x3C00;
            }
        }
        s.launch(wm, (1, 1), 32, &(ha as Ptr, hb as Ptr, hc as Ptr));
        s.sync();
        let o = unsafe { std::slice::from_raw_parts(hc, 256) };
        let hit: Vec<(usize, usize, f32)> = (0..256).filter(|&i| o[i] != 0.0).map(|i| (i / 8, i % 8, o[i])).collect();
        let want = (c + 16 * (r % 2), r / 2, 1.0);
        if hit != vec![want] {
            ok = false;
            println!("WMMA           A[{r}][{k}] * B[{c}][{k}] lands at (lane, comp, value) {hit:?}, expected {want:?}");
        }
    }
    println!("WMMA layout    {}", if ok { "as assumed" } else { "NOT as assumed" });
    // --- one big allocation ---
    for g in [17usize, 16, 15, 12, 8, 4] {
        if let Ok(p) = try_malloc(g << 30) {
            s.zero(p + ((g as u64) << 30) - 4096, 4096);
            s.sync();
            println!("largest block  {g} GiB in one allocation");
            free_(p);
            break;
        }
    }

    // --- launch and submission cost ---
    let buf = malloc(1 << 20);
    let touch = m.get("p_touch");
    for _ in 0..3 { s.launch(touch, (1, 1), 64, &(buf, 1u32)); }
    s.sync();
    let t = Instant::now();
    for i in 0..1000u32 { s.launch(touch, (1, 1), 64, &(buf, i)); }
    let enq = t.elapsed();
    s.record(ev);
    s.sync();
    println!("1000 launches  {:.2} us each to queue, {:.2} us each end to end", us(enq) / 1000.0, us(t.elapsed()) / 1000.0);

    // --- GPU -> CPU -> GPU round trip inside one pre-queued command stream ---
    let fl = host_alloc(4096, true);
    let (a, b) = unsafe { (&*(fl as *const AtomicU32), &*(fl.add(1024) as *const AtomicU32)) };
    let ping = m.get("p_ping");
    const N: u32 = 500;
    for q in 1..=N { s.launch(ping, (1, 1), 64, &(fl as Ptr, fl as Ptr + 1024, q)); }
    s.record(ev);
    let t0 = Instant::now();
    let mut first = None;
    for q in 1..=N {
        while (a.load(Acquire).wrapping_sub(q) as i32) < 0 {
            std::hint::spin_loop();
            if t0.elapsed().as_secs() > 5 { return Err(format!("the GPU never signalled ping {q}")); }
        }
        if first.is_none() { first = Some(Instant::now()); }
        b.store(q, Release);
    }
    s.sync();
    println!("mailbox trip   {:.2} us for GPU -> CPU -> GPU plus the next launch, {N} in one submission", us(first.unwrap().elapsed()) / N as f64);

    // --- Q8 GEMV bandwidth over 2.5 GB of distinct weights (bigger than any cache) ---
    let (rows, k, mats) = (18432u32, 3072u32, 42u64);
    let (wb, sb) = (rows as u64 * k as u64, rows as u64 * k as u64 / 16);
    let w = malloc(((wb + sb) * mats) as usize);
    s.zero(w, ((wb + sb) * mats) as usize);
    let x = malloc(1 << 20);
    let y = malloc(16 << 20);
    s.zero(x, 1 << 20);
    s.sync();
    for (name, rw) in [("p_gemv_rw4", 4), ("p_gemv_rw8", 8), ("p_gemv_rw16", 16)] {
        let f = m.get(name);
        let mut best = f64::MAX;
        for _ in 0..4 {
            let t = Instant::now();
            for i in 0..mats {
                let p = w + i * (wb + sb);
                #[repr(C)] #[derive(Clone, Copy)] struct A(Ptr, Ptr, Ptr, Ptr, i32);
                s.launch(f, (rows / rw, 1), 32, &A(p, p + wb, x, y, k as i32));
            }
            s.record(ev);
            s.sync();
            best = best.min(t.elapsed().as_secs_f64());
        }
        println!("Q8 GEMV        {:.0} GB/s with {rw} rows per wave", ((wb + sb) * mats) as f64 / best / 1e9);
    }

    // --- the engine's decode kernels on the same memory: (kernel, threads, columns, rows per group, bytes per 32 weights) ---
    let em = Module::load(include_bytes!(concat!(env!("OUT_DIR"), "/engine.co")))?;
    let all = ((wb + sb) * mats) as usize;
    for (name, th, k, per, bb) in [("d_gemv_768_t1", 96, 768, 16, 34), ("d_gemv_768_t4", 96, 768, 16, 34), ("d_gemv_1536_t1", 96, 1536, 8, 34), ("d_gemv_1536_t4", 96, 1536, 8, 34),
                                   ("d_gemv_3072_t1", 96, 3072, 4, 34), ("d_gemv_3072_t4", 96, 3072, 4, 34), ("d_gemv_4096_t1", 128, 4096, 4, 34), ("d_gemv_4096_t4", 128, 4096, 4, 34),
                                   ("d_gemv_12288_t1", 384, 12288, 4, 34), ("d_gemv_12288_t4", 384, 12288, 4, 34), ("x_mx1", 32, 768, 64, 17), ("x_mx2", 32, 4096, 4, 17)] {
        let f = em.get(name);
        let n = (32 << 20) / k; // 32M weights per launch
        let one = n * k / 32 * bb;
        let count = all / one;
        let mut best = f64::MAX;
        for _ in 0..4 {
            let t = Instant::now();
            for i in 0..count {
                let p = w + (i * one) as Ptr;
                #[repr(C)] #[derive(Clone, Copy)] struct A(Ptr, Ptr, Ptr, Ptr, i32);
                s.launch(f, ((n / per) as u32, 1), th, &A(p, p + (n * k / 32 * (bb / 17 * 16)) as Ptr, x, y, n as i32));
            }
            s.record(ev);
            s.sync();
            best = best.min(t.elapsed().as_secs_f64());
        }
        println!("{name:14} {:.0} GB/s", (one * count) as f64 / best / 1e9);
    }

    // --- matrix-matrix products: 2048 tokens, weights 18432 x 3072 ---
    let xs = malloc(2048 * 12288 * 2);
    let ys = malloc(2048 * 18432 * 2);
    s.zero(xs, 2048 * 12288 * 2);
    for (name, th, t_per, n_per, k, n) in GEMMS {
        let f = em.get(name);
        let mut best = f64::MAX;
        for _ in 0..4 {
            s.sync();
            let t = Instant::now();
            #[repr(C)] #[derive(Clone, Copy)] struct A(Ptr, Ptr, Ptr, Ptr, i32, i32, i32);
            s.launch(f, ((2048 / t_per) as u32, (*n as usize).div_ceil(*n_per) as u32), *th, &A(w, w + (n * k) as Ptr, xs, ys, 2048, *k, *n));
            s.record(ev);
            s.sync();
            best = best.min(t.elapsed().as_secs_f64());
        }
        println!("{name:20} K {k:5} N {n:5}  {:.1} T mult-adds/s", 2048.0 * *k as f64 * *n as f64 / best / 1e12);
    }

    // --- PCIe ---
    let hp = host_alloc(256 << 20, false);
    let dp = malloc(256 << 20);
    s.copy_h2d(dp, hp, 256 << 20); s.sync();
    let t = Instant::now();
    for _ in 0..8 { s.copy_h2d(dp, hp, 256 << 20); }
    s.sync();
    println!("PCIe to GPU    {:.1} GB/s", 8.0 * (256u64 << 20) as f64 / t.elapsed().as_secs_f64() / 1e9);
    Ok(())
}

fn free_(p: Ptr) { crate::hip::free(p) }
fn gib(n: usize) -> f64 { n as f64 / (1u64 << 30) as f64 }
fn us(d: std::time::Duration) -> f64 { d.as_secs_f64() * 1e6 }
