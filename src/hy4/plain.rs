// What Hy4.1 flash computes, in f64 and as plainly as possible: the measure for the kernels. Nothing here is fast, and
// nothing here is used to answer anybody.
#![allow(dead_code)]
use super::model::{EXPERT_SCALE, HC, HC_EPS, HC_MAG, INDEXER_KEY, KPOOL, KVR, NORM_CLAMP, NORM_EPS, ROT, VAL_MLA};

pub fn dot(a: &[f64], b: &[f64]) -> f64 { a.iter().zip(b).map(|(a, b)| a * b).sum() }
pub fn sigmoid(x: f64) -> f64 { 1.0 / (1.0 + (-x).exp()) }
pub fn silu(x: f64) -> f64 { x * sigmoid(x) }
/// 1 / root mean square.
pub fn rrms(x: &[f64], eps: f64) -> f64 { 1.0 / (dot(x, x) / x.len() as f64 + eps).sqrt() }
pub fn rms(x: &[f64], eps: f64) -> Vec<f64> { let r = rrms(x, eps); x.iter().map(|x| x * r).collect() }
pub fn norm(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> { let r = rrms(x, eps); x.iter().zip(w).map(|(x, w)| x * r * w).collect() }
/// Rows of `w` times x.
pub fn mul(w: &[f64], x: &[f64]) -> Vec<f64> { w.chunks_exact(x.len()).map(|r| dot(r, x)).collect() }

// ---------------------------------------------------------------- hyper-connections (identity comb)
#[derive(Clone, Debug)]
pub struct Mix { pub pre: [f64; HC], pub post: [f64; HC], pub cur: Vec<f64> }

/// How a half layer takes from the streams. `fn_w`: 8 rows of HC*H numbers (4 pre mixes then 4 post mixes);
/// `scale`: 2 numbers; `base`: 8 numbers.
pub fn hc_pre(h: &[f64], fn_w: &[f64], scale: &[f64], base: &[f64]) -> Mix {
    let r = rrms(h, NORM_EPS);
    let normed: Vec<f64> = h.iter().map(|x| x * r).collect();
    let m = mul(fn_w, &normed);
    let pre: [f64; HC] = std::array::from_fn(|i| sigmoid(m[i] * scale[0] + base[i]) + HC_EPS);
    let post: [f64; HC] = std::array::from_fn(|i| sigmoid(m[HC + i] * scale[1] + base[HC + i]) * HC_MAG + HC_EPS);
    let hlen = h.len() / HC;
    let cur = (0..hlen).map(|i| (0..HC).map(|j| h[j * hlen + i] * pre[j]).sum()).collect();
    Mix { pre, post, cur }
}

/// The streams after a half layer whose result is `cur`. The comb is the identity: stream j keeps its own residual.
pub fn hc_post(residual: &[f64], cur: &[f64], post: &[f64; HC]) -> Vec<f64> {
    let hlen = cur.len();
    let mut out = vec![0.0; residual.len()];
    for j in 0..HC { for i in 0..hlen { out[j * hlen + i] = residual[j * hlen + i] + cur[i] * post[j]; } }
    out
}

/// The output head mixes the four streams with four values and reduces them to one.
pub fn hc_head(h: &[f64], fn_w: &[f64], scale: &[f64], base: &[f64]) -> Vec<f64> {
    let r = rrms(h, NORM_EPS);
    let normed: Vec<f64> = h.iter().map(|x| x * r).collect();
    let m = mul(fn_w, &normed);
    let pre: [f64; HC] = std::array::from_fn(|i| sigmoid(m[i] * scale[0] + base[i]) + HC_EPS);
    let hlen = h.len() / HC;
    (0..hlen).map(|i| (0..HC).map(|j| h[j * hlen + i] * pre[j]).sum()).collect()
}

// ---------------------------------------------------------------- Engram
/// Adds the Engram delta to the streams. Dimensions are inferred from the slices: `h = pre_gamma.len()`,
/// `cols = valid.len()`, `head = rows.len()/cols`, `hc = x.len()/h`.
#[allow(clippy::too_many_arguments)]
pub fn engram(x: &[f64], rows: &[f64], valid: &[f64], lookup_norm: &[f64], kv: &[f64], kv_b: &[f64], gate_w: &[f64], pre_gamma: &[f64], hc_scale: &[f64], eps: f64) -> Vec<f64> {
    let cols = valid.len();
    let head = if cols > 0 { rows.len() / cols } else { 0 };
    let h = pre_gamma.len();
    let hc = if h > 0 { x.len() / h } else { 0 };
    assert!(h > 0 && head > 0 && x.len() == hc * h && gate_w.len() == hc * h && hc_scale.len() == hc * h);
    assert_eq!(rows.len(), cols * head);
    assert_eq!(lookup_norm.len(), cols * head);
    assert_eq!(kv_b.len(), (hc + 1) * h);
    let mut r = vec![0.0; cols * head];
    for c in 0..cols {
        let nr = rms(&rows[c * head..(c + 1) * head], eps);
        for i in 0..head { r[c * head + i] = nr[i] * lookup_norm[c * head + i] * valid[c]; }
    }
    assert_eq!(kv.len(), (hc + 1) * h * r.len());
    let mut kv_out = mul(kv, &r);
    for (v, &b) in kv_out.iter_mut().zip(kv_b) { *v += b; }
    let value = &kv_out[hc * h..(hc + 1) * h];
    let mut gate = [0.0; HC];
    for j in 0..hc {
        let key = &kv_out[j * h..(j + 1) * h];
        let xn = rms(&x[j * h..(j + 1) * h], eps);
        let kn = rms(key, eps);
        let d = (0..h).map(|i| xn[i] * kn[i] * gate_w[j * h + i]).sum::<f64>() / (h as f64).sqrt();
        let sign = if d < 0.0 { -1.0 } else { 1.0 };
        gate[j] = sigmoid(sign * d.abs().max(1e-6).sqrt());
    }
    let signal: Vec<f64> = rms(value, eps).iter().zip(pre_gamma).map(|(v, g)| v * g).collect();
    let any = if valid.iter().sum::<f64>() > 0.0 { 1.0 } else { 0.0 };
    let mut out = x.to_vec();
    for j in 0..hc { for i in 0..h { out[j * h + i] = x[j * h + i] + any * signal[i] * (gate[j] + hc_scale[j * h + i]); } }
    out
}

// ---------------------------------------------------------------- positions
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Rope { Text(f64), M([f64; 3]) }

/// Consecutive pairs, the text-only layout.
pub fn rope_norm(v: &mut [f64], pos: f64, freq_base: f64) {
    let n = v.len();
    for i in 0..n / 2 {
        let theta = pos * freq_base.powf(-2.0 * i as f64 / n as f64);
        let (s, c) = theta.sin_cos();
        let (x0, x1) = (v[2 * i], v[2 * i + 1]);
        v[2 * i] = x0 * c - x1 * s;
        v[2 * i + 1] = x0 * s + x1 * c;
    }
}

/// Interleaved pairs -> NeoX halves, as hy_v4_flash_rope_to_neox does.
pub fn to_neox(v: &[f64]) -> Vec<f64> {
    let half = v.len() / 2;
    let mut out = vec![0.0; v.len()];
    for i in 0..half { out[i] = v[2 * i]; out[half + i] = v[2 * i + 1]; }
    out
}

/// M-RoPE with sections [12, 10, 10] over the 32 pairs of a 64-wide head. The result is in NeoX-halves order.
pub fn rope_imrope(v: &mut [f64], pos: [f64; 3], freq_base: f64) {
    assert_eq!(v.len(), ROT);
    let neox = to_neox(v);
    let pairs = v.len() / 2;
    let mut out = vec![0.0; v.len()];
    for i in 0..pairs {
        let sector = i % 32;
        let p = if sector % 3 == 1 && sector < 30 { pos[1] }
            else if sector % 3 == 2 && sector < 30 { pos[2] }
            else { pos[0] };
        let theta = p * freq_base.powf(-2.0 * i as f64 / v.len() as f64);
        let (s, c) = theta.sin_cos();
        let (x0, x1) = (neox[i], neox[i + pairs]);
        out[i] = x0 * c - x1 * s;
        out[i + pairs] = x0 * s + x1 * c;
    }
    v.copy_from_slice(&out);
}

fn rotate(v: &mut [f64], rope: Rope, freq_base: f64) {
    match rope { Rope::Text(p) => rope_norm(v, p, freq_base), Rope::M(p) => rope_imrope(v, p, freq_base) }
}

/// The indexer rotates only the trailing 64 numbers of each 128-wide head.
pub fn indexer_rope(v: &mut [f64], rope: Rope, freq_base: f64) {
    let at = v.len() - ROT;
    rotate(&mut v[at..], rope, freq_base);
}

// ---------------------------------------------------------------- MLA attention
pub fn mla_q(cur: &[f64], wq_a: &[f64], q_a_norm: &[f64], wq_b: &[f64], wk_b: &[f64], n_head: usize, rope: Rope, freq_base: f64) -> Vec<f64> {
    let qr = norm(&mul(wq_a, cur), q_a_norm, NORM_EPS);
    let q = mul(wq_b, &qr);
    let mut out = Vec::with_capacity(n_head * (KVR + ROT));
    for h in 0..n_head {
        let head = &q[h * (super::model::KEY_MLA)..(h + 1) * (super::model::KEY_MLA)];
        let nope = &head[..super::model::NOPE];
        let wb = &wk_b[h * KVR * super::model::NOPE..(h + 1) * KVR * super::model::NOPE];
        let abs = mul(wb, nope);
        let mut pe = head[super::model::NOPE..].to_vec();
        rotate(&mut pe, rope, freq_base);
        out.extend(abs);
        out.extend(pe);
    }
    out
}

/// The latent key and value of one token: Kcur = [kv_cmpr, k_pe], Vcur = kv_cmpr.
pub fn mla_kv(cur: &[f64], wkv_a_mqa: &[f64], kv_a_norm: &[f64], rope: Rope, freq_base: f64) -> (Vec<f64>, Vec<f64>) {
    let kvr = kv_a_norm.len();
    let kv_pe = mul(wkv_a_mqa, cur);
    assert_eq!(kv_pe.len(), kvr + ROT);
    let v = norm(&kv_pe[..kvr], kv_a_norm, NORM_EPS);
    let mut k_pe = kv_pe[kvr..].to_vec();
    rotate(&mut k_pe, rope, freq_base);
    let mut k = v.clone();
    k.extend(k_pe);
    (k, v)
}

/// Softmax with one sink logit per head, over keys of `key_len` and shared latent values of `vdim`.
pub fn mla_attend(q: &[f64], keys: &[Vec<f64>], values: &[Vec<f64>], sinks: &[f64], n_head: usize, kq_scale: f64) -> Vec<f64> {
    assert_eq!(keys.len(), values.len());
    let key_len = q.len() / n_head;
    let vdim = values.first().map_or(0, |v| v.len());
    let mut out = vec![0.0; n_head * vdim];
    for h in 0..n_head {
        let qh = &q[h * key_len..(h + 1) * key_len];
        let logits: Vec<f64> = keys.iter().map(|k| dot(qh, k) * kq_scale).collect();
        let top = logits.iter().copied().fold(sinks[h], f64::max);
        let z = (sinks[h] - top).exp() + logits.iter().map(|&l| (l - top).exp()).sum::<f64>();
        for j in 0..keys.len() {
            let w = (logits[j] - top).exp() / z;
            for i in 0..vdim { out[h * vdim + i] += w * values[j][i]; }
        }
    }
    out
}

/// wv_b per head, the sigmoid output gate, the output matrix and the post-attention RMSNorm.
pub fn mla_out(attn: &[f64], wv_b: &[f64], wo: &[f64], attn_gate: &[f64], cur: &[f64], post_attn_norm: &[f64]) -> Vec<f64> {
    let n_head = attn.len() / KVR;
    assert_eq!(attn.len() % KVR, 0);
    let mut cat = vec![0.0; n_head * VAL_MLA];
    for h in 0..n_head {
        let ah = &attn[h * KVR..(h + 1) * KVR];
        let wb = &wv_b[h * VAL_MLA * KVR..(h + 1) * VAL_MLA * KVR];
        let vh = mul(wb, ah);
        cat[h * VAL_MLA..(h + 1) * VAL_MLA].copy_from_slice(&vh);
    }
    let gl = mul(attn_gate, cur);
    assert_eq!(gl.len(), cat.len());
    let gated: Vec<f64> = cat.iter().zip(gl).map(|(a, g)| a * sigmoid(g)).collect();
    let out = mul(wo, &gated);
    norm(&out, post_attn_norm, NORM_EPS)
}

// ---------------------------------------------------------------- pooled indexer
pub fn indexer_key(cur: &[f64], indexer_attn_k: &[f64], k_norm: &[f64], comp_value: &[f64], comp_gate: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n_idx = k_norm.len();
    let ik = norm(&mul(indexer_attn_k, cur), k_norm, NORM_EPS);
    assert_eq!(ik.len(), n_idx);
    (mul(comp_value, &ik), mul(comp_gate, &ik))
}

pub fn indexer_query(qr: &[f64], indexer_attn_q_b: &[f64], n_head: usize, rope: Rope, freq_base: f64) -> Vec<f64> {
    let iq = mul(indexer_attn_q_b, qr);
    assert_eq!(iq.len(), n_head * INDEXER_KEY);
    let mut out = Vec::with_capacity(iq.len());
    for h in 0..n_head {
        let mut x = iq[h * INDEXER_KEY..(h + 1) * INDEXER_KEY].to_vec();
        indexer_rope(&mut x, rope, freq_base);
        out.extend(x);
    }
    out
}

pub fn indexer_weights(cur: &[f64], indexer_proj: &[f64]) -> Vec<f64> {
    let w = mul(indexer_proj, cur);
    let scale = 1.0 / ((INDEXER_KEY * w.len()) as f64).sqrt();
    w.iter().map(|x| x * scale).collect()
}

/// One pool: per-channel softmax over gate + APE, weighted sum of values, RMSNorm, rope at the first member's position.
pub fn indexer_pool(values: &[Vec<f64>], gates: &[Vec<f64>], ape: &[f64], comp_norm: &[f64], rope: Rope, freq_base: f64) -> Vec<f64> {
    let kpool = values.len();
    assert_eq!(gates.len(), kpool);
    let n_idx = values[0].len();
    assert!(values.iter().chain(gates).all(|v| v.len() == n_idx));
    assert_eq!(ape.len(), kpool * n_idx);
    assert_eq!(comp_norm.len(), n_idx);
    let mut pooled = vec![0.0; n_idx];
    for c in 0..n_idx {
        let mut logits = [0.0; 4];
        for m in 0..kpool { logits[m] = gates[m][c] + ape[m * n_idx + c]; }
        let top = (0..kpool).map(|m| logits[m]).fold(f64::MIN, f64::max);
        let e: Vec<f64> = (0..kpool).map(|m| (logits[m] - top).exp()).collect();
        let z: f64 = e.iter().sum();
        for m in 0..kpool { pooled[c] += (e[m] / z) * values[m][c]; }
    }
    let mut pooled = norm(&pooled, comp_norm, NORM_EPS);
    indexer_rope(&mut pooled, rope, freq_base);
    pooled
}

/// sum_h max(dot(q_h, k), 0) * w_h + mask.
pub fn indexer_score(q: &[f64], keys: &[Vec<f64>], weights: &[f64], mask: &[f64]) -> Vec<f64> {
    let n_head = weights.len();
    let n_idx = q.len() / n_head;
    let mut out = vec![0.0; keys.len()];
    for (i, k) in keys.iter().enumerate() {
        assert_eq!(k.len(), n_idx);
        let mut s = 0.0;
        for h in 0..n_head { s += dot(&q[h * n_idx..(h + 1) * n_idx], k).max(0.0) * weights[h]; }
        out[i] = s + mask.get(i).copied().unwrap_or(0.0);
    }
    out
}

/// The complete pools and the current token's tail pool, as llama_kv_cache::set_input_kpool builds them for one sequence.
#[derive(Clone, Debug, PartialEq)]
pub struct Pools { pub pools: Vec<[usize; KPOOL]>, pub first: Vec<usize>, pub visible: usize, pub tail: [usize; KPOOL], pub group: usize }

pub fn pools(cells: &[usize], current_rank: usize, current_cell: usize) -> Pools {
    let complete = cells.len() / KPOOL;
    let mut p = Vec::with_capacity(complete);
    let mut first = Vec::with_capacity(complete);
    for g in 0..complete {
        let mut a = [0usize; KPOOL];
        for m in 0..KPOOL { a[m] = cells[g * KPOOL + m]; }
        p.push(a);
        first.push(cells[g * KPOOL]);
    }
    let group = current_rank / KPOOL;
    let visible = group.min(complete);
    let tail = std::array::from_fn(|m| { let rm = group * KPOOL + m; if rm <= current_rank { cells[rm] } else { current_cell } });
    Pools { pools: p, first, visible, tail, group }
}

/// Top pools by score plus the tail pool, expanded to cells. Pools at or after `visible` and the unused padding pool
/// score -inf so they only fill space after the visible ones.
pub fn select_cells(scores: &[f64], layout: &Pools, top_k: usize, select_tail: bool) -> Vec<usize> {
    let n_pool = layout.pools.len() + 1;
    let n_top = (top_k / KPOOL).saturating_sub(select_tail as usize).min(n_pool);
    let mut vals = vec![f64::NEG_INFINITY; n_pool];
    for i in 0..layout.pools.len() { if i < layout.visible { vals[i] = scores.get(i).copied().unwrap_or(f64::NEG_INFINITY); } }
    let mut order: Vec<usize> = (0..n_pool).collect();
    order.sort_by(|&a, &b| vals[b].total_cmp(&vals[a]).then(a.cmp(&b)));
    order.truncate(n_top);
    let mut cells = Vec::with_capacity(n_top * KPOOL + if select_tail { KPOOL } else { 0 });
    for k in order {
        if k < layout.pools.len() { cells.extend_from_slice(&layout.pools[k]); }
        else { cells.extend_from_slice(&[0; KPOOL]); }
    }
    if select_tail { cells.extend_from_slice(&layout.tail); }
    cells
}

// ---------------------------------------------------------------- experts
/// Sigmoid router, selection on unbiased probabilities plus bias, normalized weights with the F16 denominator clamp.
pub fn router(logits: &[f64], bias: &[f64], k: usize) -> Vec<(usize, f64)> {
    let probs: Vec<f64> = logits.iter().map(|&x| sigmoid(x)).collect();
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| (probs[b] + bias[b]).total_cmp(&(probs[a] + bias[a])).then(a.cmp(&b)));
    order.truncate(k);
    let sum: f64 = order.iter().map(|&e| probs[e]).sum();
    let denom = sum.max(NORM_CLAMP);
    order.into_iter().map(|e| (e, probs[e] / denom * EXPERT_SCALE)).collect()
}

/// A SwiGLU expert. Routed experts clamp gate at 10 and up to [-10, 10]; shared and dense FFNs do not.
pub fn expert(gate: &[f64], up: &[f64], down: &[f64], x: &[f64], clamp: bool) -> Vec<f64> {
    let g = mul(gate, x);
    let u = mul(up, x);
    let mid: Vec<f64> = g.iter().zip(u).map(|(&g, u)| {
        if clamp { silu(g.min(super::model::CLAMP)) * u.clamp(-super::model::CLAMP, super::model::CLAMP) }
        else { silu(g) * u }
    }).collect();
    mul(down, &mid)
}

/// Sum of the chosen experts' outputs, weighted by the router weights.
pub fn moe_experts(x: &[f64], chosen: &[(usize, f64)], gates: &[&[f64]], ups: &[&[f64]], downs: &[&[f64]], clamp: bool) -> Vec<f64> {
    let n = mul(gates[0], x).len();
    let mut out = vec![0.0; downs[0].len() / n];
    for (i, (_, w)) in chosen.iter().enumerate() {
        let y = expert(gates[i], ups[i], downs[i], x, clamp);
        for (o, y) in out.iter_mut().zip(y) { *o += w * y; }
    }
    out
}

pub fn latent_input(cur: &[f64], routed_down: Option<&[f64]>) -> Vec<f64> {
    match routed_down { Some(w) => mul(w, cur), None => cur.to_vec() }
}

pub fn latent_output(moe: &[f64], routed_up: Option<&[f64]>, shared: &[f64]) -> Vec<f64> {
    let mut out = match routed_up { Some(w) => mul(w, moe), None => moe.to_vec() };
    for (o, s) in out.iter_mut().zip(shared) { *o += s; }
    out
}

/// Shared expert and dense layer 0 helper: unclamped SwiGLU.
pub fn dense(cur: &[f64], gate: &[f64], up: &[f64], down: &[f64]) -> Vec<f64> { expert(gate, up, down, cur, false) }

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::model::{ENGRAM_EPS, NOPE, KEY_MLA, ROPE_BASE};

    fn close(a: &[f64], b: &[f64], tol: f64) { assert_eq!(a.len(), b.len()); for (x, y) in a.iter().zip(b) { assert!((x - y).abs() <= tol, "{x} vs {y}"); } }

    #[test] fn ihc_pre_post_head() {
        let hlen = 8;
        let h: Vec<f64> = (0..4 * hlen).map(|i| (i as f64 * 0.37).sin()).collect();
        let fn_w: Vec<f64> = (0..8 * 4 * hlen).map(|i| (i as f64 * 0.11).cos() * 0.05).collect();
        let base: Vec<f64> = (0..8).map(|i| i as f64 * 0.01).collect();
        let scale = [0.7, 1.3];
        let m = hc_pre(&h, &fn_w, &scale, &base);
        let r = rrms(&h, NORM_EPS);
        let normed: Vec<f64> = h.iter().map(|x| x * r).collect();
        let mixes = mul(&fn_w, &normed);
        for i in 0..HC {
            assert!((m.pre[i] - (sigmoid(mixes[i] * scale[0] + base[i]) + HC_EPS)).abs() < 1e-12);
            assert!((m.post[i] - (sigmoid(mixes[HC + i] * scale[1] + base[HC + i]) * HC_MAG + HC_EPS)).abs() < 1e-12);
            assert!(m.pre[i] > HC_EPS && m.pre[i] < 1.0 + HC_EPS);
            assert!(m.post[i] > HC_EPS && m.post[i] < HC_MAG + HC_EPS);
        }
        let want_cur: Vec<f64> = (0..hlen).map(|i| (0..HC).map(|j| h[j * hlen + i] * m.pre[j]).sum()).collect();
        close(&m.cur, &want_cur, 1e-12);
        // Identity residual: each stream keeps its own residual and adds cur times its post value.
        let residual: Vec<f64> = (0..4 * hlen).map(|i| (i as f64 * 0.19).cos()).collect();
        let out = hc_post(&residual, &m.cur, &m.post);
        for j in 0..HC { for i in 0..hlen { assert!((out[j * hlen + i] - (residual[j * hlen + i] + m.cur[i] * m.post[j])).abs() < 1e-12); } }
        let zero_cur = vec![0.0; hlen];
        assert_eq!(hc_post(&residual, &zero_cur, &m.post), residual);
        // epsilon is added to both gates, even when the sigmoid is essentially zero.
        let zero_w = vec![0.0; 8 * 4 * hlen];
        let m = hc_pre(&h, &zero_w, &[0.0, 0.0], &vec![-100.0; 8]);
        for i in 0..HC {
            assert!((m.pre[i] - HC_EPS).abs() < 1e-12);
            assert!((m.post[i] - HC_EPS).abs() < 1e-12);
        }
        // Head has 4 mixes, not 8.
        let head_w: Vec<f64> = (0..4 * 4 * hlen).map(|i| (i as f64 * 0.23).sin() * 0.05).collect();
        let head_base = vec![0.02; HC];
        let head = hc_head(&h, &head_w, &[0.9], &head_base);
        let r = rrms(&h, NORM_EPS);
        let normed: Vec<f64> = h.iter().map(|x| x * r).collect();
        let hm = mul(&head_w, &normed);
        let pre: [f64; HC] = std::array::from_fn(|i| sigmoid(hm[i] * 0.9 + head_base[i]) + HC_EPS);
        let want: Vec<f64> = (0..hlen).map(|i| (0..HC).map(|j| h[j * hlen + i] * pre[j]).sum()).collect();
        close(&head, &want, 1e-12);
    }

    fn manual_rms(x: &[f64], eps: f64) -> Vec<f64> {
        let r = 1.0 / ((x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64) + eps).sqrt();
        x.iter().map(|v| v * r).collect()
    }
    #[allow(clippy::too_many_arguments)]
    fn manual_engram(x: &[f64], rows: &[f64], valid: &[f64], lookup_norm: &[f64], kv: &[f64], kv_b: &[f64], gate_w: &[f64], pre_gamma: &[f64], hc_scale: &[f64], eps: f64) -> Vec<f64> {
        let cols = valid.len();
        let head = rows.len() / cols;
        let h = pre_gamma.len();
        let hc = x.len() / h;
        let mut r = vec![0.0; cols * head];
        for c in 0..cols {
            let nr = manual_rms(&rows[c * head..(c + 1) * head], eps);
            for i in 0..head { r[c * head + i] = nr[i] * lookup_norm[c * head + i] * valid[c]; }
        }
        let mut kv_out = vec![0.0; (hc + 1) * h];
        for o in 0..(hc + 1) * h { kv_out[o] = (0..cols * head).map(|i| kv[o * cols * head + i] * r[i]).sum::<f64>() + kv_b[o]; }
        let value = &kv_out[hc * h..];
        let signal: Vec<f64> = manual_rms(value, eps).iter().zip(pre_gamma).map(|(v, g)| v * g).collect();
        let any = if valid.iter().sum::<f64>() > 0.0 { 1.0 } else { 0.0 };
        let mut gate = [0.0; 4];
        for j in 0..hc {
            let key = &kv_out[j * h..(j + 1) * h];
            let xn = manual_rms(&x[j * h..(j + 1) * h], eps);
            let kn = manual_rms(key, eps);
            let d = (0..h).map(|i| xn[i] * kn[i] * gate_w[j * h + i]).sum::<f64>() / (h as f64).sqrt();
            let sign = if d < 0.0 { -1.0 } else { 1.0 };
            gate[j] = 1.0 / (1.0 + (-(sign * d.abs().max(1e-6).sqrt())).exp());
        }
        (0..h * hc).map(|n| { let (j, i) = (n / h, n % h); x[n] + any * signal[i] * (gate[j] + hc_scale[n]) }).collect()
    }
    fn small_engram(eps: f64, valid: [f64; 2], gate_w: Vec<f64>) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let h = 2;
        let hc = 2;
        let head = 2;
        let cols = 2;
        let x: Vec<f64> = (0..hc * h).map(|i| (i as f64 + 1.0) * 1e-3).collect();
        let rows: Vec<f64> = (0..cols * head).map(|i| (i as f64 + 1.0) * 1e-4).collect();
        let valid = valid.to_vec();
        let lookup: Vec<f64> = (0..cols * head).map(|i| 1.0 + i as f64 * 0.1).collect();
        let kv: Vec<f64> = (0..(hc + 1) * h * cols * head).map(|i| ((i % 7) as f64 - 3.0) * 0.01).collect();
        let kv_b: Vec<f64> = (0..(hc + 1) * h).map(|i| (i as f64 - 5.0) * 0.002).collect();
        let pre_gamma: Vec<f64> = (0..h).map(|i| 0.5 + i as f64 * 0.2).collect();
        let hc_scale: Vec<f64> = (0..hc * h).map(|i| (i as f64) * 0.01).collect();
        (engram(&x, &rows, &valid, &lookup, &kv, &kv_b, &gate_w, &pre_gamma, &hc_scale, eps), manual_engram(&x, &rows, &valid, &lookup, &kv, &kv_b, &gate_w, &pre_gamma, &hc_scale, eps), x)
    }
    #[test] fn engram_combine_masks_eps_sign() {
        let (got, want, _) = small_engram(ENGRAM_EPS, [1.0, 1.0], vec![0.3, -0.2, 0.1, 0.4]);
        close(&got, &want, 1e-12);
        // No valid column: the whole delta of the token is masked.
        let (got, _, x) = small_engram(ENGRAM_EPS, [0.0, 0.0], vec![0.3, -0.2, 0.1, 0.4]);
        assert_eq!(got, x);
        // One invalid column masks only that column's row before the projection.
        let (a, _, _) = small_engram(ENGRAM_EPS, [1.0, 0.0], vec![0.3, -0.2, 0.1, 0.4]);
        let (b, _, _) = small_engram(ENGRAM_EPS, [1.0, 1.0], vec![0.3, -0.2, 0.1, 0.4]);
        assert_ne!(a, b);
        // The reference uses the fp32 machine epsilon, not rms_norm_eps.
        let (e, _, _) = small_engram(ENGRAM_EPS, [1.0, 1.0], vec![0.3, -0.2, 0.1, 0.4]);
        let (n, _, _) = small_engram(NORM_EPS, [1.0, 1.0], vec![0.3, -0.2, 0.1, 0.4]);
        assert!((e[0] - n[0]).abs() > 1e-8, "{} vs {}", e[0], n[0]);
        // dot = 0 takes sign +1: sigmoid(+sqrt(1e-6)), not -.
        let (zero_gate, zero_want, _) = small_engram(ENGRAM_EPS, [1.0, 1.0], vec![0.0; 4]);
        close(&zero_gate, &zero_want, 1e-12);
        let (neg, neg_want, _) = small_engram(ENGRAM_EPS, [1.0, 1.0], vec![-0.3, -0.2, 0.1, 0.4]);
        close(&neg, &neg_want, 1e-12);
        assert_ne!(zero_gate, neg);
    }

    #[test] fn ropes_and_mrope_sections() {
        let v: Vec<f64> = (0..64).map(|i| (i as f64 * 0.3).sin()).collect();
        let mut a = v.clone();
        rope_norm(&mut a, 123.0, ROPE_BASE);
        for i in 0..32 {
            let theta = 123.0 * ROPE_BASE.powf(-2.0 * i as f64 / 64.0);
            let (s, c) = theta.sin_cos();
            assert!((a[2 * i] - (v[2 * i] * c - v[2 * i + 1] * s)).abs() < 1e-12);
            assert!((a[2 * i + 1] - (v[2 * i] * s + v[2 * i + 1] * c)).abs() < 1e-12);
        }
        let mut b = a.clone();
        // A negative angle is the inverse of the normal rope.
        for i in 0..32 {
            let theta = 123.0 * ROPE_BASE.powf(-2.0 * i as f64 / 64.0);
            let (s, c) = theta.sin_cos();
            let (x0, x1) = (b[2 * i], b[2 * i + 1]);
            b[2 * i] = x0 * c + x1 * s;
            b[2 * i + 1] = -x0 * s + x1 * c;
        }
        close(&b, &v, 1e-12);
        assert_eq!(to_neox(&[0.0, 1.0, 2.0, 3.0]), vec![0.0, 2.0, 1.0, 3.0]);
        // M-RoPE: sections [12, 10, 10], section 31 uses the temporal plane (which the template repeats as the 4th).
        let mut m = v.clone();
        let pos = [7.0, 11.0, 13.0];
        rope_imrope(&mut m, pos, ROPE_BASE);
        let neox = to_neox(&v);
        let mut want = vec![0.0; 64];
        for i in 0..32 {
            let sector = i % 32;
            let p = if sector % 3 == 1 && sector < 30 { pos[1] } else if sector % 3 == 2 && sector < 30 { pos[2] } else { pos[0] };
            let theta = p * ROPE_BASE.powf(-2.0 * i as f64 / 64.0);
            let (s, c) = theta.sin_cos();
            want[i] = neox[i] * c - neox[i + 32] * s;
            want[i + 32] = neox[i] * s + neox[i + 32] * c;
        }
        close(&m, &want, 1e-12);
        let t = (0..32).filter(|&i| (i % 3 == 0) || i == 31).count();
        let h = (0..32).filter(|&i| i % 3 == 1 && i < 30).count();
        let w = (0..32).filter(|&i| i % 3 == 2 && i < 30).count();
        assert_eq!((t, h, w), (12, 10, 10));
        // The indexer rotates only the trailing 64.
        let mut x: Vec<f64> = (0..128).map(|i| (i as f64 * 0.17).cos()).collect();
        let front = x[..64].to_vec();
        let mut tail = x[64..].to_vec();
        indexer_rope(&mut x, Rope::Text(5.0), ROPE_BASE);
        assert_eq!(&x[..64], &front[..]);
        rope_norm(&mut tail, 5.0, ROPE_BASE);
        close(&x[64..], &tail, 1e-12);
    }

    #[test] fn mla_attention_and_out() {
        // Softmax with a sink is equivalent to an extra logit that contributes no value.
        let q = vec![1.0, 0.0, 0.0, 1.0];
        let keys = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let values = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
        let sinks = [0.0, -1.0];
        let out = mla_attend(&q, &keys, &values, &sinks, 2, 0.5);
        let expected_head = |qh: &[f64], sink: f64| {
            let l: Vec<f64> = keys.iter().map(|k| dot(qh, k) * 0.5).collect();
            let top = l.iter().copied().fold(sink, f64::max);
            let z = (sink - top).exp() + l.iter().map(|&x| (x - top).exp()).sum::<f64>();
            let mut o = [0.0; 2];
            for j in 0..2 { let w = (l[j] - top).exp() / z; for i in 0..2 { o[i] += w * values[j][i]; } }
            o
        };
        let e0 = expected_head(&q[..2], sinks[0]);
        let e1 = expected_head(&q[2..], sinks[1]);
        close(&out, &[e0[0], e0[1], e1[0], e1[1]], 1e-12);

        // mla_q absorbs the nope part through wk_b and ropes only the 64-wide tail.
        let hlen = 4;
        let qr_len = 2;
        let cur: Vec<f64> = (0..hlen).map(|i| (i as f64 * 0.5).sin()).collect();
        let wq_a: Vec<f64> = (0..qr_len * hlen).map(|i| (i as f64 * 0.3).cos()).collect();
        let q_a_norm = vec![1.0, 0.8];
        let wq_b: Vec<f64> = (0..KEY_MLA * qr_len).map(|i| (i as f64 * 0.07).sin() * 0.1).collect();
        let wk_b: Vec<f64> = (0..KVR * NOPE).map(|i| (i as f64 * 0.01).cos() * 0.02).collect();
        let q = mla_q(&cur, &wq_a, &q_a_norm, &wq_b, &wk_b, 1, Rope::Text(3.0), ROPE_BASE);
        assert_eq!(q.len(), KVR + ROT);
        let qr = norm(&mul(&wq_a, &cur), &q_a_norm, NORM_EPS);
        let raw = mul(&wq_b, &qr);
        let abs = mul(&wk_b, &raw[..NOPE]);
        close(&q[..KVR], &abs, 1e-12);
        let mut pe = raw[NOPE..].to_vec();
        rope_norm(&mut pe, 3.0, ROPE_BASE);
        close(&q[KVR..], &pe, 1e-12);
    }

    #[test] fn indexer_pool_score_and_selection() {
        // Pool math: softmax over gate + APE per channel, then the value weighted sum.
        let n_idx = 128;
        let values: Vec<Vec<f64>> = (0..4).map(|m| (0..n_idx).map(|i| (m * n_idx + i) as f64 * 0.01).collect()).collect();
        let gates: Vec<Vec<f64>> = (0..4).map(|m| (0..n_idx).map(|i| ((m + 1) * (i + 1)) as f64 * 0.001).collect()).collect();
        let ape: Vec<f64> = (0..4 * n_idx).map(|i| (i % 7) as f64 * 0.01).collect();
        let comp_norm: Vec<f64> = vec![1.0; n_idx];
        let pooled = indexer_pool(&values, &gates, &ape, &comp_norm, Rope::Text(0.0), ROPE_BASE);
        let mut raw = vec![0.0; n_idx];
        for c in 0..n_idx {
            let l: [f64; 4] = std::array::from_fn(|m| gates[m][c] + ape[m * n_idx + c]);
            let top = l.iter().copied().fold(f64::MIN, f64::max);
            let e: [f64; 4] = std::array::from_fn(|m| (l[m] - top).exp());
            let z: f64 = e.iter().sum();
            raw[c] = (0..4).map(|m| e[m] / z * values[m][c]).sum();
        }
        let want = norm(&raw, &comp_norm, NORM_EPS);
        close(&pooled, &want, 1e-12);

        // Lightning indexer score: ReLU inside, weighted by the scaled projection, mask added.
        let q = vec![1.0, 2.0, -1.0, 0.5, 0.0, 1.0];
        let keys = vec![vec![1.0, 0.0, 0.0], vec![-1.0, -1.0, -1.0]];
        let weights = [2.0, 3.0];
        let mask = [0.5, f64::NEG_INFINITY];
        let s = indexer_score(&q, &keys, &weights, &mask);
        assert!((s[0] - (1.0 * 2.0 + 0.5 * 3.0 + 0.5)).abs() < 1e-12);
        assert_eq!(s[1], f64::NEG_INFINITY);

        // Pool layout and selection: visible pools are those strictly before the token's own group.
        let cells: Vec<usize> = (0..20).collect();
        let layout = pools(&cells, 19, 19);
        assert_eq!(layout.pools.len(), 5);
        assert_eq!(layout.visible, 4);
        assert_eq!(layout.group, 4);
        assert_eq!(layout.tail, [16, 17, 18, 19]);
        let mut scores = vec![1.0, 5.0, 3.0, 4.0, 999.0];
        // The last pool is the token's own group and is masked; top_k=16 reserves one tail pool.
        let sel = select_cells(&scores, &layout, 16, true);
        assert_eq!(sel, [4, 5, 6, 7, 12, 13, 14, 15, 8, 9, 10, 11, 16, 17, 18, 19]);
        // Short history: no complete pool, the tail fills with the current cell, and the unused pool is cell 0.
        scores = vec![];
        let layout = pools(&[0, 1], 1, 1);
        assert_eq!((layout.pools.len(), layout.visible, layout.group, layout.tail), (0, 0, 0, [0, 1, 1, 1]));
        let sel = select_cells(&scores, &layout, 2048, true);
        assert_eq!(sel.len(), 8);
        assert_eq!(&sel[..4], &[0, 0, 0, 0]);
        assert_eq!(&sel[4..], &[0, 1, 1, 1]);
        // With 600 complete pools the top_k budget is 511 pools plus the tail = 2048 cells.
        let cells: Vec<usize> = (0..2400).collect();
        let layout = pools(&cells, 2399, 2399);
        let scores: Vec<f64> = (0..600).map(|i| i as f64).collect();
        let sel = select_cells(&scores, &layout, 2048, true);
        assert_eq!(sel.len(), 2048);
        assert_eq!(&sel[2048 - 4..], &[2396, 2397, 2398, 2399]);
        // The own pool is masked; the highest visible scores are 598 down to 88 (511 pools).
        assert_eq!(&sel[..4], &[598 * 4, 598 * 4 + 1, 598 * 4 + 2, 598 * 4 + 3]);
        assert_eq!(&sel[510 * 4..511 * 4], &[88 * 4, 88 * 4 + 1, 88 * 4 + 2, 88 * 4 + 3]);
        // A scale check: weights are scaled by 1/sqrt(128 * heads).
        let proj = vec![1.0; 16 * 2];
        let w = indexer_weights(&[1.0, 0.0], &proj);
        assert_eq!(w.len(), 16);
        assert!((w[0] - 1.0 / (128.0 * 16.0_f64).sqrt()).abs() < 1e-12);
    }

    #[test] fn router_bias_clamp_and_expert_scale() {
        let r = router(&[0.0, 0.0], &[1.0, 0.0], 1);
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].0, 0);
        assert!((r[0].1 - EXPERT_SCALE).abs() < 1e-12); // one expert: normalized to 1, times 3.998
        // Bias only selects; the weight comes from the unbiased probability.
        let r = router(&[0.0, 2.0], &[10.0, 0.0], 1);
        assert_eq!(r[0].0, 0);
        assert!((r[0].1 - EXPERT_SCALE).abs() < 1e-12);
        // The denominator is clamped at 6.103515625e-5 for very small probabilities.
        let logits = [-20.0, -20.0];
        let p = sigmoid(logits[0]);
        let r = router(&logits, &[0.0, 0.0], 2);
        for (_, w) in r { assert!((w - p / NORM_CLAMP * EXPERT_SCALE).abs() < 1e-12); }
        // Two equal experts share the normalized weight, times the scale.
        let r = router(&[0.0, 0.0], &[0.0, 0.0], 2);
        for (_, w) in r { assert!((w - 0.5 * EXPERT_SCALE).abs() < 1e-12); }
        // Clamp-10 GLU: gate is capped from above, up from both sides, negative gate stays signed.
        let gate = vec![100.0, -100.0];
        let up = vec![100.0, -100.0];
        let down = vec![1.0, 0.0, 0.0, 1.0];
        let x = vec![1.0];
        let out = expert(&gate, &up, &down, &x, true);
        assert!((out[0] - silu(10.0) * 10.0).abs() < 1e-12);
        assert!((out[1] - silu(-100.0) * -10.0).abs() < 1e-12);
        // Shared/dense is unclamped.
        let out = expert(&gate, &up, &down, &x, false);
        assert!((out[0] - silu(100.0) * 100.0).abs() < 1e-12);
        assert!((out[1] - silu(-100.0) * -100.0).abs() < 1e-12);
    }
}
