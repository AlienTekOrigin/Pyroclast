// One launch for all that a layer does for one to four tokens: see kernels/hy4crew.h, whose structures these are.
// It is for matrices in Q8_0; `eval_batch` does everything else step by step.

const CREW_RING: usize = 64;
/// Layers in one launch, as in hy4crew.h. The card does nothing else meanwhile, not even what the screen shows: about half a millisecond per layer.
const FRONT_MOST: usize = 12;
const ROW_F32: i32 = 1;
const ROW_GLU: i32 = 2;
const ROW_INDEX: i32 = 4;
const ROW_COUNT: i32 = 8;
const ROW_INPUT: i32 = 16;
const CREW_WORDS: usize = 256;
/// Tokens that a pass may have to go this way, at most.
const MOST_TOKENS: usize = 4;
/// Bytes for what the waves give for the parts of the experts' tiles: of 32 rows, for two matrices and 12 parts of the columns.
const EXPERT_SUMS: usize = MOST_TOKENS * KX * XM / 32 * 2 * 12 * 32 * 4;
#[repr(C)] #[derive(Clone, Copy, Default)] struct RowJob { w: Ptr, s: Ptr, w2: Ptr, s2: Ptr, x: Ptr, y: Ptr, add: Ptr, scale: f32, k: i32, rows: i32, kind: i32, each: i32, segs: i32, portions: i32, cols: i32 }
impl RowJob {
    /// How the matrix is dealt out: `each` rows at a time, and of these one of `segs` parts of the columns. Small portions, so that all waves
    /// finish together. Who reads a result that comes in parts adds them up (`whole` and `streams` in hy4crew.h).
    fn portioned(mut self, parts: i32) -> RowJob {
        if self.rows == 0 { return self; }
        let one = self.kind & (ROW_F32 | ROW_GLU) != 0;
        self.segs = parts;
        self.each = if one { 1 } else if parts == 1 && self.k * 4 <= 4096 && self.rows % 4 == 0 { 4 } else { 2 };
        (self.portions, self.cols) = (self.rows / self.each * self.segs, self.k / self.segs);
        self
    }
}
#[repr(C)] #[derive(Clone, Copy, Default)] struct HcHalf { func: Ptr, scale: Ptr, base: Ptr, norm: Ptr }
#[repr(C)] #[derive(Clone, Copy, Default)]
struct FrontLayer {
    up: RowJob, first: [RowJob; 6], second: [RowJob; 4], output: RowJob, third: [RowJob; 4], down: RowJob,
    attn: HcHalf, ffn: HcHalf,
    before_norm: Ptr, post_norm: Ptr, q_norm: Ptr, kv_norm: Ptr, k_norm: Ptr, ape: Ptr, pool_norm: Ptr, sinks: Ptr, expert_bias: Ptr,
    kw: Ptr, ks: Ptr, vw: Ptr, vs: Ptr, turns: Ptr,
    st: Ptr, xn: Ptr, xl: Ptr, mix1: Ptr, mix2: Ptr, lat_out: Ptr, routed: Ptr, expert_out: Ptr, qr_raw: Ptr, qr: Ptr, qraw: Ptr, qcur: Ptr, kvraw: Ptr, lat: Ptr, gate: Ptr, attn_out: Ptr,
    ik_raw: Ptr, ik: Ptr, iq: Ptr, iw: Ptr, scores: Ptr, logits: Ptr, latf: Ptr, now: Ptr,
    route: Ptr, cells: Ptr, pools: Ptr, mask: Ptr, table: Ptr, was: Ptr, next: Ptr, bias: Ptr,
    now_parts: Ptr, logits_parts: Ptr, lat_parts: Ptr,
    mid: Ptr, sums: Ptr, tiles: Ptr,
    heads: i32, sparse: i32, kind: i32,
}
#[repr(C)] #[derive(Clone, Copy, Default)]
struct FrontArgs {
    f: Ptr, meet: Ptr, clock: Ptr, chat: [Ptr; MOST_TOKENS], cpu: Ptr, flag: Ptr, mail: Ptr, hint: Ptr, chosen: Ptr,
    turn: u32, todo: u32, seq: u32, before: u32,
    kv: u32, idx: u32, pool: u32, mrope: i32, new_pools: i32, stride: i32,
    at: [i32; MOST_TOKENS], p: [[i32; 3]; MOST_TOKENS],
    new_pool: [i32; MOST_TOKENS], new_row: [i32; MOST_TOKENS], new_p: [[i32; 3]; MOST_TOKENS], cpu_us: f32, gpu_us: f32, begin_us: f32, pad: i32,
    arena: Ptr, ram: Ptr, lost: Ptr,
}
/// The layers of a launch.
#[repr(C)] #[derive(Clone, Copy)] struct FrontList { n: u32, pad: u32, a: [FrontArgs; FRONT_MOST] }
const _: () = assert!(std::mem::size_of::<RowJob>() == 88 && std::mem::size_of::<FrontLayer>() == 1992 && std::mem::size_of::<FrontArgs>() == 320 && VT >= 7); // as in hy4crew.h
/// What a launch does: the end of the layer before; this layer's attention and the input of its second half; its routing and shared expert;
/// the experts that are on the card, in the formats of any.h.
/// Tokens in a block of the guesser when it goes this way, see hy4guess.h.
const GUESS: usize = 3;
const END: u32 = 1;
const ATTENTION: u32 = 2;
const ROUTING: u32 = 4;
const EXPERTS_TOO: u32 = 8;
/// A token of a pass: its chat and where that one's first block begins, its number there, and its place for the turns.
#[derive(Clone, Copy, Default)] struct Spot { chat: usize, base: Ptr, at: usize, place: [i32; 3] }
/// What the launches of one pass have in common.
#[derive(Clone, Copy, Default)] struct Front { n: usize, spots: [Spot; MOST_TOKENS], mrope: i32 }
/// Pools of the indexer that have become complete, each with a token of its chat.
#[derive(Clone, Copy, Default)] struct Pools { n: usize, pool: [i32; MOST_TOKENS], row: [i32; MOST_TOKENS], place: [[i32; 3]; MOST_TOKENS] }
/// How many workgroups to launch (None: not tried yet, 0: the model's matrices are not for this), the buffers that the layers' table is for, and the
/// layers that wait for their launch.
#[derive(Default)] struct Crew { groups: Cell<Option<u32>>, turn: Cell<u32>, made: RefCell<Option<Scratch>>, list: RefCell<Vec<FrontArgs>> }

impl Engine {
    /// Whether a pass of one token may go this way. Brings the table of the layers up to date.
    fn front_ready(&self) -> bool {
        let crew = &self.near.crew;
        if crew.groups.get() == Some(0) { return false; }
        if crew.groups.get().is_none() {
            let plain = self.m.blocks.iter().enumerate().all(|(b, x)| {
                let (a, i) = (&x.attn, x.attn.indexer.as_ref());
                let mats = [&a.q_a, &a.q_b, &a.kv_a_mqa, &a.gate, &a.output].iter().all(|m| m.fmt == 0) && a.k_b.fmt == 0 && a.v_b.fmt == 0 && i.is_none_or(|i| i.attn_k.fmt == 0 && i.attn_q_b.fmt == 0);
                let Ffn::Moe(q) = &x.ffn else { return mats && b == 0 };
                mats && b > 0 && [&q.routed_down, &q.routed_up, &q.shared_gate, &q.shared_up, &q.shared_down].iter().all(|m| m.fmt == 0)
            });
            if !plain || std::env::var_os("PYROCLAST_FRONT").is_some_and(|v| v == "0") { crew.groups.set(Some(0)); return false; }
        }
        if crew.made.borrow().as_ref() != Some(&self.sc) {
            let mut all: Vec<FrontLayer> = (0..=BLOCKS).map(|b| self.front_layer(b)).collect();
            if let Some(d) = self.plain_dfly() { all.extend(self.guess_layers(d)); }
            self.main.copy_h2d(self.sc.front, all.as_ptr() as _, std::mem::size_of_val(&all[..]));
            self.main.sync();
            *crew.made.borrow_mut() = Some(self.sc);
        }
        if crew.groups.get().is_none() {
            // One workgroup on each pair of compute units. Some drivers count pairs, others single units: how many are there at the same time?
            let units = hip::gpu().units;
            crew.groups.set(Some(units));
            self.main.zero(self.sc.meet, CREW_RING * CREW_WORDS * 4);
            let most = (0..3).map(|_| {
                let at = self.sc.meet + ((crew.turn.get() as usize * CREW_WORDS + 5) * 4) as Ptr;
                self.front(0, 0, &Front { n: 1, ..Front::default() }, &Pools::default());
                self.front_go(1);
                let mut n = 0u32;
                self.main.copy_d2h(&mut n as *mut u32 as _, at, 4);
                self.main.sync();
                n
            }).max().unwrap();
            self.main.zero(self.sc.meet, CREW_RING * CREW_WORDS * 4);
            crew.groups.set(Some(if (1..=units / 2).contains(&most) { units / 2 } else { units })); // too many do no harm, they come late
            if std::env::var_os("PYROCLAST_STAMPS").is_some() { println!("  {most} workgroups at once, {units} units"); }
        }
        true
    }
    /// What layer `b` needs; layer BLOCKS is the end of the last one.
    fn front_layer(&self, b: usize) -> FrontLayer {
        let mut f = self.front_jobs(b);
        let long = f.output.k / 4096;
        for (j, parts) in [(&mut f.up, 2), (&mut f.output, long.max(1)), (&mut f.down, 1)] { *j = j.portioned(parts); }
        for (j, parts) in f.first.iter_mut().zip([3, 3, 3, 1, 1, 1]).chain(f.second.iter_mut().zip([1; 4])).chain(f.third.iter_mut().zip([3, 3, 3, 1])) { *j = j.portioned(parts); }
        f
    }
    fn front_jobs(&self, b: usize) -> FrontLayer {
        let (m, sc) = (&self.m, &self.sc);
        let moe = |b: usize| match m.blocks.get(b).map(|x| &x.ffn) { Some(Ffn::Moe(q)) => Some(q), _ => None };
        let job = |w: &model::Mat, x: Ptr, y: Ptr, k: usize, rows: usize| RowJob { w: w.w, s: w.s, x, y, scale: 1.0, k: k as i32, rows: rows as i32, ..RowJob::default() };
        let mut f = FrontLayer {
            turns: sc.turns_swa, st: sc.st, xn: sc.xn, xl: sc.cur_h, mix1: sc.mix1, mix2: sc.mix2, lat_out: sc.lat_out, routed: sc.routed_full, expert_out: sc.expert_out,
            qr_raw: sc.qr_raw, qr: sc.qr, qraw: sc.qraw, qcur: sc.qcur, kvraw: sc.kvraw, lat: sc.attn_lat, gate: sc.gate_logits, attn_out: sc.attn_out,
            ik_raw: sc.idx_ik_raw, ik: sc.idx_ik, iq: sc.idx_q, iw: sc.idx_w, scores: sc.scores, logits: sc.route_logits, latf: sc.latf,
            // these buffers have room for the tokens of a longer pass: behind the first ones' places lie the parts
            logits_parts: sc.route_logits + (MOST_TOKENS * EXPERTS * 4) as Ptr, now_parts: sc.cur, lat_parts: sc.latf + (MOST_TOKENS * LATENT * 4) as Ptr,
            route: sc.route, mid: sc.expert_mid, sums: sc.expert_sums, tiles: sc.expert_sums + EXPERT_SUMS as Ptr, pools: sc.pool_cells, mask: sc.pool_mask, ..FrontLayer::default()
        };
        if let Some(q) = b.checked_sub(1).and_then(moe) {
            f.up = RowJob { add: sc.shared_out, ..job(&q.routed_up, sc.lat_out, sc.routed_full, LATENT, H) };
            f.before_norm = m.blocks[b - 1].post_ffw_norm;
        }
        let Some(x) = m.blocks.get(b) else { return f };
        let (a, sparse, heads) = (&x.attn, model::is_sparse(b), model::head_count(b));
        let wide = heads * VAL_MLA;
        f.first[5] = job(&a.gate, sc.xn, sc.gate_logits, H, wide);
        f.first[1] = job(&a.q_a, sc.xn, sc.qr_raw, H, QR);
        f.first[2] = job(&a.kv_a_mqa, sc.xn, sc.kvraw, H, KEY_LEN);
        f.second[0] = job(&a.q_b, sc.qr, sc.qraw, QR, heads * KEY_MLA);
        f.output = job(&a.output, sc.attn_lat, sc.attn_out, wide, H);
        let half = |h: &model::Half, norm: Ptr| HcHalf { func: h.func, scale: h.scale, base: h.base, norm };
        (f.attn, f.ffn) = (half(&x.hc_attn, a.norm), half(&x.hc_ffn, x.ffn_norm));
        (f.post_norm, f.q_norm, f.kv_norm, f.sinks) = (a.post_norm, a.q_a_norm, a.kv_a_norm, a.sinks);
        (f.kw, f.ks, f.vw, f.vs) = (a.k_b.w, a.k_b.s, a.v_b.w, a.v_b.s);
        (f.heads, f.sparse) = (heads as i32, sparse as i32);
        if let (true, Some(ix)) = (sparse, a.indexer.as_ref()) {
            f.turns = sc.turns_sparse;
            f.first[3] = job(&ix.attn_k, sc.xn, sc.idx_ik_raw, H, INDEXER_KEY);
            f.first[4] = RowJob { w: ix.proj, x: sc.xn, y: sc.idx_w, scale: 1.0 / ((INDEXER_KEY * INDEXER_HEADS) as f32).sqrt(), k: H as i32, rows: INDEXER_HEADS as i32, kind: ROW_F32, ..RowJob::default() };
            f.second[1] = job(&ix.attn_q_b, sc.qr, sc.idx_q, QR, INDEXER_HEADS * INDEXER_KEY);
            for (i, (q, plain)) in [(&ix.comp_value, ix.comp_value_f32), (&ix.comp_gate, ix.comp_gate_f32)].into_iter().enumerate() {
                let y = (i * INDEXER_KEY) as Ptr; // within the token's row, see ROW_INDEX
                f.second[2 + i] = RowJob { kind: ROW_INDEX | if plain != 0 { ROW_F32 } else { 0 }, w: if plain != 0 { plain } else { q.w }, ..job(q, sc.idx_ik, y, INDEXER_KEY, INDEXER_KEY) };
            }
            (f.k_norm, f.ape, f.pool_norm) = (ix.k_norm, ix.comp_ape, ix.comp_norm);
            f.cells = sc.snap + (sparse_index(b).unwrap() * VT * TOP_K * 4) as Ptr;
        }
        if let Some(q) = moe(b) {
            let mi = b - 1;
            f.third[3] = RowJob { w2: q.shared_up.w, s2: q.shared_up.s, kind: ROW_GLU, ..job(&q.shared_gate, sc.xn, sc.shared_mid, H, M) };
            f.third[1] = RowJob { kind: ROW_COUNT | ROW_INPUT, ..job(&q.routed_down, sc.xn, f.lat_parts, H, LATENT) };
            f.third[0] = RowJob { w: q.router, x: sc.xn, y: f.logits_parts, scale: 1.0, k: H as i32, rows: EXPERTS as i32, kind: ROW_F32 | ROW_COUNT, ..RowJob::default() };
            f.down = job(&q.shared_down, sc.shared_mid, sc.shared_out, M, H);
            f.kind = model::Model::kernel_kind(m.kinds[mi]);
            (f.expert_bias, f.table) = (q.bias, self.table + (mi * EXPERTS * 4) as Ptr);
            if mi > 0 {
                // the look at this layer's experts, and what the one at the layer before was off by
                let ((bias, was), (next, now)) = (self.foreseen(mi - 1), self.foreseen(mi));
                (f.bias, f.was, f.next, f.now) = (bias, if mi > 1 { was } else { 0 }, next, now);
            }
            // the look at the next layer's
            if let Some(next) = moe(b + 1) { f.third[2] = RowJob { w: next.router, x: sc.cur_h, y: f.now_parts, ..f.third[0] }; }
        }
        f
    }
    /// The guesser, if its matrices are for this.
    fn plain_dfly(&self) -> Option<&draft::Dfly> {
        let Some(draft::Drafter::Dfly(d)) = self.m.draft.as_ref() else { return None };
        d.layers.iter().all(|l| [&l.q_a, &l.q_b, &l.kv_a, &l.gate, &l.output, &l.ffn_gate, &l.ffn_up, &l.ffn_down].iter().all(|m| m.fmt == 0) && l.k_b.fmt == 0 && l.v_b.fmt == 0).then_some(&**d)
    }
    /// Its layers, and the end of the last one.
    fn guess_layers(&self, d: &draft::Dfly) -> Vec<FrontLayer> {
        let sc = &self.sc;
        let job = |w: &model::Mat, x: Ptr, y: Ptr, k: usize, rows: usize, parts: i32| RowJob { w: w.w, s: w.s, x, y, scale: 1.0, k: k as i32, rows: rows as i32, ..RowJob::default() }.portioned(parts);
        let wide = HEADS_SPARSE * VAL_MLA;
        let (buffers, norm) = (FrontLayer { st: sc.dl_h, routed: sc.dl_ffn_out, heads: HEADS_SPARSE as i32, turns: sc.turns_sparse, ..FrontLayer::default() }, |w: Ptr| HcHalf { norm: w, ..HcHalf::default() });
        let mut all: Vec<FrontLayer> = d.layers.iter().map(|l| {
            let mut f = FrontLayer {
                attn: norm(l.norm), ffn: norm(l.ffn_norm), post_norm: l.post_norm, q_norm: l.q_a_norm, kv_norm: l.kv_a_norm, sinks: l.sinks, kw: l.k_b.w, ks: l.k_b.s, vw: l.v_b.w, vs: l.v_b.s,
                xn: sc.dl_xn, qr_raw: sc.dl_qr_raw, qr: sc.dl_qr, qraw: sc.dl_qraw, qcur: sc.dl_qcur, kvraw: sc.dl_kvraw, lat: sc.dl_attn_lat, gate: sc.dl_gate, attn_out: sc.dl_attn_out, ..buffers
            };
            (f.first[1], f.first[2], f.first[5]) = (job(&l.q_a, sc.dl_xn, sc.dl_qr_raw, H, QR, 3), job(&l.kv_a, sc.dl_xn, sc.dl_kvraw, H, KEY_LEN, 3), job(&l.gate, sc.dl_xn, sc.dl_gate, H, wide, 1));
            f.second[0] = job(&l.q_b, sc.dl_qr, sc.dl_qraw, QR, HEADS_SPARSE * KEY_MLA, 1);
            f.output = job(&l.output, sc.dl_attn_lat, sc.dl_attn_out, wide, H, (wide / 4096) as i32);
            f.third[3] = RowJob { w2: l.ffn_up.w, s2: l.ffn_up.s, kind: ROW_GLU, ..job(&l.ffn_gate, sc.dl_xn, sc.dl_mid, H, draft::FFN, 1) }.portioned(1);
            f.down = job(&l.ffn_down, sc.dl_mid, sc.dl_ffn_out, draft::FFN, H, 1);
            f
        }).collect();
        all.push(FrontLayer { attn: norm(d.norm), xn: sc.dl_out, ..buffers });
        all
    }
    /// The guesser's layers for a block of GUESS tokens from `pos` on, which is at `place` for the turns, and whose inputs are in `dl_h`: their normed state comes to `dl_out`. `cells`: what
    /// the model's own layers have chosen for the token before, `cache`: where those layers' part of the chat begins.
    fn guess_go(&self, pos: usize, place: i32, cells: &[Ptr], cache: &[Ptr]) {
        let (sc, crew) = (&self.sc, &self.near.crew);
        let mut all = FrontList { n: cells.len() as u32 + 1, pad: 0, a: [FrontArgs::default(); FRONT_MOST] };
        for (i, a) in all.a.iter_mut().enumerate().take(cells.len() + 1) {
            let turn = crew.turn.get();
            crew.turn.set((turn + 1) % CREW_RING as u32);
            let here = i < cells.len();
            *a = FrontArgs {
                f: sc.front + ((BLOCKS + 1 + i) * std::mem::size_of::<FrontLayer>()) as Ptr, meet: sc.meet, turn, todo: if i > 0 { END } else { 0 } | if here { ATTENTION } else { 0 },
                chat: if here { [cache[i]; MOST_TOKENS] } else { [0; MOST_TOKENS] }, chosen: if here { cells[i] } else { 0 }, at: std::array::from_fn(|t| (pos + t) as i32), p: std::array::from_fn(|t| [place + t as i32; 3]), mrope: 1, ..FrontArgs::default()
            };
        }
        self.main.launch(self.k.d_guess_3, (crew.groups.get().unwrap_or(1), 1), 1024, &all);
    }
    /// Layer `b` joins the next launch: call `front_go` before anything else is queued. `pools`: those of the indexer that have
    /// become complete.
    fn front(&self, b: usize, todo: u32, t: &Front, pools: &Pools) {
        let (sc, crew) = (&self.sc, &self.near.crew);
        let turn = crew.turn.get();
        crew.turn.set((turn + 1) % CREW_RING as u32);
        let (sparse, i) = (b < BLOCKS && model::is_sparse(b), sparse_index(b).unwrap_or(0));
        let share = self.share.unwrap_or(Share { begin: 1e9, ..Share::default() });
        let mail = |mi: usize| self.mails as Ptr + (mi * VT * MAIL) as Ptr;
        let mut a = FrontArgs {
            f: sc.front + (b * std::mem::size_of::<FrontLayer>()) as Ptr, meet: sc.meet, turn, todo,
            chat: t.spots.map(|s| s.base), kv: kv_at(b.min(BLOCKS - 1)) as u32, idx: idx_at(i) as u32, pool: pool_at(i) as u32, at: t.spots.map(|s| s.at as i32), p: t.spots.map(|s| s.place), mrope: t.mrope,
            new_pools: pools.n as i32, new_pool: pools.pool, new_row: pools.row, new_p: pools.place, stride: (sc.ctx.div_ceil(KPOOL).max(1) + 1) as i32,
            cpu_us: share.cpu, gpu_us: share.gpu, begin_us: share.begin, arena: self.arena, ram: share.ram, lost: self.lost_flag(), ..FrontArgs::default()
        };
        if b >= 2 {
            let mi = b - 2;
            (a.cpu, a.flag, a.before) = (self.replies as Ptr + (mi * VT * XO * 4) as Ptr, self.reply_flags as Ptr + (mi * 64) as Ptr, seq_of(self.step, mi));
        }
        if todo & ROUTING != 0 {
            (a.mail, a.seq) = (mail(b - 1), seq_of(self.step, b - 1));
            if b + 1 < BLOCKS { a.hint = a.mail + HINT as Ptr; }
        }
        if let (Some(h), true) = (stamps(), todo != 0) {
            // the kernel writes the clock at every meeting: as if each step between two were a launch
            let mut l = STAMPED.lock().unwrap();
            let first = l.len();
            if first + 32 < 1 << 17 {
            a.clock = p((h + first * 8) as *mut u8);
            l.push("the threads arrive");
            if todo & END != 0 { l.extend(["waiting for the CPU's experts", "ffn end"]); }
            if todo & ATTENTION != 0 {
                l.extend(["streams", "q_a, kv_a", "norms, key", "q_b, indexer's row", "k_b, turns"]);
                if sparse { l.extend(["indexer: scores", "indexer: choice"]); }
                l.extend([if sparse { "attention: sparse layers" } else { "attention: window layers" }, "the rest of the gate", "gated", "output"]);
            }
            if todo & ROUTING != 0 { l.extend(["streams", "router, routed down", "shared expert, experts: gate, up", "shared expert, experts: down"]); } else { l.push("streams"); }
            }
        }
        let full = { let mut l = crew.list.borrow_mut(); l.push(a); l.len() == FRONT_MOST };
        if full { self.front_go(t.n); }
    }
    /// Launches what `front` has collected for the `n` tokens of this pass.
    fn front_go(&self, n: usize) {
        let crew = &self.near.crew;
        let mut l = crew.list.borrow_mut();
        if l.is_empty() { return; }
        let mut all = FrontList { n: l.len() as u32, pad: 0, a: [FrontArgs::default(); FRONT_MOST] };
        all.a[..l.len()].copy_from_slice(&l);
        l.clear();
        let kernel = match n { 1 => self.k.d_front, 2 => self.k.d_front_2, 3 => self.k.d_front_3, _ => self.k.d_front_4 };
        self.main.launch(kernel, (crew.groups.get().unwrap_or(1), 1), 1024, &all);
        if self.eager { self.flush(); }
    }
}
