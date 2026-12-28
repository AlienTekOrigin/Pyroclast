// Several chats at once for Muse Glimmer (--slots). A part of engine.rs.
//
// Every slot has rings of its own for the blocks with a window and for the draft model. The blocks that see everything share one memory of
// `ctx` positions, in which every chat has one stretch that grows and moves as needed. The present chat is in the engine's own fields and
// the others in their entries; `select` changes over, which only swaps pointers. A pass reads the weights once for the tokens of all chats,
// and what a chat gets is what it would get alone.
use super::*;
use crate::run::{Head, Part as Piece, Pen, Told};

/// Stretches of the shared memory begin and end at multiples of this.
const STEP: usize = 1024;
/// Positions that an answer has at least before its stretch has to grow.
const AMPLE: usize = 512;

/// An answer that is being written: what is needed to go on with it.
pub(super) struct Writing { pub input: u32, pub left: usize, pub sp: Sampling, pub repeats: Option<Repeats>, pub over: bool, pub told: Told }

/// What belongs to one chat. The first part is empty for the present one, whose things are in the engine's fields.
pub(super) struct Chat {
    tokens: Vec<u32>, marks: Vec<Checkpoint>, held: (usize, usize), look: Lookup, splits: Vec<usize>, pictures: Vec<(usize, Arc<Picture>)>, cancel: Arc<AtomicBool>, seen: (usize, usize), top: usize,
    base: usize, room: usize, // its stretch of the shared memory
    goal: usize, // positions it needs for the prompt that is being read
    used: Instant,
    pub(super) answer: Option<Writing>,
    away: Option<Vec<u8>>, // its stretch, if it had to give way in the middle of its answer
    plan: Option<(usize, usize)>, // how far the draft model's last guess has come true: the place in it, and which candidate there
}
impl Chat {
    pub(super) fn new(room: usize) -> Chat { Chat { tokens: vec![], marks: vec![], held: (0, 0), look: Lookup::default(), splits: vec![], pictures: vec![], cancel: Arc::default(), seen: (0, 0), top: 0, base: 0, room, goal: 0, used: Instant::now(), answer: None, away: None, plan: None } }
}

/// Whether the draft model pays in passes of so many chats: it takes 4 ms for each of them, and they share the rows. Depends on the texts
/// and on the card, so it is measured: tokens and milliseconds of the latest passes without (0) and with it (1).
#[derive(Clone, Copy)]
pub(super) struct Pays { sums: [(f32, f32); 2], round: u32, known: bool }
impl Pays {
    pub(super) fn new(chats: usize) -> Pays { let k = 20.0; Pays { sums: if chats <= WIDEST / 2 { [(k * 0.9, k), (k, k)] } else { [(k, k), (k * 0.9, k)] }, round: 0, known: false } }
    fn best(&self) -> usize { (self.sums[1].0 / self.sums[1].1 > self.sums[0].0 / self.sums[0].1) as usize }
    /// The way for the next pass: the better one, and now and then the other for a few passes, to see whether that is still so.
    fn next(&mut self) -> usize { self.round += 1; if matches!(self.round % 160, 20..=25) { 1 - self.best() } else { self.best() } }
    fn learn(&mut self, way: usize, tokens: usize, ms: f32) {
        if !std::mem::replace(&mut self.known, true) { let k = ms / tokens as f32; for x in &mut self.sums { x.1 *= k; } }
        let x = &mut self.sums[way];
        *x = (x.0 * 0.98 + tokens as f32, x.1 * 0.98 + ms);
    }
}

/// A chat's part of a pass: its rows from `at` on.
pub(super) struct Part { slot: usize, base: usize, at: usize, pos: usize, n: usize, tree: Tree }
#[repr(C)] #[derive(Clone, Copy)] struct Joint { a: Attn, pos: [i32; WIDEST], first: [i32; WIDEST], at: [i32; WIDEST], row: [u8; WIDEST], parts: [u8; WIDEST] }
pub(super) struct JointKernels { prep: Kernel, flash: Kernel, sum: Kernel, sum_back: Kernel }
impl JointKernels { pub(super) fn new(m: &Module) -> JointKernels { JointKernels { prep: m.get("j_prep"), flash: m.get("j_flash"), sum: m.get("j_sum"), sum_back: m.get("j_sum_back") } } }

fn same_draw(a: &Sampling, b: &Sampling) -> bool { (a.temp, a.top_p, a.min_p, a.top_k, a.penalty.repeat) == (b.temp, b.top_p, b.min_p, b.top_k, b.penalty.repeat) }
fn stretch(n: usize) -> usize { n.next_multiple_of(STEP) }

impl Engine {
    // ------------------------------------------------------------ whose turn it is
    fn exchange(&mut self) {
        use std::mem::swap;
        let c = &mut self.chats[self.cur];
        (swap(&mut self.tokens, &mut c.tokens), swap(&mut self.marks, &mut c.marks), swap(&mut self.held, &mut c.held), swap(&mut self.look, &mut c.look));
        (swap(&mut self.splits, &mut c.splits), swap(&mut self.pictures, &mut c.pictures), swap(&mut self.cancel, &mut c.cancel));
        if let Some(f) = &mut self.flash { (swap(&mut f.seen, &mut c.seen), swap(&mut f.top, &mut c.top)); }
    }
    /// Sets the pointers to what the present chat has on the card.
    fn point(&mut self) {
        let (slot, base) = (self.cur, self.chats[self.cur].base);
        for (i, (x, &h)) in self.kv.iter_mut().zip(&self.home.kv).enumerate() {
            let (k, v) = if full(i) { (base * self.form.k, base * self.form.v) } else { (slot * self.ring * SLOT, slot * self.ring * SLOT) };
            *x = (h.0 + k as Ptr, h.1 + v as Ptr);
        }
        self.kept.0 = self.home.kept + (slot * self.home.table) as Ptr;
        if self.kept_less.0 != 0 { self.kept_less.0 = self.home.less + (slot * self.home.table) as Ptr; }
        let Some(f) = &mut self.flash else { return };
        let at = (slot * self.ring * DSLOT) as Ptr;
        for (x, &h) in f.kv.iter_mut().zip(&self.home.draft) { *x = (h.0 + at, h.1 + at); }
        let o = &self.home.said[slot];
        (f.ids, f.best, f.scores, f.flag) = (o.0, o.1, o.2, o.3);
    }
    /// Makes a chat the present one.
    pub(super) fn select(&mut self, i: usize) {
        if i == self.cur { return; }
        self.exchange();
        self.cur = i;
        self.exchange();
        self.point();
    }
    fn chat(&self, i: usize) -> (&[u32], &[Checkpoint], usize) { if i == self.cur { (&self.tokens, &self.marks, self.held.0) } else { let c = &self.chats[i]; (&c.tokens, &c.marks, c.held.0) } }
    /// What `m_move` needs to know of a chat, once its stretch has another beginning. Nothing may be on its way.
    fn tell(&mut self, i: usize) {
        let base = self.chats[i].base;
        let moved = |x: &Kept, k: usize, v: usize| Kept { k: x.k + k as Ptr, v: x.v + v as Ptr, ..*x };
        let of = |x: &Kept| { let n = i * self.ring; if x.width == DKEYS as i32 { moved(x, n * DSLOT, n * DSLOT) } else if x.ring == self.ring as i32 { moved(x, n * SLOT, n * SLOT) } else { moved(x, base * self.form.k, base * self.form.v) } };
        let all: Vec<Kept> = self.home.list.iter().map(of).collect();
        let less: Vec<Kept> = self.home.list_less.iter().map(|x| moved(x, base * self.form.k, base * self.form.v)).collect();
        self.main.copy_h2d(self.home.kept + (i * self.home.table) as Ptr, all.as_ptr() as _, std::mem::size_of_val(&all[..]));
        if !less.is_empty() { self.main.copy_h2d(self.home.less + (i * self.home.table) as Ptr, less.as_ptr() as _, std::mem::size_of_val(&less[..])); }
        self.main.sync();
        if i == self.cur { self.point(); }
    }
    pub(super) fn tell_all(&mut self) { for i in 0..self.chats.len() { self.tell(i); } }

    // ------------------------------------------------------------ the shared memory
    /// Positions a chat has or needs for its next steps.
    fn wants(&self, i: usize) -> usize { stretch((self.chat(i).0.len() + AMPLE).max(self.chats[i].goal)).min(self.ctx) }
    /// Copies the first `n` positions between two places of the shared memory; if they overlap, `to` has to be the lower one.
    fn shift(&self, from: usize, to: usize, n: usize) {
        let gap = if from > to { from - to } else { n };
        for (part, size) in self.home.kv.iter().enumerate().filter(|x| full(x.0)).flat_map(|x| [(x.1.0, self.form.k), (x.1.1, self.form.v)]) {
            for at in (0..n).step_by(gap.max(1)) { self.main.copy_d2d(part + ((to + at) * size) as Ptr, part + ((from + at) * size) as Ptr, (n - at).min(gap) * size); }
        }
        self.main.sync();
    }
    /// The free stretches if every other chat gives back what it does not use, and with the place of chat `i` counted as free.
    fn gaps(&self, i: usize) -> Vec<(usize, usize)> {
        let mut taken: Vec<(usize, usize)> = vec![];
        for j in 0..self.chats.len() {
            if j == i || self.chats[j].room == 0 { continue; }
            let need = if self.chats[j].answer.is_some() || self.chats[j].goal > 0 { self.wants(j) } else { stretch(self.chat(j).0.len().max(1)) };
            let room = need.min(self.chats[j].room);
            taken.push((self.chats[j].base, room));
        }
        taken.sort();
        let mut out = vec![];
        let mut at = 0;
        for (base, room) in taken.into_iter().chain([(self.ctx, 0)]) { if base > at { out.push((at, base)); } at = base + room; }
        out
    }
    /// The others keep only what they need up to where chat `i` begins now.
    fn cut(&mut self, i: usize) {
        let base = self.chats[i].base;
        for j in 0..self.chats.len() { if j != i && self.chats[j].room > 0 && self.chats[j].base < base { let c = &mut self.chats[j]; c.room = c.room.min(base - c.base); } }
    }
    /// Gives chat `i` a stretch of at least `need` positions. `settle` has made sure that there is room for all.
    fn grow_to(&mut self, i: usize, need: usize) {
        if self.chats[i].room >= need { return; }
        self.main.sync();
        let n = if self.chats[i].away.is_some() || self.chats[i].room == 0 { 0 } else { self.chat(i).0.len().next_multiple_of(16) };
        let gaps = self.gaps(i);
        let base = self.chats[i].base;
        // where it is, if that will do
        if let (true, Some(g)) = (n > 0, gaps.iter().find(|g| g.0 <= base && base + need <= g.1)) {
            self.chats[i].room = g.1 - base;
            return self.cut(i);
        }
        let best = gaps.iter().copied().max_by_key(|g| g.1 - g.0).unwrap_or((0, 0));
        // its own place counts as free: only without a copy, or if the new place lies apart from it or below
        if best.1 - best.0 >= need {
            let to = if best.0 == 0 { 0 } else { best.0 + (best.1 - best.0 - need) / 2 / STEP * STEP }; // the one before it has room to grow
            let to = if n > 0 && to > base && to < base + n { best.0 } else { to };
            if n == 0 || to <= base || to >= base + n {
                if n > 0 { self.shift(base, to, n); }
                (self.chats[i].base, self.chats[i].room) = (to, best.1 - to);
                self.cut(i);
                return self.tell(i);
            }
        }
        // the room is in pieces: this one goes to RAM, the others move together, and it comes back behind them
        let out = n > 0;
        if out { self.shelve(i); }
        let mut order: Vec<usize> = (0..self.chats.len()).filter(|&j| j != i && self.chats[j].room > 0).collect();
        order.sort_by_key(|&j| self.chats[j].base);
        let mut at = 0;
        for j in order {
            let len = self.chat(j).0.len();
            let keep = if self.chats[j].answer.is_some() || self.chats[j].goal > 0 { self.wants(j) } else { stretch(len.max(1)) };
            let from = self.chats[j].base;
            if from != at { self.shift(from, at, len.next_multiple_of(16)); self.chats[j].base = at; self.tell(j); }
            self.chats[j].room = keep;
            at += keep;
        }
        (self.chats[i].base, self.chats[i].room) = (at, self.ctx - at);
        assert!(self.ctx - at >= need, "no room for a chat that was promised some");
        self.tell(i);
        if out { self.unshelve(i); }
    }
    /// Takes a chat's stretch out of VRAM, in the middle of its answer. Everything else it has stays where it is.
    fn shelve(&mut self, i: usize) {
        self.select(i);
        self.main.sync();
        let n = self.tokens.len().next_multiple_of(16);
        let bytes = n * self.form.both() * FULL_LAYERS;
        self.make_park_room(bytes);
        let mut v = vec![0u8; bytes];
        self.whole(n, n, v.as_mut_ptr(), false);
        self.main.sync();
        self.chats[i].away = Some(v);
        self.chats[i].room = 0;
    }
    fn unshelve(&mut self, i: usize) {
        self.select(i);
        let Some(v) = self.chats[i].away.take() else { return };
        let n = self.tokens.len().next_multiple_of(16);
        self.whole(n, n, v.as_ptr() as *mut u8, true);
        self.main.sync();
    }
    /// The chat in slot `i` goes to RAM if there is room for it, and its slot is empty.
    fn empty(&mut self, i: usize) {
        self.select(i);
        if self.tokens.len() >= 2048 && self.opt.park > 0 { self.set_aside(0, None); }
        crate::run::Engine::reset(self);
        (self.chats[i].room, self.chats[i].plan) = (0, None);
    }
    /// See run.rs.
    pub(super) fn settle_chats(&mut self, busy: &[usize]) -> Vec<usize> {
        let (mut stay, mut sum) = (vec![], 0);
        for &i in busy {
            let b = self.wants(i);
            if !stay.is_empty() && sum + b > self.ctx { break; }
            sum += b;
            stay.push(i);
        }
        for &i in busy { if !stay.contains(&i) && self.chats[i].away.is_none() && self.chats[i].room > 0 { self.shelve(i); } }
        let mut idle: Vec<usize> = (0..self.chats.len()).filter(|i| !busy.contains(i) && self.chats[*i].room > 0).collect();
        idle.sort_by_key(|&i| self.chats[i].used);
        let mut all: usize = idle.iter().map(|&i| stretch(self.chat(i).0.len().max(1))).sum();
        for i in idle { if sum + all > self.ctx { all -= stretch(self.chat(i).0.len().max(1)); self.empty(i); } }
        for &i in &stay {
            let need = self.wants(i);
            self.grow_to(i, need);
            if self.chats[i].away.is_some() { self.unshelve(i); }
        }
        stay
    }

    /// Positions the present chat may use now.
    pub(super) fn room(&self) -> usize { self.chats[self.cur].room }
    /// Room for `n` tokens and a few more in the present chat, for those who use no `seat`.
    pub(super) fn fit(&mut self, n: usize) {
        if self.chats.len() == 1 || self.room() >= (n + AMPLE).min(self.ctx) { return; }
        let i = self.cur;
        self.chats[i].goal = n + AMPLE;
        self.settle_chats(&[i]);
        self.select(i);
        self.chats[i].goal = 0;
    }
    /// How far other chats begin like `ids`.
    pub(super) fn chats_common(&self, ids: &[u32]) -> Vec<usize> { self.chats.iter().map(|c| c.tokens.iter().zip(ids).take_while(|(a, b)| a == b).count()).collect() }
    pub(super) fn other_marks(&self) -> usize { self.chats.iter().map(|c| c.marks.len()).sum() }

    // ------------------------------------------------------------ who sits where
    /// How many tokens of `ids` a chat can keep.
    fn keeps(&self, i: usize, ids: &[u32]) -> usize {
        let (tokens, marks, held) = self.chat(i);
        let same = tokens.iter().zip(ids).take_while(|(a, b)| a == b).count().min(ids.len() - 1);
        if same.saturating_sub(WINDOW) >= held { same } else { marks.iter().map(|m| m.pos).filter(|&p| p <= same).max().unwrap_or(0) }
    }
    /// See run.rs.
    pub(super) fn seat_chat(&mut self, ids: &[u32], busy: &[usize]) -> Option<(usize, bool)> {
        let need = stretch(ids.len() + AMPLE).min(self.ctx);
        let taken: usize = busy.iter().map(|&i| self.wants(i)).sum();
        if !busy.is_empty() && taken + need > self.ctx { return None; }
        let free: Vec<usize> = (0..self.chats.len()).filter(|i| !busy.contains(i)).collect();
        // the slot whose chat goes on here, or an empty one, or the one that has been idle longest
        let on = free.iter().copied().filter(|&i| { let k = self.keeps(i, ids); k > 0 && k >= self.chat(i).0.len() / 4 * 3 }).max_by_key(|&i| self.keeps(i, ids));
        let i = on.or_else(|| free.iter().copied().find(|&i| self.chat(i).0.is_empty())).or_else(|| free.iter().copied().min_by_key(|&i| self.chats[i].used))?;
        // it may also be longer than what goes on from it, and too long for the room there is: then only the part that fits comes back
        if !self.chat(i).0.is_empty() && (on.is_none() || taken + self.wants(i) > self.ctx) { self.empty(i); }
        self.chats[i].goal = need;
        let stay = self.settle_chats(&[busy, &[i]].concat());
        assert!(stay.contains(&i), "no room for a chat that was promised some");
        self.select(i);
        self.chats[i].plan = None;
        let back = Engine::switch_to(self, ids);
        // another chat may begin the same way: agents often share their first thousands of tokens
        let here = self.keeps(i, ids);
        let other = (0..self.chats.len()).filter(|&j| j != i && self.chats[j].away.is_none() && self.chats[j].room > 0).filter_map(|j| {
            let (t, m, _) = self.chat(j);
            let same = t.iter().zip(ids).take_while(|(a, b)| a == b).count().min(ids.len() - 1);
            m.iter().rposition(|m| m.pos <= same).map(|k| (m[k].pos, j, k))
        }).max();
        if let Some((pos, j, k)) = other { if pos > here + 1024 { self.branch_off(pos, j, k); } }
        Some((i, back))
    }
    /// The present chat becomes a copy of chat `j` up to its checkpoint `k`, at `pos`.
    fn branch_off(&mut self, pos: usize, j: usize, k: usize) {
        let splits = std::mem::take(&mut self.splits);
        crate::run::Engine::reset(self);
        self.splits = splits;
        let (from, to) = (self.chats[j].base, self.chats[self.cur].base);
        let n = pos.next_multiple_of(16);
        for (part, size) in self.home.kv.iter().enumerate().filter(|x| full(x.0)).flat_map(|x| [(x.1.0, self.form.k), (x.1.1, self.form.v)]) { self.main.copy_d2d(part + (to * size) as Ptr, part + (from * size) as Ptr, n * size); }
        let main = self.main;
        self.window(&main, pos, self.chats[j].marks[k].buf, true);
        self.main.sync();
        self.tokens = self.chats[j].tokens[..pos].to_vec();
        self.held = (pos.saturating_sub(WINDOW), pos);
        let seen = self.chats[j].marks[k].seen;
        if let Some(f) = &mut self.flash { f.seen = (seen, pos); f.top = pos; }
        self.mark(true);
    }
    /// Another chat gives up a checkpoint, if one has more than two.
    pub(super) fn borrow_mark(&mut self) {
        let Some(c) = self.chats.iter_mut().filter(|c| c.marks.len() > 2).max_by_key(|c| c.marks.len()) else { return };
        let m = c.marks.remove(0);
        self.wait_copy(m.buf);
        self.spare.push(m.buf);
    }

    // ------------------------------------------------------------ chats for the SSD, see run.rs and keep.rs
    pub(super) fn known_chats(&self) -> Vec<&[u32]> { (0..self.chats.len()).map(|i| self.chat(i).0).chain(self.parked.iter().map(|p| &p.tokens[..])).collect() }
    pub(super) fn knows_of(&self, ids: &[u32]) -> usize {
        let slots = (0..self.chats.len()).filter(|&i| !self.chat(i).0.is_empty()).map(|i| self.keeps(i, ids));
        let newest = |p: &Parked| { let same = p.tokens.iter().zip(ids).take_while(|(a, b)| a == b).count().min(ids.len().saturating_sub(1)); p.marks.iter().map(|m| m.pos).filter(|&p| p <= same).max().unwrap_or(0) };
        slots.chain(self.parked.iter().map(newest)).max().unwrap_or(0)
    }
    /// Hands out the keys, or the values, of the first `room` positions of a block that sees everything.
    fn column(&self, layer: usize, values: bool, room: usize, out: &mut dyn FnMut(Piece) -> bool) -> bool {
        const PIECE: usize = 32 << 20;
        let (k, v) = (KV_POS * self.form.k, KV_POS * self.form.v);
        let (at, size, skip) = if values { (self.kv[layer].1, self.form.v, k) } else { (self.kv[layer].0, self.form.k, 0) };
        let card = |from: Ptr, n: usize, out: &mut dyn FnMut(Piece) -> bool| (0..n).step_by(PIECE).all(|i| {
            let mut b = vec![0u8; PIECE.min(n - i)];
            self.main.copy_d2h(b.as_mut_ptr(), from + i as Ptr, b.len());
            self.main.sync();
            out(Piece::Bytes(&b))
        });
        if self.win == 0 { return card(at, room * size, out); }
        (0..room.div_ceil(KV_POS)).all(|b| {
            let n = (room - b * KV_POS).min(KV_POS) * size;
            if b >= self.first { return card(at + ((b & self.win_mask as usize) * KV_POS * size) as Ptr, n, out); }
            let host = unsafe { std::slice::from_raw_parts(self.spill_host.add(full_index(layer) * self.spill_per_layer + b * (k + v) + skip), n) };
            out(Piece::Bytes(host))
        })
    }
    pub(super) fn hand_out_chat(&mut self, i: usize, out: &mut dyn FnMut(Piece) -> bool) -> Result<bool, String> {
        let (slots, each) = (self.chats.len(), self.held_bytes());
        let bytes = |p: *mut u8, n: usize| unsafe { std::slice::from_raw_parts(p, n) };
        if i >= slots {
            for m in &self.parked[i - slots].marks { self.clear_checkpoint_tail(m.pos, m.buf); }
            let p = &self.parked[i - slots];
            let size = p.tokens.len().next_multiple_of(16) * self.form.both() * FULL_LAYERS;
            let h = Head { tokens: p.tokens.clone(), marks: p.marks.iter().map(|m| (m.pos, m.base, m.seen)).collect(), bytes: size + p.marks.len() * each };
            return Ok(out(Piece::Head(&h)) && bytes(p.kv, size).chunks(32 << 20).all(|c| out(Piece::Bytes(c))) && p.marks.iter().all(|m| out(Piece::Bytes(bytes(m.buf, each)))));
        }
        Engine::select(self, i);
        self.mark(false); // its end
        let len = self.tokens.len();
        if len == 0 || self.marks.last().is_none_or(|m| m.pos != len) { return Err("this chat cannot be kept now".into()); }
        self.main.sync();
        if self.win > 0 { self.spill_copy.sync(); }
        self.wait_copies();
        let last = self.marks.len().saturating_sub(3);
        let keep: Vec<&Checkpoint> = self.marks.iter().enumerate().filter(|(i, m)| m.base || *i >= last).map(|x| x.1).collect();
        for m in &keep { self.clear_checkpoint_tail(m.pos, m.buf); }
        let room = len.next_multiple_of(16);
        let h = Head { tokens: self.tokens.clone(), marks: keep.iter().map(|m| (m.pos, m.base, m.seen)).collect(), bytes: room * self.form.both() * FULL_LAYERS + keep.len() * each };
        Ok(out(Piece::Head(&h)) && (0..LAYERS).filter(|&l| full(l)).all(|l| [false, true].into_iter().all(|v| self.column(l, v, room, out))) && keep.iter().all(|m| out(Piece::Bytes(bytes(m.buf, each)))))
    }
    pub(super) fn take_in_chat(&mut self, h: Head, read: &mut dyn FnMut(&mut [u8]) -> Result<(), String>) -> Result<(), String> {
        let (len, each) = (h.tokens.len(), self.held_bytes());
        let size = len.next_multiple_of(16) * self.form.both() * FULL_LAYERS;
        if len == 0 || h.bytes != size + h.marks.len() * each || h.marks.last().is_none_or(|m| m.0 != len) || h.marks.iter().any(|m| m.0 == 0 || m.2 > m.0) || h.marks.windows(2).any(|w| w[0].0 >= w[1].0) { return Err("the file does not fit this model".into()); }
        if len >= self.ctx { return Err(format!("the chat has {len} tokens, and {} is the longest possible now", self.ctx)); }
        if h.bytes > self.opt.park { return Err(format!("the chat takes {:.1} GiB, and --park allows {:.1} GiB of RAM for chats", h.bytes as f64 / (1u64 << 30) as f64, self.opt.park as f64 / (1u64 << 30) as f64)); }
        if !self.make_park_room(h.bytes) { return Err("there is no room in --park for this chat".into()); }
        let tail: Vec<usize> = h.marks.iter().map(|m| self.checkpoint_bytes(m.0)).collect();
        let mut p = Parked { tokens: h.tokens, kv: hip::try_host_alloc(size, false)?, cap: size, marks: vec![], used: 0 };
        let mut all = || -> Result<(), String> {
            read(unsafe { std::slice::from_raw_parts_mut(p.kv, size) })?;
            for (m, &used) in h.marks.iter().zip(&tail) {
                let buf = hip::try_host_alloc(each, false)?;
                p.marks.push(Checkpoint { pos: m.0, buf, base: m.1, seen: m.2 });
                read(unsafe { std::slice::from_raw_parts_mut(buf, each) })?;
                if used < each { unsafe { std::ptr::write_bytes(buf.add(used), 0, each - used); } }
            }
            Ok(())
        };
        if let Err(e) = all() { self.forget(p); return Err(e); }
        while let Some(i) = self.parked.iter().position(|x| p.tokens.starts_with(&x.tokens)) { let x = self.parked.remove(i); self.forget(x); }
        self.clock += 1;
        p.used = self.clock;
        self.parked.push(p);
        Ok(())
    }

    // ------------------------------------------------------------ writing
    pub(super) fn begin_answer(&mut self, first: u32, max: usize, sp: &Sampling) {
        let w = self.writing(first, max, sp);
        let c = &mut self.chats[self.cur];
        (c.answer, c.goal, c.plan) = (Some(w), 0, None);
    }
    pub(super) fn finish_answer(&mut self, slot: usize) -> Told {
        if self.chats[slot].away.take().is_some() { self.select(slot); crate::run::Engine::reset(self); } // stopped while its context was in RAM
        let c = &mut self.chats[slot];
        (c.goal, c.used, c.plan) = (0, Instant::now(), None);
        c.answer.take().map(|w| w.told).unwrap_or_default()
    }
    pub(super) fn paused(&self) -> bool { self.pause.as_ref().is_some_and(|p| p.load(Relaxed)) }
    /// See run.rs.
    pub(super) fn write_all(&mut self, pens: &mut [Pen]) {
        let [one] = pens else { return self.together(pens) };
        self.select(one.slot);
        self.chats[one.slot].plan = None;
        let mut w = self.chats[one.slot].answer.take().expect("begin comes first");
        self.go_on(&mut w, one.rules.as_deref_mut(), one.f);
        one.over = w.over;
        self.chats[one.slot].answer = Some(w);
    }
    /// The present chat's guess of the draft model, from the place on where it has come true so far.
    fn from_plan(&self, deep: usize, room: usize) -> Vec<(u32, usize)> { let at = self.chats[self.cur].plan.unwrap(); self.branches(at, deep, room, false) }
    /// How sure the draft model was of the next token when it made its last guess.
    fn surest(&self, at: (usize, usize)) -> f32 {
        if at.0 + 1 >= BLOCK { return 0.0; }
        let f = self.flash.as_ref().unwrap();
        let row = unsafe { std::slice::from_raw_parts(f.scores.add((at.0 + 1) * RANK + at.1 * 16), 16) };
        let top = row.iter().fold(f32::MIN, |a, &x| a.max(x));
        1.0 / row.iter().map(|&x| ((x - top) * FLAT).exp()).sum::<f32>()
    }
    /// The next token: does the last guess of the draft model still hold?
    fn walk(&mut self, tok: u32) {
        let Some((d, _)) = self.chats[self.cur].plan else { return };
        let f = self.flash.as_ref().unwrap();
        self.chats[self.cur].plan = if d + 1 < BLOCK { (0..16).find(|&j| unsafe { *f.best.add((d + 1) * 16 + j) } == tok).map(|j| (d + 1, j)) } else { None };
    }
    /// Passes that serve all these chats at once, until one is over, needs more memory, or `pause` is set.
    fn together(&mut self, pens: &mut [Pen]) {
        let who: Vec<usize> = pens.iter().map(|p| p.slot).collect();
        let n_chats = who.len();
        let full_up = |e: &Engine, i: usize| e.chat(i).0.len() + WIDEST > e.chats[i].room;
        for (p, &i) in pens.iter_mut().zip(&who) { if self.chat(i).0.len() + WIDEST >= self.ctx { p.over = true; return; } }
        let mut work: Vec<Writing> = who.iter().map(|&i| self.chats[i].answer.take().expect("begin comes first")).collect();
        let copies = if self.opt.guess == 0 { 0 } else { self.opt.copy.min(WIDEST - 1) };
        let drafts = self.flash.is_some() && self.opt.guess > 0;
        // How sure the draft model must have been of the next token for the rest of its last guess to be used instead of a new one. A new one
        // takes 4 ms whatever comes of it, and with few rows for each chat less can.
        let still = (1.6 / n_chats as f32).min(0.8);
        let mut over = false;
        let mut turn = 0;
        while !over && !who.iter().any(|&i| full_up(self, i)) && (turn == 0 || !self.paused()) {
            let (began, way) = (Instant::now(), if drafts { self.pays[n_chats].next() } else { 0 });
            // what each chat probably goes on with; the draft model's guesses are queued for all before the first is needed
            let mut said: Vec<(Vec<u32>, Vec<(u32, usize)>, usize)> = vec![]; // from the text; the guesses; rows
            let mut ask = vec![];
            for (j, w) in work.iter().enumerate() {
                self.select(who[j]);
                let share = WIDEST / n_chats + ((j + turn) % n_chats < WIDEST % n_chats) as usize;
                let room = share.min(room_to_step(self.tokens.len())).min(w.left);
                let text: Vec<u32> = if copies > 0 { self.look.guess(copies.min(room - 1)).into_iter().take_while(|&t| word(t) == t).collect() } else { vec![] };
                let copied = !text.is_empty() && self.look.rate[self.look.class] > if way == 1 { 0.8 } else { 0.3 };
                let mut guess = vec![];
                if copied { guess = text.iter().copied().zip(0..).collect(); }
                else if way == 1 && room > 1 {
                    if self.chats[who[j]].plan.is_some_and(|at| self.surest(at) >= still) { guess = self.from_plan(w.left - 1, room); }
                    else { self.sketch(w.input); ask.push((j, self.flash.as_ref().unwrap().seq)); }
                }
                said.push((text, guess, room));
            }
            for &(j, seq) in &ask {
                self.select(who[j]);
                self.sketched(seq);
                self.chats[who[j]].plan = Some((0, 0));
                said[j].1 = self.from_plan(work[j].left - 1, said[j].2);
            }
            // the rows
            let (mut parts, mut ids, mut us, mut adjust): (Vec<Part>, Vec<u32>, Vec<f32>, Vec<usize>) = Default::default();
            for (j, w) in work.iter_mut().enumerate() {
                let (slot, guess) = (who[j], &said[j].1);
                let (tree, at, pos) = (Tree::of(guess), ids.len(), self.chat(slot).0.len());
                ids.extend(std::iter::once(w.input).chain(guess.iter().map(|g| g.0)));
                let n = ids.len() - at;
                us.extend((0..n).map(|t| uniform(w.sp.seed, pos + tree.deep(t))));
                self.lists(w, &tree, &ids[at..], at, &mut adjust);
                parts.push(Part { slot, base: self.chats[slot].base, at, pos, n, tree });
            }
            self.pass_all(&parts, &ids);
            let mut j = 0;
            while j < n_chats { // chats with the same settings share the launches
                let (sp, a) = (work[j].sp, parts[j].at);
                while j < n_chats && same_draw(&work[j].sp, &sp) { j += 1; }
                let b = parts.get(j).map_or(ids.len(), |p| p.at);
                self.draw(a, b - a, &sp, &us[a..b], if adjust.is_empty() { &[] } else { &adjust[a..b] });
            }
            self.main.hand_over(self.ev[3]);
            if drafts { self.remember_all(&parts, ids.len()); self.main.hand_over(self.ev[3]); }
            // what came of it
            let mut news = 0;
            for (j, pen) in pens.iter_mut().enumerate() {
                self.select(who[j]);
                let (w, part, (text, guess, _)) = (&mut work[j], &parts[j], &said[j]);
                self.wrote(part.pos, part.n);
                let used = self.take(w, guess, &part.tree, part.at, part.pos, &us, text, pen.rules.as_deref_mut(), pen.f, ids.len() - 1);
                (w.told.passes, w.told.guesses, w.told.right) = (w.told.passes + 1, w.told.guesses + guess.len() as u64, w.told.right + used as u64 - 1);
                news += used;
                w.over |= self.tokens.len() + WIDEST >= self.ctx;
                pen.over = w.over;
                over |= w.over;
            }
            self.stats.passes += 1;
            if turn > 0 && drafts { self.pays[n_chats].learn(way, news, (began.elapsed().as_secs_f32() * 1000.0).min(400.0)); }
            turn += 1;
        }
        self.main.sync();
        for (&i, w) in who.iter().zip(work) { self.chats[i].answer = Some(w); }
    }
    /// Takes what the model drew after the guesses of the present chat, whose rows begin at `at`; `last` is the last one of the pass. How many tokens there are now.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn take(&mut self, w: &mut Writing, guess: &[(u32, usize)], tree: &Tree, at: usize, pos: usize, us: &[f32], text: &[u32], mut rules: Option<&mut Rules>, f: &mut dyn FnMut(u32) -> bool, last: usize) -> usize {
        let (mut used, mut news, mut rows, mut t) = (0, vec![], vec![], 0);
        loop {
            let drawn = self.drawn(at + t);
            let tok = match drawn { Some(x) if rules.as_mut().is_none_or(|r| r.allows(x)) => x, _ => {
                let mut l = self.row(at + t);
                if let Some(r) = &mut rules { r.mask(&mut l); }
                pick(&l, &w.sp, if drawn.is_some() { uniform(w.sp.seed ^ 0xA5A5_5A5A_C3C3_3C3C, pos + tree.deep(t)) } else { us[at + t] })
            } };
            if let Some(r) = &mut rules { r.take(tok); }
            if let Some(r) = &mut w.repeats { r.push(tok); }
            self.tokens.push(w.input);
            rows.push(t);
            (used, w.left, w.input) = (used + 1, w.left - 1, tok);
            self.look.push(tok);
            self.walk(tok);
            news.push(tok);
            let right = guess.iter().position(|&g| g == (tok, t)).map(|i| i + 1);
            if !f(tok) || w.left == 0 { w.over = true; }
            if let (true, Some(row)) = (w.over, right) { self.tokens.push(tok); rows.push(row); } // already processed
            match right { Some(row) if !w.over => t = row, _ => break }
        }
        self.drawn(last); // the whole pass must be over before its buffers are used again
        self.settle(pos, &rows);
        self.look.learn(text, &news);
        self.stats.guesses += guess.len() as u64;
        self.stats.right += used as u64 - 1;
        used
    }
    /// What the penalties change, for each row as if the guesses before it were right; if one is not, nothing after it counts.
    pub(super) fn lists(&mut self, w: &mut Writing, tree: &Tree, ids: &[u32], at: usize, adjust: &mut Vec<usize>) {
        let Some(r) = &mut w.repeats else { if !adjust.is_empty() { adjust.resize(at + ids.len(), 0); } return };
        if self.h_adjust.is_null() { self.h_adjust = hip::host_alloc(WIDEST * PENALIZED * 8, true) as _; }
        adjust.resize(at, 0);
        for t in 0..ids.len() {
            for d in 1..=tree.deep(t) { r.push(ids[(tree.way[t] >> (4 * d) & 15) as usize]); }
            adjust.push(r.list(unsafe { std::slice::from_raw_parts_mut(self.h_adjust.add((at + t) * PENALIZED), PENALIZED) }));
            for _ in 0..tree.deep(t) { r.pop(); }
        }
    }

    // ------------------------------------------------------------ the pass
    /// Queues a pass over the tokens of several chats, up to the scores.
    fn pass_all(&mut self, parts: &[Part], ids: &[u32]) {
        let at = unsafe { self.h_ids.add(self.ctx) };
        for (i, &id) in ids.iter().enumerate() { unsafe { *at.add(i) = word(id) }; }
        for p in parts { self.protect_ring(p.pos, p.n); }
        self.graph(p(at), 0, ids.len(), false, false, Some(parts));
        self.head_ready(self.sc.x, ids.len());
        self.step = self.step.wrapping_add(1).max(1);
    }
    /// Attention of a layer in such a pass. `a`: as for one chat, but for what the chats have of their own.
    pub(super) fn look_all(&self, a: &Attn, layer: usize, n: usize, parts: &[Part]) {
        let (s, k) = (&self.main, &self.joint);
        let mut j = Joint { a: Attn { t: n as i32, k: self.home.kv[layer].0, v: self.home.kv[layer].1, ..*a }, pos: [0; WIDEST], first: [0; WIDEST], at: [0; WIDEST], row: [0; WIDEST], parts: [0; WIDEST] };
        j.a.tree.on = 1;
        let mut shares = 0; // of the result, before a chat's own
        for p in parts {
            let units = if full(layer) { (p.pos + p.n - 1) / unit(p.pos) + 1 } else { PARTS };
            for t in 0..p.n {
                let r = p.at + t;
                (j.pos[r], j.row[r], j.first[r]) = (p.pos as i32, t as u8, (p.slot * self.ring) as i32);
                (j.a.tree.way[r], j.a.tree.depth[r]) = (p.tree.way[t], p.tree.depth[t]);
                (j.at[r], j.parts[r]) = ((shares + t * units) as i32, units as u8);
            }
            shares += p.n * units;
        }
        debug_assert!(shares <= BATCH * PARTS);
        if !full(layer) {
            s.launch(k.prep, ((HEADS + KEYH) as u32, n as u32), 128, &j);
            s.launch(k.flash, ((HEADS / 8 * PARTS) as u32, n as u32), 64, &j);
            return s.launch(k.sum, (HEADS as u32, n as u32), 128, &j);
        }
        // the ones that see everything: each chat looks at its own stretch, with the kernels for one
        let long = self.less.as_ref().map_or(self.k.a_long, |l| l.long);
        for p in parts {
            let (unit, share) = (unit(p.pos), j.at[p.at] as usize);
            let a = Attn {
                y: a.y + (p.at * QKGV * 4) as Ptr, q: a.q + (p.at * ATT * 4) as Ptr, part: a.part + (share * ATT * 4) as Ptr, dots: a.dots + (share * HEADS * 8) as Ptr,
                k: self.home.kv[layer].0 + (p.base * self.form.k) as Ptr, v: self.home.kv[layer].1 + (p.base * self.form.v) as Ptr, pos: p.pos as i32, window: unit as i32, t: p.n as i32, tree: p.tree, ..*a };
            s.launch(self.prep(layer), ((HEADS + KEYH) as u32, p.n as u32), 128, &Attn { window: 1 << 30, ..a });
            let (whole, all) = (p.pos / unit, (p.pos + p.n - 1) / unit + 1);
            s.launch(long, ((HEADS / 8) as u32 * (whole as u32 * groups(p.n, 4) + ((all - whole) * p.n) as u32), 1), 128, &a);
        }
        s.launch(if self.less.is_some() { k.sum_back } else { k.sum }, (HEADS as u32, n as u32), 128, &j);
    }
    /// `remember` for such a pass: the products for all rows together.
    fn remember_all(&mut self, parts: &[Part], n: usize) {
        for p in parts {
            self.select(p.slot);
            let f = self.flash.as_mut().unwrap();
            if p.pos > f.seen.1 || p.pos < f.seen.0 { f.seen.0 = p.pos; }
            f.seen.1 = p.pos + p.n;
            f.top = f.top.max(p.pos + p.n);
        }
        let (f, s, sc) = (self.flash.as_ref().unwrap(), &self.main, &self.sc);
        let q4 = f.d.layers[0].kv.ty == crate::gguf::Q4_K;
        self.draft_mul(&f.d.fc, f.taps, 0, sc.y, n, 1.0);
        s.launch(self.k.m_turn, (n as u32, 1), 256, &Turn { y: 0, wy: 0, h: sc.y, wx: f.d.seen_norm, x: sc.x, sx: if q4 { sc.sx } else { 0 }, tap: 0, parts: 1 });
        for (i, l) in f.d.layers.iter().enumerate() {
            self.draft_mul(&l.kv, sc.x, if q4 { sc.sx } else { 0 }, sc.y, n, 1.0);
            for p in parts {
                let ring = (p.slot * self.ring * DSLOT) as Ptr;
                let a = self.look_args(f, i, p.pos, 0);
                s.launch(self.k.f_prep, ((DKEYS / HD) as u32, p.n as u32), 128, &Look { y: sc.y + (p.at * 2 * DKEYS * 4) as Ptr, k: self.home.draft[i].0 + ring, v: self.home.draft[i].1 + ring, stride: 2 * DKEYS as i32, heads: 0, tree: p.tree.on, depth: p.tree.depth, ..a });
            }
        }
    }
    /// Does a token that shares its pass with other chats get the same bits as alone? Every chat repeats its last tokens.
    pub(super) fn compare_chats(&mut self) -> Result<String, String> {
        let who: Vec<usize> = (0..self.chats.len()).filter(|&i| self.chat(i).0.len() > 8 && self.chats[i].room > 0).collect();
        if who.len() < 2 { return Ok("no other chats".into()); }
        let each = (WIDEST / who.len()).min(7);
        let (mut want, mut parts, mut ids) = (vec![], vec![], vec![]);
        for &i in &who {
            self.select(i);
            let pos = self.tokens.len() - each;
            if room_to_step(pos) < each { return Ok("a chat is at a place where a pass has to end".into()); }
            let line = self.tokens[pos..].to_vec();
            self.tokens.truncate(pos);
            Engine::pass(self, &line, None, true);
            for t in 0..each { want.push(self.row(t)); }
            self.tokens.extend(&line);
            parts.push(Part { slot: i, base: self.chats[i].base, at: ids.len(), pos, n: each, tree: LINE_ON });
            ids.extend(line);
        }
        self.pass_all(&parts, &ids);
        let bad = (0..ids.len()).filter(|&t| self.row(t).iter().zip(&want[t]).any(|(a, b)| a.to_bits() != b.to_bits())).count();
        self.main.sync();
        if bad == 0 { Ok(format!("{} chats in one pass: identical to the last bit", who.len())) } else { Err(format!("{bad} of {} tokens differ in a pass with other chats", ids.len())) }
    }
}
/// One token after the other, written as branches.
const LINE_ON: Tree = {
    let mut a = Tree { way: [0; WIDEST], depth: [0; WIDEST], on: 1, pad: 0 };
    let mut i = 1;
    while i < WIDEST { a.depth[i] = i as u8; a.way[i] = a.way[i - 1] | (i as u64) << (4 * i); i += 1; }
    a
};
