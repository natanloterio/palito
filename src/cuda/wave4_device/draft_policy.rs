//! Which drafter to use, from measured speed: each drafting strategy ("arm") and
//! plain decoding are measured in turn, the fastest is kept, and all are probed
//! again from time to time. Drafting wins on predictable text with every weight
//! in VRAM and loses when the verification of several tokens reads many experts
//! from host memory, or when the drafts are rarely accepted.

/// Sampling calls measured for each arm and for plain decoding.
const PROBE_CALLS: u32 = 12;
/// Calls run with the winner before every arm is measured again; each time plain
/// decoding wins again the window doubles, up to `MAX_EXPLOIT_CALLS`.
const EXPLOIT_CALLS: u32 = 256;
const MAX_EXPLOIT_CALLS: u32 = 4096;
/// Windows of `PROBE_CALLS` in a row that a drafting arm must lose before it
/// stops: one window is too noisy, and a lucky plain probe would stop it on good text.
const LOSING_WINDOWS: u32 = 2;
/// A gap longer than this between two calls is a new request, not decode time.
const MAX_GAP_NS: u64 = 1_000_000_000;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Phase {
    /// Measuring drafting arm `i`.
    ProbeArm(usize),
    ProbePlain,
    /// Running the winner: `Some(arm)` or plain decoding.
    Exploit(Option<usize>),
}

#[derive(Clone, Debug)]
pub(super) struct DraftPolicy {
    arms: usize,
    phase: Phase,
    calls: u32,
    tokens: u64,
    ns: u64,
    arm_rates: Vec<f64>,
    plain_rate: f64,
    exploit_calls: u32,
    window_calls: u32,
    window_tokens: u64,
    window_ns: u64,
    losing_windows: u32,
}

impl DraftPolicy {
    /// A policy over `arms` drafting strategies (at least one) and plain decoding.
    pub(super) fn new(arms: usize) -> Self {
        let arms = arms.max(1);
        Self {
            arms,
            phase: Phase::ProbeArm(0),
            calls: 0,
            tokens: 0,
            ns: 0,
            arm_rates: vec![0.0; arms],
            plain_rate: 0.0,
            exploit_calls: EXPLOIT_CALLS,
            window_calls: 0,
            window_tokens: 0,
            window_ns: 0,
            losing_windows: 0,
        }
    }

    /// The drafting arm the next sampling call uses, or None for plain decoding.
    pub(super) fn arm(&self) -> Option<usize> {
        match self.phase {
            Phase::ProbeArm(i) => Some(i),
            Phase::ProbePlain => None,
            Phase::Exploit(arm) => arm,
        }
    }

    /// True while measuring a drafting arm or plain decoding.
    pub(super) fn is_probing(&self) -> bool {
        matches!(self.phase, Phase::ProbeArm(_) | Phase::ProbePlain)
    }

    /// One sampling call: `tokens` emitted in `elapsed_ns` since the previous call ended.
    pub(super) fn record(&mut self, tokens: usize, elapsed_ns: u64) {
        self.calls += 1;
        self.window_calls += 1;
        if elapsed_ns > 0 && elapsed_ns <= MAX_GAP_NS {
            self.tokens += tokens as u64;
            self.ns += elapsed_ns;
            self.window_tokens += tokens as u64;
            self.window_ns += elapsed_ns;
        }
        match self.phase {
            Phase::ProbeArm(i) if self.calls >= PROBE_CALLS => {
                self.arm_rates[i] = self.rate();
                if i + 1 < self.arms {
                    self.next(Phase::ProbeArm(i + 1));
                } else {
                    self.next(Phase::ProbePlain);
                }
            }
            Phase::ProbePlain if self.calls >= PROBE_CALLS => {
                self.plain_rate = self.rate();
                let best = (0..self.arms)
                    .max_by(|&a, &b| self.arm_rates[a].total_cmp(&self.arm_rates[b]))
                    .expect("at least one arm");
                // A plain probe that measured nothing (idle gaps only) does not stop drafting.
                let drafts = self.ns == 0 || self.arm_rates[best] >= self.plain_rate;
                self.exploit_calls = if drafts {
                    EXPLOIT_CALLS
                } else {
                    (self.exploit_calls * 2).min(MAX_EXPLOIT_CALLS)
                };
                self.next(Phase::Exploit(drafts.then_some(best)));
            }
            Phase::Exploit(Some(_))
                if self.window_calls >= PROBE_CALLS || self.calls >= self.exploit_calls =>
            {
                // Drafting is watched while it runs: text that stops being
                // predictable makes it lose, and then plain decoding takes over.
                let losing = self.window_calls >= PROBE_CALLS
                    && self.window_ns > 0
                    && self.window_rate() < self.plain_rate;
                self.window_calls = 0;
                self.window_tokens = 0;
                self.window_ns = 0;
                self.losing_windows = if losing { self.losing_windows + 1 } else { 0 };
                if self.losing_windows >= LOSING_WINDOWS {
                    self.exploit_calls = (self.exploit_calls * 2).min(MAX_EXPLOIT_CALLS);
                    self.next(Phase::Exploit(None));
                } else if self.calls >= self.exploit_calls {
                    // Only plain decoding is measured again; the arms keep their rates
                    // unless plain decoding now wins.
                    self.next(Phase::ProbePlain);
                }
            }
            Phase::Exploit(None) if self.calls >= self.exploit_calls => {
                self.next(Phase::ProbeArm(0))
            }
            _ => {}
        }
    }

    fn rate(&self) -> f64 {
        self.tokens as f64 / self.ns.max(1) as f64
    }

    fn window_rate(&self) -> f64 {
        self.window_tokens as f64 / self.window_ns.max(1) as f64
    }

    fn next(&mut self, phase: Phase) {
        self.phase = phase;
        self.losing_windows = 0;
        self.calls = 0;
        self.window_calls = 0;
        self.window_tokens = 0;
        self.window_ns = 0;
        self.tokens = 0;
        self.ns = 0;
    }
}

/// Compare actual verification widths `1..=4`. A deeper proposal earns a token only
/// when every preceding proposal matches, even if its own confidence is high
/// (mirrors Atomic `engine/src/poly/mtp_window.hpp`, smoothed against noisy probes
/// and `w=1` lockouts).
#[derive(Clone, Debug, Default)]
pub(super) struct MtpWindow {
    samples: [MtpSample; 5],
    acceptance: [MtpAcceptance; 3],
    step: u64,
    last_pos: Option<usize>,
}

#[derive(Clone, Copy, Debug, Default)]
struct MtpSample {
    rows: f64,
    ms: f64,
    rounds: f64,
    count: u64,
    last: u64,
}

#[derive(Clone, Copy, Debug, Default)]
struct MtpAcceptance {
    trials: f64,
    hits: f64,
    predicted: f64,
}

impl MtpAcceptance {
    fn mean(&self) -> f64 {
        (self.hits + 2.0) / (self.trials + 3.0)
    }

    fn calibrated(&self, p: f64) -> f64 {
        (p * (self.hits + 4.0) / (self.predicted + 4.0)).clamp(0.0, 1.0)
    }
}

impl MtpWindow {
    pub(super) fn new() -> Self {
        Self::default()
    }

    /// Clear prompt-specific acceptance history and tracked position when a slot
    /// is reset for a new request, keeping the measured hardware cost curve.
    pub(super) fn reset_acceptance(&mut self) {
        self.acceptance = [MtpAcceptance::default(); 3];
        self.last_pos = None;
    }

    /// Track the slot's token position so a new request (position drop) resets
    /// prompt-specific acceptance while keeping the measured hardware cost curve.
    pub(super) fn on_position(&mut self, pos: usize) {
        if self.last_pos.is_some_and(|prev| pos < prev) {
            self.reset_acceptance();
        }
        self.last_pos = Some(pos);
    }

    fn cost(&self, w: usize) -> f64 {
        let s = &self.samples[w];
        if s.rounds > 0.0 {
            s.ms / s.rounds
        } else {
            0.0
        }
    }

    fn has_cost(&self, w: usize) -> bool {
        let s = &self.samples[w];
        s.count >= 1 && s.rounds > 0.0 && s.ms > 0.0
    }

    pub(super) fn rate(&self, w: usize) -> f64 {
        let s = &self.samples[w];
        if s.ms > 0.0 {
            1000.0 * s.rows / s.ms
        } else {
            0.0
        }
    }

    /// Expected tokens/s for width `w` using smoothed per-depth acceptance and
    /// measured cost, avoiding lockouts from a single unlucky rejection.
    fn expected_rate(&self, w: usize) -> f64 {
        let c = self.cost(w);
        if c <= 0.0 {
            return 0.0;
        }
        let mut rows = 1.0f64;
        let mut prefix = 1.0f64;
        for a in self.acceptance.iter().take(w.saturating_sub(1)) {
            prefix *= a.mean();
            rows += prefix;
        }
        1000.0 * rows / c
    }

    /// Smoothed marginal cost per extra verify row from `width` to `width + 1`,
    /// blending the adjacent difference with the weighted pooled slope across
    /// `2..=4` and clamping against single-probe spikes.
    fn marginal_cost(&self, width: usize) -> f64 {
        let c2 = self.cost(2);
        if c2 <= 0.0 {
            return 0.0;
        }
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for lo in 2..=3usize {
            for hi in (lo + 1)..=4usize {
                if self.has_cost(lo) && self.has_cost(hi) {
                    let wt = self.samples[lo].rounds.min(self.samples[hi].rounds);
                    let slope = (self.cost(hi) - self.cost(lo)) / (hi - lo) as f64;
                    num += wt * slope;
                    den += wt;
                }
            }
        }
        let raw = if self.has_cost(width) && self.has_cost(width + 1) {
            Some(self.cost(width + 1) - self.cost(width))
        } else {
            None
        };
        let est = match (raw, den > 0.0) {
            (Some(r), true) => 0.5 * r + 0.5 * (num / den),
            (Some(r), false) => r,
            (None, true) => num / den,
            (None, false) => 0.25 * c2,
        };
        est.clamp(0.05 * c2, 0.65 * c2)
    }

    /// Zero lets confidence decide. Warms up `2..=limit` before `1`, refreshes
    /// stale draft widths faster than before so a noisy spike cannot lock out
    /// `w=3`/`w=4`, and only probes `w=1` rarely unless drafting acceptance is weak.
    pub(super) fn probe(&self, limit: usize) -> usize {
        if limit < 2 {
            return 1;
        }
        let limit = limit.min(4);
        for w in 2..=limit {
            if self.samples[w].count < 2 {
                return w;
            }
        }
        let s1 = &self.samples[1];
        if s1.count < 2 {
            return 1;
        }
        let mut oldest = 2usize;
        for w in 3..=limit {
            if self.samples[w].last < self.samples[oldest].last {
                oldest = w;
            }
        }
        let drafting = self.start(false);
        let interval = if limit <= 2 || !drafting { 24 } else { 48 };
        if self.step.saturating_sub(self.samples[oldest].last) >= interval {
            return oldest;
        }
        let w1_interval = if self.acceptance[0].mean() < 0.55 || !drafting {
            48
        } else {
            256
        };
        if self.step.saturating_sub(s1.last) >= w1_interval {
            return 1;
        }
        0
    }

    pub(super) fn start(&self, ready: bool) -> bool {
        if ready || !self.has_cost(1) || !self.has_cost(2) {
            return true;
        }
        self.rate(1) <= 1.03 * self.expected_rate(2)
    }

    /// Decide before paying for the next draft. Its confidence is unknown,
    /// so use its acceptance conditional on reaching that depth.
    pub(super) fn extend(&self, width: usize, p: &[f32]) -> bool {
        if !(2..=3).contains(&width) {
            return false;
        }
        let mut prefix = 1.0f64;
        let mut rows = 1.0f64;
        for (i, &pi) in p.iter().take(width - 1).enumerate() {
            prefix *= self.acceptance[i].calibrated(pi as f64);
            rows += prefix;
        }
        let gain = prefix * self.acceptance[width - 1].mean();
        let current = self.cost(width);
        let extra = self.marginal_cost(width);
        gain * current > rows * extra
    }

    pub(super) fn observe(
        &mut self,
        width: usize,
        committed: usize,
        p: &[f32],
        ms: f64,
        recorded: bool,
    ) {
        if recorded || !(ms > 0.0) || !ms.is_finite() || !(1..=4).contains(&width) {
            return;
        }
        for s in &mut self.samples {
            s.rows *= 0.97;
            s.ms *= 0.97;
            s.rounds *= 0.97;
        }
        self.step += 1;
        let s = &mut self.samples[width];
        s.rows += committed as f64;
        s.ms += ms;
        s.rounds += 1.0;
        s.count += 1;
        s.last = self.step;
        // The first mismatch is a rejection. Later proposals were never
        // independently checked and provide no conditional hit evidence.
        for (i, &pi) in p
            .iter()
            .enumerate()
            .take((width - 1).min(committed).min(self.acceptance.len()))
        {
            let a = &mut self.acceptance[i];
            a.trials = 0.94 * a.trials + 1.0;
            a.hits = 0.94 * a.hits + if i + 1 < committed { 1.0 } else { 0.0 };
            a.predicted = 0.94 * a.predicted + pi as f64;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{DraftPolicy, EXPLOIT_CALLS, LOSING_WINDOWS, MtpWindow, PROBE_CALLS};

    /// Runs `calls` sampling calls; arm `i` emits `arm_tokens[i]` tokens in
    /// `arm_ns[i]`, plain decoding 1 token in `plain_ns`.
    fn run(p: &mut DraftPolicy, calls: u32, arm_tokens: &[usize], arm_ns: &[u64], plain_ns: u64) {
        for _ in 0..calls {
            match p.arm() {
                Some(i) => p.record(arm_tokens[i], arm_ns[i]),
                None => p.record(1, plain_ns),
            }
        }
    }

    fn run1(p: &mut DraftPolicy, calls: u32, spec_ns: u64, plain_ns: u64) {
        run(p, calls, &[3], &[spec_ns], plain_ns);
    }

    #[test]
    fn keeps_drafting_when_it_is_faster() {
        let mut p = DraftPolicy::new(1);
        // 3 tokens in 9 ms beats 1 token in 5 ms.
        run1(&mut p, 2 * PROBE_CALLS, 9_000_000, 5_000_000);
        assert_eq!(p.arm(), Some(0));
    }

    #[test]
    fn stops_drafting_when_it_loses_and_probes_again_later() {
        let mut p = DraftPolicy::new(1);
        // 3 tokens in 20 ms loses to 1 token in 5 ms.
        run1(&mut p, 2 * PROBE_CALLS, 20_000_000, 5_000_000);
        assert_eq!(p.arm(), None);
        run1(&mut p, 2 * EXPLOIT_CALLS - 1, 20_000_000, 5_000_000);
        assert_eq!(p.arm(), None, "the window doubled after drafting lost");
        run1(&mut p, 1, 20_000_000, 5_000_000);
        assert_eq!(p.arm(), Some(0), "probes drafting again after the exploit window");
    }

    #[test]
    fn drops_drafting_as_soon_as_the_text_stops_being_predictable() {
        let mut p = DraftPolicy::new(1);
        run1(&mut p, 2 * PROBE_CALLS, 9_000_000, 5_000_000);
        assert_eq!(p.arm(), Some(0));
        // The next request is prose: drafting now gets 1 token per 6 ms.
        run(&mut p, LOSING_WINDOWS * PROBE_CALLS, &[1], &[6_000_000], 5_000_000);
        assert_eq!(p.arm(), None, "two windows of losing drafts are enough to stop");
    }

    #[test]
    fn one_noisy_window_does_not_stop_drafting() {
        let mut p = DraftPolicy::new(1);
        run1(&mut p, 2 * PROBE_CALLS, 9_000_000, 5_000_000);
        for _ in 0..PROBE_CALLS {
            p.record(1, 6_000_000);
        }
        assert_eq!(p.arm(), Some(0));
        run1(&mut p, PROBE_CALLS, 9_000_000, 5_000_000);
        assert_eq!(p.arm(), Some(0), "a winning window clears the losing one");
    }

    #[test]
    fn keeps_drafting_past_the_window_while_it_still_wins() {
        let mut p = DraftPolicy::new(1);
        run1(&mut p, 2 * PROBE_CALLS + EXPLOIT_CALLS, 9_000_000, 5_000_000);
        // At the end of the window only plain decoding is measured again.
        assert_eq!(p.arm(), None, "re-measures plain decoding after the window");
        run1(&mut p, PROBE_CALLS, 9_000_000, 5_000_000);
        assert_eq!(p.arm(), Some(0));
    }

    #[test]
    fn long_gaps_are_not_counted() {
        let mut p = DraftPolicy::new(1);
        for _ in 0..PROBE_CALLS {
            p.record(3, 60_000_000_000);
        }
        for _ in 0..PROBE_CALLS {
            p.record(1, 5_000_000);
        }
        assert_eq!(p.arm(), None, "a drafting probe with only idle gaps measures nothing");
    }

    #[test]
    fn picks_the_fastest_of_several_arms() {
        let mut p = DraftPolicy::new(2);
        // Arm 0: 2 tokens in 9 ms; arm 1: 3 tokens in 9 ms; plain: 1 in 5 ms.
        run(&mut p, 3 * PROBE_CALLS, &[2, 3], &[9_000_000, 9_000_000], 5_000_000);
        assert_eq!(p.arm(), Some(1));
    }

    #[test]
    fn plain_wins_when_every_arm_loses() {
        let mut p = DraftPolicy::new(2);
        run(&mut p, 3 * PROBE_CALLS, &[1, 2], &[6_000_000, 12_000_000], 5_000_000);
        assert_eq!(p.arm(), None);
    }

    #[test]
    fn mtp_window_probes_calibrates_and_drops_to_one_when_losing() {
        let mut plan = MtpWindow::new();
        let high = [0.99f32, 0.99, 0.99];
        let low = [0.05f32, 0.99, 0.99];
        plan.observe(2, 2, &high, 900.0, true);
        plan.observe(2, 2, &high, 0.0, false);
        assert_eq!(plan.rate(2), 0.0);
        assert_eq!(plan.probe(4), 2);
        assert_eq!(plan.probe(1), 1);
        for _ in 0..8 {
            let w = plan.probe(4);
            assert!((1..=4).contains(&w));
            plan.observe(w, w, &high, 10.0 + 3.0 * w as f64, false);
        }
        assert_eq!(plan.probe(4), 0);
        assert!(plan.start(false));
        assert!(plan.extend(2, &high));
        assert!(!plan.extend(2, &low));
        assert!(plan.extend(3, &high));
        assert!(!plan.extend(3, &low));
        for _ in 0..100 {
            plan.observe(2, 1, &high, 30.0, false);
        }
        assert!(!plan.start(false));
        assert!(plan.start(true));
        assert_eq!(plan.probe(2), 1);
        assert!(plan.probe(4) >= 1);
        for _ in 0..50 {
            plan.observe(3, 3, &high, 100.0, false);
        }
        assert!(!plan.extend(2, &high));

        let mut reject = MtpWindow::new();
        for _ in 0..60 {
            reject.observe(2, 2, &high, 16.0, false);
            reject.observe(3, 2, &high, 19.0, false);
        }
        assert!(!reject.extend(2, &high));
    }

    #[test]
    fn mtp_window_avoids_w1_lockout_after_single_rejection() {
        let mut plan = MtpWindow::new();
        let high = [0.95f32, 0.95, 0.95];
        for _ in 0..2 {
            plan.observe(1, 1, &[], 5.0, false);
        }
        for _ in 0..20 {
            plan.observe(2, 2, &high, 6.2, false);
        }
        for _ in 0..2 {
            plan.observe(3, 3, &high, 7.4, false);
            plan.observe(4, 4, &high, 8.6, false);
        }
        // A single unlucky rejection at w=2 must not shut off drafting.
        plan.observe(2, 1, &high, 6.2, false);
        assert!(plan.start(false));
        // Even with a fresh noisy w=2 sample, smoothed acceptance keeps drafting on.
        let mut fresh = MtpWindow::new();
        fresh.observe(1, 1, &[], 5.0, false);
        fresh.observe(1, 1, &[], 5.0, false);
        fresh.observe(2, 1, &high, 6.5, false);
        fresh.observe(2, 1, &high, 6.5, false);
        assert!(fresh.start(false));
    }

    #[test]
    fn mtp_window_smooths_noisy_spike_and_resets_acceptance_on_new_prompt() {
        let mut plan = MtpWindow::new();
        let high = [0.95f32, 0.95, 0.95];
        for _ in 0..2 {
            plan.observe(1, 1, &[], 5.0, false);
        }
        for _ in 0..20 {
            plan.observe(2, 2, &high, 6.2, false);
            plan.observe(4, 4, &high, 8.6, false);
        }
        // A single noisy w=3 spike must not block w=2 -> w=3 extension.
        plan.observe(3, 3, &high, 10.5, false);
        assert!(plan.extend(2, &high));
        // Simulate prompt switch: position drops, acceptance resets while costs remain.
        plan.on_position(500);
        for _ in 0..45 {
            plan.observe(2, 1, &high, 6.2, false);
        }
        assert!(!plan.start(false));
        plan.on_position(16);
        assert!(plan.start(false), "new request clears stale rejection history");
        assert!(plan.rate(4) > 0.0, "hardware cost curve is preserved across requests");
    }

    #[test]
    fn mtp_window_reset_acceptance_clears_stale_history_on_longer_prompt_switch() {
        let mut plan = MtpWindow::new();
        let high = [0.95f32, 0.95, 0.95];
        for _ in 0..2 {
            plan.observe(1, 1, &[], 5.0, false);
        }
        for _ in 0..20 {
            plan.observe(2, 2, &high, 6.2, false);
            plan.observe(3, 3, &high, 7.4, false);
            plan.observe(4, 4, &high, 8.6, false);
        }
        // Request 1 ends early at pos=80 with poor acceptance, locking start(false) off.
        plan.on_position(80);
        for _ in 0..45 {
            plan.observe(2, 1, &high, 6.2, false);
        }
        assert!(!plan.start(false));
        assert!(plan.probe(4) >= 1);

        // Slot reset before Request 2 (longer prompt at pos=200 >= 80) clears
        // acceptance and last_pos immediately (no 1-2 round lag, works even when pos >= prev).
        plan.reset_acceptance();
        assert!(
            plan.start(false),
            "reset_acceptance clears stale rejection history immediately before first draft"
        );
        plan.on_position(200);
        assert!(
            plan.start(false),
            "longer prompt after reset_acceptance must not inherit prior rejection history"
        );
        assert!(
            plan.rate(4) > 0.0,
            "hardware cost curve is preserved across reset_acceptance"
        );
    }
}
