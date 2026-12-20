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

#[cfg(test)]
mod tests {
    use super::{DraftPolicy, EXPLOIT_CALLS, LOSING_WINDOWS, PROBE_CALLS};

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
}
