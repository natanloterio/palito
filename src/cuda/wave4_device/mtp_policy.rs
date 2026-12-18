//! When to draft with MTP: measure tokens per second with and without drafting
//! and keep the faster, probing both again from time to time. Drafting wins on
//! predictable text with every weight in VRAM and loses when the verification of
//! several tokens reads many experts from host memory.

/// Sampling calls measured with drafting, then without.
const PROBE_CALLS: u32 = 12;
/// Calls run in the winning mode before both are measured again; each time drafting
/// loses again the window doubles, up to `MAX_EXPLOIT_CALLS`.
const EXPLOIT_CALLS: u32 = 256;
const MAX_EXPLOIT_CALLS: u32 = 4096;
/// Windows of `PROBE_CALLS` in a row that drafting must lose before it stops:
/// one window is too noisy, and a lucky plain probe would stop it on good text.
const LOSING_WINDOWS: u32 = 2;
/// A gap longer than this between two calls is a new request, not decode time.
const MAX_GAP_NS: u64 = 1_000_000_000;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Phase {
    ProbeSpec,
    ProbePlain,
    Exploit { spec: bool },
}

#[derive(Clone, Debug)]
pub(super) struct MtpPolicy {
    phase: Phase,
    calls: u32,
    tokens: u64,
    ns: u64,
    spec_rate: f64,
    plain_rate: f64,
    exploit_calls: u32,
    window_calls: u32,
    window_tokens: u64,
    window_ns: u64,
    losing_windows: u32,
}

impl Default for MtpPolicy {
    fn default() -> Self {
        Self {
            phase: Phase::ProbeSpec,
            calls: 0,
            tokens: 0,
            ns: 0,
            spec_rate: 0.0,
            plain_rate: 0.0,
            exploit_calls: EXPLOIT_CALLS,
            window_calls: 0,
            window_tokens: 0,
            window_ns: 0,
            losing_windows: 0,
        }
    }
}

impl MtpPolicy {
    /// Whether the next sampling call drafts.
    pub(super) fn draft(&self) -> bool {
        match self.phase {
            Phase::ProbeSpec => true,
            Phase::ProbePlain => false,
            Phase::Exploit { spec } => spec,
        }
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
            Phase::ProbeSpec if self.calls >= PROBE_CALLS => {
                self.spec_rate = self.rate();
                self.next(Phase::ProbePlain);
            }
            Phase::ProbePlain if self.calls >= PROBE_CALLS => {
                self.plain_rate = self.rate();
                let spec = self.ns == 0 || self.spec_rate >= self.plain_rate;
                self.exploit_calls = if spec {
                    EXPLOIT_CALLS
                } else {
                    (self.exploit_calls * 2).min(MAX_EXPLOIT_CALLS)
                };
                self.next(Phase::Exploit { spec });
            }
            Phase::Exploit { spec: true }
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
                    self.next(Phase::Exploit { spec: false });
                } else if self.calls >= self.exploit_calls {
                    self.next(Phase::ProbePlain);
                }
            }
            Phase::Exploit { spec: false } if self.calls >= self.exploit_calls => {
                self.next(Phase::ProbeSpec)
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
    use super::{EXPLOIT_CALLS, LOSING_WINDOWS, MtpPolicy, PROBE_CALLS};

    fn run(policy: &mut MtpPolicy, calls: u32, spec_ns_per_call: u64, plain_ns_per_call: u64) {
        for _ in 0..calls {
            if policy.draft() {
                policy.record(3, spec_ns_per_call);
            } else {
                policy.record(1, plain_ns_per_call);
            }
        }
    }

    #[test]
    fn keeps_drafting_when_it_is_faster() {
        let mut p = MtpPolicy::default();
        // 3 tokens in 9 ms beats 1 token in 5 ms.
        run(&mut p, 2 * PROBE_CALLS, 9_000_000, 5_000_000);
        assert!(p.draft());
    }

    #[test]
    fn stops_drafting_when_it_loses_and_probes_again_later() {
        let mut p = MtpPolicy::default();
        // 3 tokens in 20 ms loses to 1 token in 5 ms.
        run(&mut p, 2 * PROBE_CALLS, 20_000_000, 5_000_000);
        assert!(!p.draft());
        run(&mut p, 2 * EXPLOIT_CALLS - 1, 20_000_000, 5_000_000);
        assert!(!p.draft(), "the window doubled after drafting lost");
        run(&mut p, 1, 20_000_000, 5_000_000);
        assert!(p.draft(), "probes drafting again after the exploit window");
    }

    #[test]
    fn drops_drafting_as_soon_as_the_text_stops_being_predictable() {
        let mut p = MtpPolicy::default();
        // Predictable text: 3 tokens in 9 ms beats 1 token in 5 ms.
        run(&mut p, 2 * PROBE_CALLS, 9_000_000, 5_000_000);
        assert!(p.draft());
        // The next request is prose: drafting now gets 1 token per 6 ms.
        for _ in 0..LOSING_WINDOWS * PROBE_CALLS {
            if p.draft() {
                p.record(1, 6_000_000);
            } else {
                p.record(1, 5_000_000);
            }
        }
        assert!(!p.draft(), "two windows of losing drafts are enough to stop");
    }

    #[test]
    fn one_noisy_window_does_not_stop_drafting() {
        let mut p = MtpPolicy::default();
        run(&mut p, 2 * PROBE_CALLS, 9_000_000, 5_000_000);
        for _ in 0..PROBE_CALLS {
            p.record(1, 6_000_000);
        }
        assert!(p.draft());
        run(&mut p, PROBE_CALLS, 9_000_000, 5_000_000);
        assert!(p.draft(), "a winning window clears the losing one");
    }

    #[test]
    fn keeps_drafting_past_the_window_while_it_still_wins() {
        let mut p = MtpPolicy::default();
        run(&mut p, 2 * PROBE_CALLS + EXPLOIT_CALLS, 9_000_000, 5_000_000);
        // At the end of the window only plain decoding is measured again.
        assert!(!p.draft(), "re-measures plain decoding after the window");
        run(&mut p, PROBE_CALLS, 9_000_000, 5_000_000);
        assert!(p.draft());
    }

    #[test]
    fn long_gaps_are_not_counted() {
        let mut p = MtpPolicy::default();
        for _ in 0..PROBE_CALLS {
            p.record(3, 60_000_000_000);
        }
        for _ in 0..PROBE_CALLS {
            p.record(1, 5_000_000);
        }
        assert!(!p.draft(), "a drafting probe with only idle gaps measures nothing");
    }
}
