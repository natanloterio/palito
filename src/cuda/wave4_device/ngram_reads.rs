//! Reads the n-gram embedding rows of drafted tokens in the background.
//!
//! The table stays on the SSD, and a token needs 16 rows of it: 0.1 to 0.6 ms in which the GPU
//! used to wait. A drafted token is known while the next one is still being drafted, and only
//! layer 1 reads the rows, so the reads fit beside other work.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{
    Arc,
    mpsc::{Receiver, Sender, channel},
};

use crate::gguf::Tensor;
use crate::{Error, Result};

type Request = (Vec<usize>, Sender<Vec<f32>>);

pub(super) struct NgramReads {
    /// To the thread that reads, which ends when this is dropped. One thread of its own, not
    /// rayon's: `Tensor::rows` holds the file's lock while rayon reads the rows, and a rayon
    /// thread that waits there could pick up the next read and wait for itself.
    requests: Sender<Request>,
    /// The rows of one token each, and their values once read.
    reads: Vec<(Vec<usize>, Receiver<Vec<f32>>)>,
}

impl NgramReads {
    pub fn new(table: Arc<Tensor>) -> Self {
        let (requests, incoming) = channel::<Request>();
        std::thread::spawn(move || {
            for (wanted, done) in incoming {
                let mut out = vec![0.0; wanted.len() * table.dims[0]];
                // A failed read drops `done`, which `take` reports.
                if catch_unwind(AssertUnwindSafe(|| table.rows(&wanted, &mut out))).is_ok() {
                    let _ = done.send(out);
                }
            }
        });
        Self { requests, reads: Vec::new() }
    }

    /// Starts reading `rows`, the rows of one token, unless that has started already.
    pub fn start(&mut self, rows: &[usize]) {
        if self.reads.iter().any(|(started, _)| started == rows) {
            return;
        }
        let (done, values) = channel();
        // Without the thread, `take` finds `done` dropped and reports it.
        let _ = self.requests.send((rows.to_vec(), done));
        self.reads.push((rows.to_vec(), values));
    }

    /// Waits for the rows of several tokens, `per_token` each, and forgets every other read.
    pub fn take(&mut self, rows: &[usize], per_token: usize, out: &mut [f32]) -> Result<()> {
        let width = out.len() / rows.len().max(1) * per_token;
        let mut read: Vec<(&[usize], Vec<f32>)> = Vec::new();
        for (wanted, out) in rows.chunks(per_token).zip(out.chunks_mut(width)) {
            if !read.iter().any(|(r, _)| *r == wanted) {
                self.start(wanted);
                let (_, values) =
                    self.reads.iter().find(|(r, _)| r == wanted).expect("started above");
                let values = values.recv().map_err(|_| {
                    Error::Backend("reading per_layer_token_embd.weight from the model file".into())
                })?;
                read.push((wanted, values));
            }
            let (_, values) = read.iter().find(|(r, _)| *r == wanted).expect("read above");
            out.copy_from_slice(values);
        }
        self.reads.clear();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Storage;

    #[test]
    fn rows_read_ahead_match_direct_reads() {
        let values: Vec<f32> = (0..64 * 4).map(|v| v as f32).collect();
        let table = Arc::new(Tensor {
            dims: vec![4, 64],
            storage: Storage::F32(values),
            accelerated: false,
            int8_kernels: false,
            block_elements: 1,
        });
        let mut reads = NgramReads::new(table.clone());
        // The second token repeats, the last was never announced, and [9, 9] is not used.
        for rows in [[3, 7], [5, 1], [9, 9]] {
            reads.start(&rows);
        }
        let wanted = [5, 1, 3, 7, 5, 1, 60, 2];
        let (mut got, mut want) = (vec![0.0; 32], vec![0.0; 32]);
        reads.take(&wanted, 2, &mut got).unwrap();
        table.rows(&wanted, &mut want);
        assert_eq!(got, want);
        assert!(reads.reads.is_empty());
    }
}
