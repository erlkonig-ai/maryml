//! Zero-`unsafe` RAII CubeCL GPU pool cleanup pinned to allocating `StreamId`s.
//!
//! In `cubecl-runtime`, a cloned `ComputeClient<CudaRuntime>` leaves
//! `stream_id: None` and resolves `StreamId::current()` (thread-local) at
//! cleanup time, while `cubecl-cuda` cleans only `streams.current()`.
//! Pinning the allocating thread's `StreamId` (and any lazy-binding streams
//! recorded via [`CudaPoolCleanupGuard::track_current_stream`]) ensures
//! cross-thread drops (`Loader` thread -> `Worker` thread -> caller thread)
//! reclaim every slab back to CUDA regardless of which thread drops the last
//! handle.

use std::sync::Mutex;

use cubecl::Runtime;
use cubecl::cuda::{CudaDevice, CudaRuntime};
use cubecl::prelude::ComputeClient;
use cubecl::stream_id::StreamId;

pub(crate) struct CudaPoolCleanupGuard {
    client: ComputeClient<CudaRuntime>,
    alloc_stream: StreamId,
    extra_streams: Mutex<Vec<StreamId>>,
}

impl CudaPoolCleanupGuard {
    pub(crate) fn new(client: &ComputeClient<CudaRuntime>) -> Self {
        Self {
            client: client.clone(),
            alloc_stream: StreamId::current(),
            extra_streams: Mutex::new(Vec::new()),
        }
    }

    #[cfg_attr(not(feature = "inkling2-session"), allow(dead_code))]
    pub(crate) fn for_device(device: &CudaDevice) -> Self {
        Self::new(&CudaRuntime::client(device))
    }

    /// Record the calling thread's `StreamId` when lazy sub-components (e.g.
    /// Mini's vision tower or shared-ear isometry) bind GPU tensors on a
    /// different thread from the initial model bind.
    #[cfg_attr(not(feature = "inkling2-session"), allow(dead_code))]
    pub(crate) fn track_current_stream(&self) {
        let cur = StreamId::current();
        if cur == self.alloc_stream {
            return;
        }
        if let Ok(mut guard) = self.extra_streams.lock() {
            if !guard.contains(&cur) {
                guard.push(cur);
            }
        }
    }

    pub(crate) fn cleanup_now(&self) {
        let cur_stream = StreamId::current();
        self.alloc_stream.executes(|| self.client.memory_cleanup());
        let extras: Vec<StreamId> = self
            .extra_streams
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        let mut cleaned_cur = cur_stream == self.alloc_stream;
        for stream in extras {
            if stream == cur_stream {
                cleaned_cur = true;
            }
            stream.executes(|| self.client.memory_cleanup());
        }
        if !cleaned_cur {
            self.client.memory_cleanup();
        }
    }
}

impl Drop for CudaPoolCleanupGuard {
    fn drop(&mut self) {
        self.cleanup_now();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::server::Handle;

    #[test]
    #[ignore = "GB10"]
    fn cuda_pool_cleanup_guard_three_stream_and_keep_alive_gb10() {
        let dev = CudaDevice::default();
        let client = CudaRuntime::client(&dev);
        client.memory_cleanup();
        let stream_a = StreamId::current();
        let keep_a_pat: Vec<u8> = (0u32..(2 << 20))
            .map(|i| ((i.wrapping_mul(29).wrapping_add(7)) & 0xff) as u8)
            .collect();
        let keep_a = client.create_from_slice(&keep_a_pat);
        client.memory_cleanup();
        let base_a = client.memory_usage().unwrap();
        assert!(base_a.bytes_in_use >= (2 << 20));

        struct LazyHolder {
            _base_buf: Handle,
            lazy_buf: Mutex<Option<Handle>>,
            cleanup: CudaPoolCleanupGuard,
        }
        let holder = LazyHolder {
            _base_buf: client.empty(64 << 20),
            lazy_buf: Mutex::new(None),
            cleanup: CudaPoolCleanupGuard::for_device(&dev),
        };
        let peak_a = client.memory_usage().unwrap();
        assert!(peak_a.bytes_in_use >= base_a.bytes_in_use + (64 << 20));

        // Thread B retains its own unrelated 2 MiB keep_b slab, lazily binds a
        // 32 MiB slab on stream B, tracks stream B, then hands holder to Thread C
        // for final drop and waits to verify stream B snaps back to keep_b.
        let (tx_b_ready, rx_b_ready) = std::sync::mpsc::channel::<(StreamId, u64, u64)>();
        let (tx_c_done, rx_c_done) = std::sync::mpsc::channel::<StreamId>();
        let (tx_holder_c, rx_holder_c) = std::sync::mpsc::channel::<LazyHolder>();

        let dev_b = dev.clone();
        let thread_b = std::thread::spawn(move || -> (StreamId, u64, u64, u64, u64) {
            let client_b = CudaRuntime::client(&dev_b);
            client_b.memory_cleanup();
            let stream_b = StreamId::current();
            let keep_b_pat: Vec<u8> = (0u32..(2 << 20))
                .map(|i| ((i.wrapping_mul(41).wrapping_add(19)) & 0xff) as u8)
                .collect();
            let keep_b = client_b.create_from_slice(&keep_b_pat);
            client_b.memory_cleanup();
            let base_b = client_b.memory_usage().unwrap();

            holder.cleanup.track_current_stream();
            *holder.lazy_buf.lock().unwrap() = Some(client_b.empty(32 << 20));
            let peak_b = client_b.memory_usage().unwrap();
            assert!(peak_b.bytes_in_use >= base_b.bytes_in_use + (32 << 20));
            tx_b_ready
                .send((stream_b, base_b.bytes_reserved, peak_b.bytes_reserved))
                .unwrap();

            tx_holder_c.send(holder).unwrap();
            let stream_c = rx_c_done.recv().unwrap();
            assert_ne!(stream_b, stream_c);

            let after_b = client_b.memory_usage().unwrap();
            assert_eq!(after_b.bytes_in_use, base_b.bytes_in_use);
            assert_eq!(after_b.bytes_reserved, base_b.bytes_reserved);
            let rb_b = client_b.read_one(keep_b).unwrap();
            assert_eq!(&rb_b[..], keep_b_pat.as_slice());
            client_b.memory_cleanup();
            (
                stream_b,
                base_b.bytes_reserved,
                peak_b.bytes_reserved,
                after_b.bytes_reserved,
                after_b.bytes_in_use,
            )
        });

        let (stream_b, base_b_res, peak_b_res) = rx_b_ready.recv().unwrap();
        assert_ne!(stream_a, stream_b);

        let thread_c = std::thread::spawn(move || -> StreamId {
            let stream_c = StreamId::current();
            let h = rx_holder_c.recv().unwrap();
            drop(h);
            tx_c_done.send(stream_c).unwrap();
            stream_c
        });

        let stream_c = thread_c.join().unwrap();
        assert_ne!(stream_a, stream_c);
        assert_ne!(stream_b, stream_c);
        let (_, _, _, after_b_res, _) = thread_b.join().unwrap();

        let after_a = client.memory_usage().unwrap();
        assert_eq!(after_a.bytes_in_use, base_a.bytes_in_use);
        assert_eq!(after_a.bytes_reserved, base_a.bytes_reserved);
        let rb_a = client.read_one(keep_a).unwrap();
        assert_eq!(&rb_a[..], keep_a_pat.as_slice());
        client.memory_cleanup();
        eprintln!(
            "THREE_STREAM_GUARD_TEST ok: A={stream_a:?} ({} -> {} -> {}) | B={stream_b:?} ({} -> {} -> {}) | dropped_on_C={stream_c:?}",
            base_a.bytes_reserved,
            peak_a.bytes_reserved,
            after_a.bytes_reserved,
            base_b_res,
            peak_b_res,
            after_b_res,
        );
    }
}
