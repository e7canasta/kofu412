use std::sync::Mutex;

/// A bounded pool of reusable `Vec<u8>` buffers that avoids the
/// `malloc(6MB) + free(6MB)` churn on every frame decode.
///
/// In the realtime hot path (RTSP), the background thread acquires a buffer
/// from the pool, fills it with decoded pixels, and ships it through the
/// slot. After the main loop publishes the frame, it returns the buffer to
/// the pool. Two buffers is enough for steady-state operation because only
/// one frame is "in flight" at a time (one in decode, one in publish).
///
/// # Boundedness
///
/// The pool is bounded at `max_bufs` — if more buffers are released than
/// acquired (e.g., due to an error path leak), excess buffers are dropped
/// (their allocations returned to the system allocator). This prevents
/// unbounded memory growth in a misbehaving pipeline.
pub struct BufferPool {
    pool: Mutex<Vec<Vec<u8>>>,
    max_bufs: usize,
}

impl BufferPool {
    /// Create a pool that retains up to `max_bufs` buffers.
    pub fn new(max_bufs: usize) -> Self {
        Self {
            pool: Mutex::new(Vec::with_capacity(max_bufs)),
            max_bufs,
        }
    }

    /// Take a buffer from the pool, or allocate a fresh empty one.
    pub fn acquire(&self) -> Vec<u8> {
        self.pool
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .pop()
            .unwrap_or_default()
    }

    /// Return a buffer to the pool for reuse.
    ///
    /// The buffer is cleared (length reset to zero) but retains its capacity.
    /// If the pool already has `max_bufs` buffers, this one is dropped (its
    /// memory is returned to the allocator) to prevent unbounded growth.
    pub fn release(&self, mut buf: Vec<u8>) {
        buf.clear();
        let mut pool = self
            .pool
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if pool.len() < self.max_bufs {
            pool.push(buf);
        }
        // else: pool is full; drop the buffer — allocation goes back to the
        // system allocator. In steady-state this never triggers; it's a
        // safety net for error paths that leak buffers.
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn acquire_from_empty_pool_returns_empty_vec() {
        let pool = BufferPool::new(4);
        let buf = pool.acquire();
        assert!(buf.is_empty());
        assert_eq!(buf.capacity(), 0);
    }

    #[test]
    fn release_and_reacquire_reuses_capacity() {
        let pool = BufferPool::new(4);
        let mut buf = Vec::with_capacity(1024);
        buf.extend_from_slice(&[1u8; 1024]);
        let cap = buf.capacity();
        pool.release(buf);

        let reused = pool.acquire();
        assert!(reused.is_empty()); // length is reset by release
        assert!(reused.capacity() >= 1024); // capacity preserved
        assert!(reused.capacity() >= cap);
    }

    #[test]
    fn bounded_at_max_bufs() {
        let pool = BufferPool::new(2);
        pool.release(vec![0u8; 100]);
        pool.release(vec![0u8; 100]);
        pool.release(vec![0u8; 100]); // would be 3rd — dropped, not stored

        let _a = pool.acquire(); // pop first
        let _b = pool.acquire(); // pop second
        let c = pool.acquire(); // pool now empty, returns new empty vec
        assert!(c.is_empty());
    }
}
