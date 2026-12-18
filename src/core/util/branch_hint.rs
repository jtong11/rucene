// Stable stand-ins for `std::hint::{likely, unlikely}`, which are still unstable.
// Marking the unlikely side `#[cold]` is enough for LLVM to lay that branch out
// of line, which is what the intrinsics were used for.

#[cold]
#[inline(never)]
fn cold() {}

#[inline(always)]
pub fn likely(condition: bool) -> bool {
    if !condition {
        cold();
    }
    condition
}

#[inline(always)]
pub fn unlikely(condition: bool) -> bool {
    if condition {
        cold();
    }
    condition
}
