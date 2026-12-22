//! Allocation gate verifying zero heap allocations inside `UtteranceStream::render_frame` (`REQ-07`, `NFR-06`).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Arc;

use ms_engine::{PhoneEvent, PhoneId, ProsodyParams, UtteranceStream, VoiceModel};

struct CountingAlloc;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACKING.with(|active| {
            if active.get() {
                ALLOC_CALLS.with(|c| c.set(c.get() + 1));
            }
        });
        System.alloc(layout)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

const STARTER_MODEL_JSON: &str = include_str!("../../../voices/mech_starter.msv.json");

#[test]
fn render_frame_performs_zero_heap_allocations() {
    let model = Arc::new(VoiceModel::from_json_str(STARTER_MODEL_JSON).expect("starter model"));
    let params = ProsodyParams::from_speaker(&model.speaker);
    let events = vec![
        PhoneEvent {
            phone: PhoneId::from_symbol("a").expect("a"),
            duration_ms: 200.0,
            f0_hz: 245.0,
            gain_scale: 1.0,
        },
        PhoneEvent {
            phone: PhoneId::SIL,
            duration_ms: 100.0,
            f0_hz: 245.0,
            gain_scale: 1.0,
        },
    ];

    let mut stream = UtteranceStream::new(model, events, params).expect("stream");
    let mut buf = [0.0_f32; 480];

    ALLOC_CALLS.with(|c| c.set(0));
    TRACKING.with(|active| active.set(true));

    let mut frames = 0usize;
    while !stream.is_finished() {
        let n = stream.render_frame(&mut buf);
        assert!(n > 0);
        frames += 1;
    }

    TRACKING.with(|active| active.set(false));
    let allocs = ALLOC_CALLS.with(|c| c.get());

    assert!(frames >= 15);
    assert_eq!(allocs, 0, "render_frame must perform 0 heap allocations");
}
