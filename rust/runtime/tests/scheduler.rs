use kestrel_core::scheduler::{DecodePlan, DecodeRow, Scheduler};

#[test]
fn fifo_cancellation_and_slot_reuse() {
    let mut scheduler = Scheduler::new(16, 3).unwrap();
    for id in ["a", "b", "c"] {
        scheduler.enqueue(id.to_owned(), id);
    }
    assert!(scheduler.cancel("b"));
    assert!(!scheduler.cancel("b"));
    assert_eq!(scheduler.admit(true), None);
    assert_eq!(scheduler.queued(), 2);
    assert_eq!(scheduler.admit(false), Some("a"));
    assert_eq!(scheduler.free_slot(&[true, true]), None);
    assert_eq!(scheduler.free_slot(&[true, false, false]), Some(1));
    assert_eq!(scheduler.admit(false), Some("c"));
    assert_eq!(scheduler.admit(false), None);
    scheduler.enqueue("a".into(), "new");
    scheduler.clear();
    assert_eq!(scheduler.queued(), 0);
}

#[test]
fn prefill_starts_after_reused_prefix_and_clips_tail() {
    assert!(Scheduler::<()>::new(16, 0).is_err());
    let s = Scheduler::<()>::new(16, 3).unwrap();
    assert_eq!(s.chunk_end(6, 10), Ok(9));
    assert_eq!(s.chunk_end(9, 10), Ok(10));
    assert!(s.chunk_end(10, 10).is_err());
    assert!(s.chunk_end(0, 17).is_err());
}

#[test]
fn masks_paused_and_terminal_rows_without_reordering() {
    let s = Scheduler::<()>::new(16, 3).unwrap();
    let row = DecodeRow {
        offset: 4,
        token: 9,
        completed: 2,
        max_tokens: Some(4),
        reserved: 1,
        unacked: 0,
        window: Some(2),
        terminal: false,
    };
    let rows = [
        Some(row),
        None,
        Some(DecodeRow { unacked: 1, ..row }),
        Some(DecodeRow {
            completed: 3,
            ..row
        }),
        Some(DecodeRow { offset: 15, ..row }),
        Some(DecodeRow {
            terminal: true,
            ..row
        }),
        Some(DecodeRow {
            offset: 14,
            token: 3,
            window: None,
            max_tokens: None,
            ..row
        }),
    ];
    assert_eq!(
        s.plan_decode(&rows),
        DecodePlan {
            slots: vec![0, 6],
            tokens: vec![9, 0, 0, 0, 0, 0, 3],
            offsets: vec![4, 0, 0, 0, 0, 0, 14],
        }
    );
}

#[test]
fn o1_cancel_supports_id_reuse_and_tombstone_compaction() {
    let mut s = Scheduler::new(16, 4).unwrap();
    for i in 0..200 {
        let id = format!("req-{i}");
        s.enqueue(id.clone(), i);
        if i % 2 == 0 {
            assert!(s.cancel(&id));
        }
    }
    assert_eq!(s.queued(), 100);
    // Re-enqueueing a previously cancelled ID must survive old tombstones in order.
    s.enqueue("req-0".into(), 999);
    assert_eq!(s.queued(), 101);
    let mut admitted = Vec::new();
    while let Some(v) = s.admit(false) {
        admitted.push(v);
    }
    assert_eq!(admitted.len(), 101);
    assert_eq!(admitted[0], 1);
    assert_eq!(admitted[99], 199);
    assert_eq!(admitted[100], 999);
    assert_eq!(s.queued(), 0);
}

#[test]
fn stateful_slots_track_credits_reservations_and_reuse() {
    let mut s = Scheduler::<()>::with_slots(16, 4, 3).unwrap();
    assert!(!s.has_runnable_decode());
    assert_eq!(
        s.plan_decode_slots(),
        DecodePlan {
            slots: vec![],
            tokens: vec![0, 0, 0],
            offsets: vec![0, 0, 0],
        }
    );

    let s0 = s
        .admit_slot(DecodeRow {
            offset: 4,
            token: 11,
            completed: 1,
            max_tokens: Some(3),
            reserved: 0,
            unacked: 0,
            window: Some(1),
            terminal: false,
        })
        .unwrap();
    let s1 = s
        .admit_slot(DecodeRow {
            offset: 5,
            token: 22,
            completed: 0,
            max_tokens: Some(2),
            reserved: 0,
            unacked: 0,
            window: None,
            terminal: false,
        })
        .unwrap();
    assert_eq!((s0, s1), (0, 1));
    assert!(s.has_runnable_decode());
    assert_eq!(
        s.plan_decode_slots(),
        DecodePlan {
            slots: vec![0, 1],
            tokens: vec![11, 22, 0],
            offsets: vec![4, 5, 0],
        }
    );

    // Reserving slot 0 exhausts its window=1; slot 1 still has budget=1.
    s.reserve_slots(&[0, 1]);
    assert!(s.has_runnable_decode());
    assert_eq!(
        s.plan_decode_slots(),
        DecodePlan {
            slots: vec![1],
            tokens: vec![0, 22, 0],
            offsets: vec![0, 5, 0],
        }
    );

    // Complete step: unreserve, commit token with unacked=1 on slot 0 (paused by window).
    s.unreserve_slots(&[0, 1]);
    s.update_slot(0, 5, 12, 2, 1, false);
    s.release_slot(1);
    assert!(!s.has_runnable_decode());

    // Ack unblocks slot 0; slot 1 is free for reuse.
    s.ack_slot(0, 1);
    assert!(s.has_runnable_decode());
    assert_eq!(
        s.plan_decode_slots(),
        DecodePlan {
            slots: vec![0],
            tokens: vec![12, 0, 0],
            offsets: vec![5, 0, 0],
        }
    );
    let reused = s
        .admit_slot(DecodeRow {
            offset: 2,
            token: 33,
            completed: 0,
            max_tokens: None,
            reserved: 0,
            unacked: 0,
            window: None,
            terminal: false,
        })
        .unwrap();
    assert_eq!(reused, 1);
    s.clear_slots();
    assert!(!s.has_runnable_decode());
}
