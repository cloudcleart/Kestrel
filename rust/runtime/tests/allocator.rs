use kestrel_core::PageAllocator;

#[test]
fn deferred_drop_prevents_reuse_until_gpu_unpin() {
    let mut alloc = PageAllocator::new(128, Some(4)).unwrap();
    let (p0, g0) = alloc.allocate_page().unwrap();
    assert_eq!((p0, g0), (0, 1));
    alloc.capacity = alloc.plan_capacity(1, 0, false).unwrap();

    // Pin p0 in flight, then cancel/drop lease.
    alloc.pin_in_flight(&[p0]);
    assert!(!alloc.drop_lease(p0, g0));
    let st = alloc.page_stats();
    assert_eq!(st.pending_pages, 1);
    assert_eq!(st.active_pages, 0);
    assert_eq!(st.in_flight_refs, 1);
    assert_eq!(
        st.active_pages + st.pending_pages + st.cached_pages + st.free_pages,
        st.total_pages
    );

    // New request B must NOT receive pending page 0.
    let (p1, g1) = alloc.allocate_page().unwrap();
    assert_eq!(p1, 1);

    // Stale drop with wrong generation is ignored.
    assert!(!alloc.drop_lease(p1, g1 + 99));

    // GPU drains p0 -> now reclaimed cleanly.
    let reclaimed = alloc.unpin_in_flight(&[p0]);
    assert_eq!(reclaimed, vec![p0]);
    assert_eq!(alloc.page_stats().pending_pages, 0);

    // Next allocation reuses p0 with incremented generation 2.
    let (p_reused, g_reused) = alloc.allocate_page().unwrap();
    assert_eq!((p_reused, g_reused), (0, 2));
}

#[test]
fn clamps_geometric_growth_to_prefix_target() {
    let mut alloc = PageAllocator::new(128, None).unwrap();
    alloc.capacity = 8;
    // 9 pages needed with target 12: clamps 16 -> 12.
    assert_eq!(alloc.plan_capacity(9, 12, false).unwrap(), 12);
    // 13 pages exceeds target 12: grows geometrically to 16.
    assert_eq!(alloc.plan_capacity(13, 12, false).unwrap(), 16);
}

#[test]
fn stages_only_new_pages_in_row_order_and_respects_prefill_budgets() {
    let mut pool = PageAllocator::new(2, Some(6)).unwrap();
    let leases = pool.stage_append(&[(0, Some(10))], 2, 3).unwrap();
    assert_eq!(leases, [(0, 1)]);
    assert_eq!(pool.capacity, 5);
    assert!(pool.drop_lease(0, 1));

    let batch = pool.stage_append(&[(0, None), (0, None)], 1, 0).unwrap();
    assert_eq!(batch, [(0, 2), (1, 1)]);
    assert!(pool.stage_append(&[(1, None)], 1, 0).unwrap().is_empty());
    let next = pool.stage_append(&[(2, None), (1, None)], 1, 0).unwrap();
    assert_eq!(next, [(2, 1)]);
    assert!(!pool.drop_lease(0, 1));
    assert_eq!(pool.page_stats().active_pages, 3);
}

#[test]
fn cold_full_prompt_reserves_spare_only_when_within_limit() {
    for (limit, target, expected) in [(None, 0, 5), (Some(4), 0, 4), (None, 4, 4)] {
        let mut pool = PageAllocator::new(2, limit).unwrap();
        assert_eq!(pool.stage_append(&[(0, None)], 8, target).unwrap().len(), 4);
        assert_eq!(pool.capacity, expected);
        assert_eq!(pool.page_stats().free_pages, expected - 4);
    }
}
