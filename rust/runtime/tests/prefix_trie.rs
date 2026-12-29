use kestrel_core::PrefixTrie;
use std::collections::HashMap;

#[test]
fn matches_prefixes_evicts_lru_and_respects_in_flight_guard() {
    let mut trie = PrefixTrie::new(2, 2).unwrap();
    let mut in_flight = HashMap::new();

    let (n1, ev) = trie.publish_block(None, vec![1, 2], 0, 1, &in_flight);
    assert!(n1.is_some() && ev.is_empty());
    let (n2, ev) = trie.publish_block(None, vec![3, 4], 1, 1, &in_flight);
    assert!(n2.is_some() && ev.is_empty());
    trie.unpin(n1.unwrap());
    trie.unpin(n2.unwrap());

    // Touch [1, 2] so [3, 4] becomes LRU.
    let hits = trie.attach(&[1, 2, 9]);
    assert_eq!(hits, vec![(n1.unwrap(), 0)]);
    trie.unpin(n1.unwrap());

    // Exact 2-token prompt must leave 1 token uncached (0 hits).
    assert!(trie.attach(&[1, 2]).is_empty());

    // Pin page 1 in flight: [3, 4] must NOT be evicted while GPU reads it!
    in_flight.insert(1, 1);
    let (n3, ev) = trie.publish_block(None, vec![5, 6], 2, 1, &in_flight);
    assert!(n3.is_some());
    // Evicted page 0 (the non-in-flight idle leaf) instead of page 1.
    assert_eq!(ev, vec![(0, 1)]);

    in_flight.clear();
    trie.unpin(n3.unwrap());
    let cleared = trie.clear(&in_flight);
    assert_eq!(cleared.len(), 2);
    assert!(trie.is_empty());
}

#[test]
fn publish_block_at_capacity_never_evicts_own_idle_parent() {
    let mut trie = PrefixTrie::new(2, 2).unwrap();
    let in_flight = HashMap::new();

    // Fill capacity with two idle leaves: n1 (oldest) and n2.
    let (n1, _) = trie.publish_block(None, vec![1, 2], 0, 1, &in_flight);
    let (n2, _) = trie.publish_block(None, vec![3, 4], 1, 1, &in_flight);
    let n1 = n1.unwrap();
    let n2 = n2.unwrap();
    trie.unpin(n1);
    trie.unpin(n2);

    // Publishing a child under oldest idle leaf n1 must evict n2 instead of n1!
    let (child, evicted) = trie.publish_block(Some(n1), vec![5, 6], 2, 1, &in_flight);
    assert!(child.is_some());
    assert_eq!(evicted, vec![(1, 1)]);
    assert_eq!(
        trie.attach(&[1, 2, 5, 6, 99]),
        vec![(n1, 0), (child.unwrap(), 2)]
    );

    // When capacity is 1 and the only idle leaf is the parent itself, publish must refuse.
    let mut tiny = PrefixTrie::new(2, 1).unwrap();
    let (only, _) = tiny.publish_block(None, vec![1, 2], 0, 1, &in_flight);
    let only = only.unwrap();
    tiny.unpin(only);
    let (denied, ev) = tiny.publish_block(Some(only), vec![3, 4], 1, 1, &in_flight);
    assert!(denied.is_none() && ev.is_empty());
    assert_eq!(tiny.len(), 1);
}
