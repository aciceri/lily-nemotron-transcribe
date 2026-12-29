use super::*;

#[cfg(target_os = "linux")]
#[test]
fn mapping_budget_counts_selected_bytes_once() {
    let ranges = [(0, 32, 48), (0, 32, 48), (0, 64, 32), (0, 1000, 64)];
    check_mapping_size(ranges.into_iter(), 128).expect("exact fit");
    let error = check_mapping_size(ranges.into_iter(), 127).unwrap_err();
    assert!(error.to_string().contains("Vulkan heap"));
    assert!(check_mapping_size([(0, u64::MAX, 2)].into_iter(), 128).is_err());

    // Overlapping offsets in different shards count independently.
    let sharded = [(0, 32, 64), (1, 32, 64)];
    check_mapping_size(sharded.into_iter(), 128).expect("two shards exact fit");
    assert!(check_mapping_size(sharded.into_iter(), 127).is_err());
}
