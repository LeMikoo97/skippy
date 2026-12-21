//! Latency-aware stage ordering.
//!
//! A decode token visits every stage in order and then returns to stage 0
//! (direct prediction return), so its network cost is the RTT sum around the
//! ring `s0 -> s1 -> ... -> sN-1 -> s0` (each hop is one RTT sample, so the
//! sum is an upper bound; we compare orders, not absolute time). With a
//! pairwise RTT matrix the cheapest ring is a small travelling-salesman
//! problem: exact for the handful of nodes a split uses, heuristic beyond.

use std::collections::HashMap;

/// Exact search up to this many nodes ((n-1)! orderings with stage 0 pinned).
/// Kept small: the planner calls this for every node subset and context step.
const EXACT_RING_MAX_NODES: usize = 6;

/// Symmetric pairwise round-trip times between nodes, in milliseconds.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct PairwiseRtt {
    rtt_ms: HashMap<(String, String), u32>,
}

impl PairwiseRtt {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record the RTT between `a` and `b`. Keeps the larger value if both
    /// directions are reported, so an asymmetric probe never looks cheaper
    /// than its slow side.
    pub fn insert(&mut self, a: &str, b: &str, rtt_ms: u32) {
        if a == b {
            return;
        }
        let key = Self::key(a, b);
        let entry = self.rtt_ms.entry(key).or_insert(rtt_ms);
        *entry = (*entry).max(rtt_ms);
    }

    pub fn get(&self, a: &str, b: &str) -> Option<u32> {
        if a == b {
            return Some(0);
        }
        self.rtt_ms.get(&Self::key(a, b)).copied()
    }

    pub fn is_empty(&self) -> bool {
        self.rtt_ms.is_empty()
    }

    /// True when every pair among `nodes` has a measured RTT.
    pub fn covers(&self, nodes: &[&str]) -> bool {
        nodes
            .iter()
            .enumerate()
            .all(|(index, a)| nodes[index + 1..].iter().all(|b| self.get(a, b).is_some()))
    }

    /// Round-trip sum around the closed ring in this order, or `None` when a
    /// hop is unmeasured.
    pub fn ring_rtt_ms(&self, order: &[&str]) -> Option<u32> {
        if order.len() < 2 {
            return Some(0);
        }
        let mut total = 0u32;
        for index in 0..order.len() {
            let next = order[(index + 1) % order.len()];
            total = total.saturating_add(self.get(order[index], next)?);
        }
        Some(total)
    }

    fn key(a: &str, b: &str) -> (String, String) {
        if a <= b {
            (a.to_string(), b.to_string())
        } else {
            (b.to_string(), a.to_string())
        }
    }
}

/// Every ordering of `nodes` with `first` (when given and present) pinned to
/// stage 0, cheapest ring first. Ties break on the node-id sequence so the
/// result is deterministic. Returns `None` if the matrix does not cover the
/// nodes. Above [`EXACT_RING_MAX_NODES`] only the heuristic ring is returned.
pub fn ring_orders_by_cost(
    rtt: &PairwiseRtt,
    nodes: &[&str],
    first: Option<&str>,
) -> Option<Vec<Vec<String>>> {
    if nodes.is_empty() || !rtt.covers(nodes) {
        return None;
    }
    let mut sorted: Vec<&str> = nodes.to_vec();
    sorted.sort_unstable();
    let head = match first {
        Some(first) if sorted.contains(&first) => first,
        _ => sorted[0],
    };
    let rest: Vec<&str> = sorted.iter().copied().filter(|id| *id != head).collect();

    if nodes.len() > EXACT_RING_MAX_NODES {
        let order = heuristic_ring(rtt, head, &rest);
        return Some(vec![order.into_iter().map(str::to_string).collect()]);
    }

    let mut orders: Vec<(u32, Vec<&str>)> = Vec::new();
    let mut current = vec![head];
    let mut used = vec![false; rest.len()];
    permute(rtt, &rest, &mut used, &mut current, &mut orders);
    orders.sort_by(|(left_cost, left), (right_cost, right)| {
        left_cost.cmp(right_cost).then_with(|| left.cmp(right))
    });
    Some(
        orders
            .into_iter()
            .map(|(_, order)| order.into_iter().map(str::to_string).collect())
            .collect(),
    )
}

fn permute<'a>(
    rtt: &PairwiseRtt,
    rest: &[&'a str],
    used: &mut [bool],
    current: &mut Vec<&'a str>,
    out: &mut Vec<(u32, Vec<&'a str>)>,
) {
    if current.len() == rest.len() + 1 {
        if let Some(cost) = rtt.ring_rtt_ms(current) {
            out.push((cost, current.clone()));
        }
        return;
    }
    for index in 0..rest.len() {
        if used[index] {
            continue;
        }
        used[index] = true;
        current.push(rest[index]);
        permute(rtt, rest, used, current, out);
        current.pop();
        used[index] = false;
    }
}

/// Nearest-neighbour ring from `head`, improved with 2-opt until no swap helps.
fn heuristic_ring<'a>(rtt: &PairwiseRtt, head: &'a str, rest: &[&'a str]) -> Vec<&'a str> {
    let mut order = vec![head];
    let mut remaining: Vec<&str> = rest.to_vec();
    while !remaining.is_empty() {
        let last = *order.last().expect("ring has a head");
        let (index, _) = remaining
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                let left = rtt.get(last, a).unwrap_or(u32::MAX);
                let right = rtt.get(last, b).unwrap_or(u32::MAX);
                left.cmp(&right).then_with(|| a.cmp(b))
            })
            .expect("remaining is not empty");
        order.push(remaining.remove(index));
    }
    let cost = |order: &[&str]| rtt.ring_rtt_ms(order).unwrap_or(u32::MAX);
    let mut best = cost(&order);
    loop {
        let mut improved = false;
        // Position 0 stays pinned; reverse every segment i..=j inside the tail.
        for i in 1..order.len().saturating_sub(1) {
            for j in i + 1..order.len() {
                order[i..=j].reverse();
                let candidate = cost(&order);
                if candidate < best {
                    best = candidate;
                    improved = true;
                } else {
                    order[i..=j].reverse();
                }
            }
        }
        if !improved {
            return order;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The Inkling lab: PT, two Swiss boxes, ES, and a far node (RS).
    fn lab() -> PairwiseRtt {
        let mut rtt = PairwiseRtt::new();
        for (a, b, ms) in [
            ("pt", "ch1", 43),
            ("pt", "ch2", 43),
            ("pt", "es", 35),
            ("ch1", "ch2", 5),
            ("ch1", "es", 32),
            ("ch2", "es", 32),
            ("rs", "pt", 115),
            ("rs", "ch1", 125),
            ("rs", "ch2", 125),
            ("rs", "es", 110),
        ] {
            rtt.insert(a, b, ms);
        }
        rtt
    }

    #[test]
    fn keeps_the_two_close_nodes_adjacent() {
        let rtt = lab();
        let orders = ring_orders_by_cost(&rtt, &["es", "ch2", "pt", "ch1"], Some("pt")).unwrap();
        let best: Vec<&str> = orders[0].iter().map(String::as_str).collect();
        assert_eq!(best[0], "pt");
        assert_eq!(rtt.ring_rtt_ms(&best), Some(43 + 5 + 32 + 35));
        let worst: Vec<&str> = orders.last().unwrap().iter().map(String::as_str).collect();
        assert_eq!(rtt.ring_rtt_ms(&worst), Some(43 + 32 + 32 + 43));
    }

    #[test]
    fn node_id_order_can_be_the_worst_ring() {
        // Ids chosen so alphabetical order splits the close pair.
        let mut rtt = PairwiseRtt::new();
        rtt.insert("a", "b", 100);
        rtt.insert("a", "c", 2);
        rtt.insert("a", "d", 100);
        rtt.insert("b", "c", 100);
        rtt.insert("b", "d", 2);
        rtt.insert("c", "d", 100);
        let alphabetical = rtt.ring_rtt_ms(&["a", "b", "c", "d"]).unwrap();
        let orders = ring_orders_by_cost(&rtt, &["a", "b", "c", "d"], None).unwrap();
        let best: Vec<&str> = orders[0].iter().map(String::as_str).collect();
        assert_eq!(alphabetical, 400);
        assert_eq!(rtt.ring_rtt_ms(&best), Some(2 + 100 + 2 + 100));
    }

    #[test]
    fn pins_the_required_first_node() {
        let orders = ring_orders_by_cost(&lab(), &["es", "ch1", "pt"], Some("es")).unwrap();
        assert!(orders.iter().all(|order| order[0] == "es"));
        // 3 nodes, first pinned: 2 orderings (a ring and its mirror).
        assert_eq!(orders.len(), 2);
    }

    #[test]
    fn missing_pairs_disable_ring_ordering() {
        let mut rtt = lab();
        rtt.insert("new", "pt", 10);
        assert!(ring_orders_by_cost(&rtt, &["pt", "es", "new"], None).is_none());
    }

    #[test]
    fn asymmetric_reports_keep_the_slow_side() {
        let mut rtt = PairwiseRtt::new();
        rtt.insert("a", "b", 10);
        rtt.insert("b", "a", 30);
        assert_eq!(rtt.get("a", "b"), Some(30));
    }

    #[test]
    fn ordering_is_deterministic_for_ties() {
        let mut rtt = PairwiseRtt::new();
        for (a, b) in [
            ("a", "b"),
            ("a", "c"),
            ("a", "d"),
            ("b", "c"),
            ("b", "d"),
            ("c", "d"),
        ] {
            rtt.insert(a, b, 10);
        }
        let first = ring_orders_by_cost(&rtt, &["d", "c", "b", "a"], None).unwrap();
        let second = ring_orders_by_cost(&rtt, &["a", "b", "c", "d"], None).unwrap();
        assert_eq!(first, second);
        assert_eq!(first[0], vec!["a", "b", "c", "d"]);
    }

    #[test]
    fn heuristic_matches_exact_on_a_clustered_mesh() {
        // Three regions of four nodes; the best ring visits each region once.
        let ids: Vec<String> = (0..12).map(|i| format!("n{i:02}")).collect();
        let region = |i: usize| i / 4;
        let mut rtt = PairwiseRtt::new();
        for i in 0..12 {
            for j in i + 1..12 {
                let ms = if region(i) == region(j) { 2 } else { 60 };
                rtt.insert(&ids[i], &ids[j], ms);
            }
        }
        let nodes: Vec<&str> = ids.iter().map(String::as_str).collect();
        let orders = ring_orders_by_cost(&rtt, &nodes, None).unwrap();
        assert_eq!(orders.len(), 1);
        let best: Vec<&str> = orders[0].iter().map(String::as_str).collect();
        // 9 intra-region hops at 2 ms + 3 region crossings at 60 ms.
        assert_eq!(rtt.ring_rtt_ms(&best), Some(9 * 2 + 3 * 60));
    }
}
