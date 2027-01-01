//! Wave 4 parity tests for `directed_chinese_postman` completing `hbllm/hcir/algorithms/paths.py`.

use std::collections::BTreeMap;

use hbllm_hcir_graph::directed_chinese_postman;

fn s(x: &str) -> String {
    x.to_string()
}

#[test]
fn w4_directed_chinese_postman_balanced_unbalanced_and_disconnected() {
    // 1. Balanced Eulerian cycle: tour cost equals sum of edge weights (6.0).
    let tri = vec![
        (s("A"), s("B"), 1.0),
        (s("B"), s("C"), 2.0),
        (s("C"), s("A"), 3.0),
    ];
    let (cost, tour) = directed_chinese_postman(&tri).unwrap();
    assert!((cost - 6.0).abs() < 1e-12);
    assert_eq!(tour.len(), 3);
    assert_eq!(tour.first().unwrap().0, tour.last().unwrap().1);

    // 2. Unbalanced strongly-connected graph: adds cheapest return path (B->C->A = 2+3=5? Wait A->B twice!).
    let unbal = vec![
        (s("A"), s("B"), 1.0),
        (s("B"), s("C"), 2.0),
        (s("C"), s("A"), 3.0),
        (s("A"), s("B"), 1.0), // extra A->B means B needs 1 more outgoing, A needs 1 more incoming -> repeat B->C (2) + C->A (3) = +5
    ];
    let (ucost, utour) = directed_chinese_postman(&unbal).unwrap();
    assert!((ucost - (7.0 + 5.0)).abs() < 1e-12, "got {ucost}");
    assert_eq!(utour.len(), 6);
    assert_eq!(utour.first().unwrap().0, utour.last().unwrap().1);
    for w in utour.windows(2) {
        assert_eq!(w[0].1, w[1].0, "tour discontinuity");
    }
    let mut counts: BTreeMap<(String, String), usize> = BTreeMap::new();
    for e in utour {
        *counts.entry(e).or_insert(0) += 1;
    }
    assert!(counts[&(s("A"), s("B"))] >= 2);
    assert!(counts[&(s("B"), s("C"))] >= 2);
    assert!(counts[&(s("C"), s("A"))] >= 2);

    // 3. Not strongly connected -> INFINITY and empty tour.
    let one_way = vec![(s("A"), s("B"), 1.0), (s("B"), s("C"), 1.0)];
    let (icost, itour) = directed_chinese_postman(&one_way).unwrap();
    assert!(icost.is_infinite() && itour.is_empty());

    // 4. Negative or NaN weight rejected.
    assert!(directed_chinese_postman(&[(s("A"), s("B"), -1.0)]).is_err());
    assert!(directed_chinese_postman(&[(s("A"), s("B"), f64::NAN)]).is_err());
}
