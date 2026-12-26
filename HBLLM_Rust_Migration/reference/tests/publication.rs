// Single scoped document. Each &mut transition represents one atomic operation.
// A real adapter must enforce that operation across processes and durable restarts.
#[derive(Default)]
struct Projection {
    generation: u64,
    live: Option<&'static str>,
    pending: Option<u64>,
    visible: Option<(u64, &'static str)>,
}
impl Projection {
    fn commit(&mut self, text: Option<&'static str>) {
        self.generation = self.generation.checked_add(1).unwrap();
        self.live = text;
        self.pending = text.map(|_| self.generation);
        self.visible = None;
    }
    fn finish(&mut self, ticket: u64, text: &'static str) -> bool {
        if self.generation != ticket || self.pending != Some(ticket) || self.live.is_none() {
            return false;
        }
        self.visible = Some((ticket, text));
        self.pending = None;
        true
    }
}
#[test]
fn stale_worker_cannot_replace_published_result() {
    let mut p = Projection::default();
    p.commit(Some("r1"));
    p.commit(Some("replacement"));
    let old = (p.generation, p.live.unwrap());
    p.commit(Some("sunflower"));
    assert!(p.finish(3, "sunflower"));
    assert!(!p.finish(old.0, old.1));
    assert_eq!(p.visible, Some((3, "sunflower")));
    assert_eq!(p.pending, None);
}
#[test]
fn deletion_and_recreation_do_not_reuse_tickets() {
    let mut p = Projection::default();
    p.commit(Some("old"));
    p.commit(None);
    assert!(!p.finish(1, "old"));
    p.commit(Some("new"));
    assert!(!p.finish(1, "old"));
    assert_eq!(p.pending, Some(3));
    assert!(p.finish(3, "new"));
    assert!(!p.finish(3, "duplicate"));
    assert_eq!(p.visible, Some((3, "new")));
}
