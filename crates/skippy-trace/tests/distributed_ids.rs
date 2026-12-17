use std::{env, fs, process::Command};

use skippy_trace::{Frame, SpanContext};

#[test]
fn independent_stages_allocate_distinct_children_of_one_remote_parent() {
    const OUTPUT: &str = "SKIPPY_TEST_STAGE_SPAN_OUTPUT";
    if let Some(path) = env::var_os(OUTPUT) {
        let parent = SpanContext::from_traceparent(
            "00-0123456789abcdef0123456789abcdef-0000000000000001-01",
            None,
        )
        .unwrap();
        let child = Frame::from_remote_parent(parent.clone());
        assert_eq!(child.context().trace_id, parent.trace_id);
        assert_eq!(child.parent_span_id(), Some(parent.span_id));
        assert_ne!(child.context().span_id, parent.span_id);
        fs::write(path, child.context().span_id.as_bytes()).unwrap();
        return;
    }

    // Each fresh process allocates its first span for the same incoming request.
    let dir = tempfile::tempdir().unwrap();
    let stage = |name: &str| {
        let path = dir.path().join(name);
        let status = Command::new(env::current_exe().unwrap())
            .args([
                "--exact",
                "independent_stages_allocate_distinct_children_of_one_remote_parent",
            ])
            .env(OUTPUT, &path)
            .status()
            .unwrap();
        assert!(status.success());
        fs::read(path).unwrap()
    };
    assert_ne!(stage("first"), stage("second"));
}
