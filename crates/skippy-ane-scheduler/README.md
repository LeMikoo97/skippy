# skippy-ane-scheduler

Std-only work-unit planning (`ane_plan`) and runtime dispatch coordination
(`ane_scheduler`) for concurrent Apple Neural Engine workloads.

`skippy-scheduler` re-exports `ane_plan` and `ane_scheduler` so existing callers
through `skippy_scheduler` and `skippy_api::ane` see the same types without a
crate dependency cycle between `skippy-ane`, `skippy-runtime`, and
`skippy-scheduler`.
