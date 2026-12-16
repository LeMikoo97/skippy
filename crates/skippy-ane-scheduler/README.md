# skippy-ane-scheduler

Std-only Apple Neural Engine specialisation (`ane_plan` and `ane_scheduler`)
built over the generic [`skippy-offload`](../skippy-offload/README.md) device
scheduler (`AppleNeuralEngine: OffloadDevice`).

`skippy-scheduler` re-exports `ane_plan` and `ane_scheduler` so existing callers
through `skippy_scheduler` and `skippy_api::ane` see the same types without a
crate dependency cycle between `skippy-ane`, `skippy-runtime`, and
`skippy-scheduler`.
