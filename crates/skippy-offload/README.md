# skippy-offload

Std-only generic device offload work-unit planning (`plan`) and runtime dispatch
coordination (`scheduler`) parameterised over [`OffloadDevice`].

Device integrations implement [`OffloadDevice`] and [`OffloadWorkload`] to
obtain a strongly typed [`OffloadScheduler<D>`] with checked admission views and
plans, online recursive-least-squares cost learning, contention-bounded and
work-balanced policies, lock-free external cost terms, and optional Tokio async
waiting (`async` feature).
