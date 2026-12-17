use super::*;

#[tokio::test]
async fn cancellation_before_audio_releases_the_backend_even_if_input_is_retained() {
    let backend = SpeechRecognitionBackend::new("speech", Arc::new(tests::FakeModel::default()), 1);
    let context = InferenceRequestContext::new();
    let mut session = backend
        .realtime_transcription(RealtimeTranscriptionConfig::new("speech"), context.clone())
        .await
        .unwrap();
    context.cancel();
    tokio::time::timeout(Duration::from_secs(5), session.input.closed())
        .await
        .unwrap();
    assert!(session.output.recv().await.is_none());
}

#[tokio::test]
async fn cancellation_unblocks_a_full_output_queue() {
    let (output, mut received) = mpsc::channel(1);
    output.send(RealtimeOutput::CommitEmpty).await.unwrap();
    let cancellation = CancellationToken::new();
    let live = LiveSession {
        transcribe: Arc::new(|_, _, _| unreachable!("test sends output directly")),
        lanes: Arc::new(Semaphore::new(1)),
        runtime: tokio::runtime::Handle::current(),
        cancellation: cancellation.clone(),
        idle_timeout: Duration::from_secs(30),
        output,
        whole_windows: false,
    };
    let task = task::spawn_blocking(move || live.send(RealtimeOutput::CommitEmpty));
    cancellation.cancel();
    tokio::time::timeout(Duration::from_secs(5), task)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(received.recv().await, Some(RealtimeOutput::CommitEmpty));
    assert!(received.recv().await.is_none());
}

#[tokio::test]
async fn text_only_worker_keeps_session_open_until_cancelled_pass_exits() {
    use std::sync::Mutex;
    use tokio::sync::oneshot;

    let (started, wait_for_start) = oneshot::channel();
    let (observed, wait_for_cancellation) = oneshot::channel();
    let (finish, wait_for_finish) = oneshot::channel();
    let pass = Mutex::new(Some((started, observed, wait_for_finish)));
    let backend = LiveSpeechBackend::without_segment_times(1, move |_, _, cancellation| {
        let (started, observed, wait_for_finish) = pass.lock().unwrap().take().unwrap();
        started.send(()).unwrap();
        tokio::runtime::Handle::current().block_on(async {
            cancellation.cancelled().await;
            observed.send(()).unwrap();
            wait_for_finish.await.unwrap();
        });
        anyhow::bail!("cancelled");
    });
    let context = InferenceRequestContext::new();
    let mut config = RealtimeTranscriptionConfig::new("speech");
    config.turn_detection = None;
    config.input_sample_rate = 16_000;
    config.step_ms = Some(500);
    let mut session = backend.start(config, context.clone());
    tokio::time::timeout(Duration::from_secs(5), async {
        session
            .input
            .send(RealtimeInput::Audio(vec![2000; 16_000]))
            .await
            .unwrap();
        wait_for_start.await.unwrap();
        context.cancel();
        wait_for_cancellation.await.unwrap();
        assert!(!session.output.is_closed());
        finish.send(()).unwrap();
        assert!(session.output.recv().await.is_none());
    })
    .await
    .unwrap();
}
