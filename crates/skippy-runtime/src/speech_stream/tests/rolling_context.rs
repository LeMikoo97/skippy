use super::*;

/// The newest confirmed segment remains the transcription context.
#[test]
fn the_newest_confirmed_segment_remains_as_transcription_context() {
    let mut script = Script::new(vec![
        vec![(1_000, " A B")],
        vec![(2_000, " A B")],
        vec![(3_000, " A B")],
        vec![(3_000, " A B"), (4_000, " C")],
        vec![(1_900, " C D")],
    ]);
    let mut transcribe = |s: &[f32], o: &TranscriptionOptions| script.transcribe(s, o);
    let mut stream = SpeechStream::new(SpeechStreamConfig {
        trim_after_ms: 2_500,
        max_buffer_ms: 8_000,
        ..manual()
    });
    let mut events = Vec::new();
    for pass in 1..=5 {
        events.extend(stream.push(&loud(1_000), &mut transcribe).unwrap());
        if pass == 3 {
            assert_eq!(stream.buffer.len(), 3_000 * MS);
            assert_eq!(stream.buffer_start, 0);
            assert_eq!(stream.confirmed_in_buffer, 2);
        } else if pass == 4 {
            assert_eq!(stream.buffer.len(), 1_000 * MS);
            assert_eq!(stream.buffer_start, 3_000 * MS as u64);
            assert_eq!(stream.confirmed_in_buffer, 0);
        }
    }
    events.extend(stream.commit(&mut transcribe).unwrap());
    assert_eq!(deltas(&events).concat(), "A B C D");
    assert_eq!(script.seen[3], (4_000 * MS, None));
    assert_eq!(script.seen[4], (2_000 * MS, Some("A B".into())));
}

/// A future-only later segment cannot leave an empty context window.
#[test]
fn a_future_only_later_segment_cannot_leave_an_empty_context_window() {
    let mut script = Script::new(vec![vec![(2_000, " A"), (5_000, " B")]]);
    let mut transcribe = |s: &[f32], o: &TranscriptionOptions| script.transcribe(s, o);
    let mut stream = SpeechStream::new(SpeechStreamConfig {
        trim_after_ms: 1_500,
        ..manual()
    });
    stream.push(&loud(1_000), &mut transcribe).unwrap();
    let events = stream.push(&loud(1_000), &mut transcribe).unwrap();
    assert_eq!(deltas(&events).concat(), "A B");
    assert_eq!(stream.buffer.len(), 2_000 * MS);
    assert_eq!(stream.buffer_start, 0);
    assert_eq!(stream.confirmed_in_buffer, 2);
    // Once real audio exists after A, it can be removed while B stays owned.
    stream.push(&loud(1_000), &mut transcribe).unwrap();
    assert_eq!(stream.buffer.len(), 1_000 * MS);
    assert_eq!(stream.buffer_start, 2_000 * MS as u64);
    assert_eq!(stream.confirmed_in_buffer, 1);
}

/// A permanently single segment still obeys the hard window bound.
#[test]
fn a_permanently_single_segment_still_obeys_the_hard_window_bound() {
    // The settling pass and the final pass hear the retained window, which
    // holds no new words.
    let mut script = Script::new(vec![vec![(900, " A B")], vec![(900, " A B")], vec![]]);
    let mut transcribe = |s: &[f32], o: &TranscriptionOptions| script.transcribe(s, o);
    let mut stream = SpeechStream::new(SpeechStreamConfig {
        trim_after_ms: 1_500,
        max_buffer_ms: 3_500,
        ..manual()
    });
    let mut events = Vec::new();
    for pass in 1..=4 {
        events.extend(stream.push(&loud(1_000), &mut transcribe).unwrap());
        if pass == 3 {
            assert_eq!(stream.buffer.len(), 3_000 * MS);
            assert_eq!(stream.confirmed_in_buffer, 2);
        }
    }
    // The hard bound still settles the window, confirms `A B`, and leaves
    // the turn open with the newest window retained for the next pass. The
    // segment ends after the cut, so its audio stays and its words stay owned.
    assert_eq!(stream.buffer.len(), 3_500 * MS);
    assert_eq!(stream.buffer_start, 500 * MS as u64);
    assert_eq!(stream.confirmed_in_buffer, 2);
    // The last pass heard nothing, so the owners are omitted, not observed.
    assert_eq!(stream.confirmed_prefix.observed_len(), 0);
    events.extend(stream.commit(&mut transcribe).unwrap());
    assert_eq!(deltas(&events).concat(), "A B");
}

/// Words whose audio survives an overflow are not confirmed a second time.
#[test]
fn an_overflow_does_not_reconfirm_words_in_the_retained_audio() {
    // The overflow at 4 s keeps the audio from 0.5 s, so the next window
    // hears `A B` again, now ending at 0.4 s. Its words are still owned.
    let mut script = Script::new(vec![
        vec![(900, " A B")],
        vec![(900, " A B")],
        vec![(900, " A B")],
        vec![(900, " A B")],
        vec![(400, " A B")],
        vec![],
    ]);
    let mut transcribe = |s: &[f32], o: &TranscriptionOptions| script.transcribe(s, o);
    let mut stream = SpeechStream::new(SpeechStreamConfig {
        trim_after_ms: 1_500,
        max_buffer_ms: 3_500,
        ..manual()
    });
    let mut events = Vec::new();
    for _ in 0..5 {
        events.extend(stream.push(&loud(1_000), &mut transcribe).unwrap());
    }
    events.extend(stream.commit(&mut transcribe).unwrap());
    assert_eq!(deltas(&events).concat(), "A B");
}

/// A step beyond the window still runs a pass before audio leaves it.
#[test]
fn a_step_beyond_the_window_is_clamped_to_it() {
    let mut script = Script::new(vec![vec![(900, " A B")]]);
    let mut transcribe = |s: &[f32], o: &TranscriptionOptions| script.transcribe(s, o);
    let mut stream = SpeechStream::new(SpeechStreamConfig {
        step_ms: 60_000,
        ..manual()
    });
    stream.push(&loud(31_000), &mut transcribe).unwrap();
    assert_eq!(script.seen.len(), 1);
    assert_eq!(script.seen[0].0, WHISPER_WINDOW_MS as usize * MS);
}

/// A slow step keeps every decoder input inside the whisper window.
#[test]
fn a_slow_step_keeps_every_decoder_input_inside_the_whisper_window() {
    // 36 s of audio at a 4 s step crosses the transcriber's 30 s window:
    // the settling passes must drain to the cap. Each second carries its
    // own constant level, so a decoder input's first sample names the
    // second where its window starts. The single segment answers from its
    // audio until the drain passes, after which the window holds no new
    // words.
    let mut script = Script::new(vec![
        vec![(900, " A B")],
        vec![(900, " A B")],
        vec![(900, " A B")],
        vec![(900, " A B")],
        vec![(900, " A B")],
        vec![(900, " A B")],
        vec![(900, " A B")],
        vec![],
    ]);
    let mut decoder_inputs: Vec<(usize, f32)> = Vec::new();
    let mut transcribe = |s: &[f32], o: &TranscriptionOptions| {
        decoder_inputs.push((s.len(), s.first().copied().unwrap_or(0.0)));
        script.transcribe(s, o)
    };
    let mut stream = SpeechStream::new(SpeechStreamConfig {
        step_ms: 4_000,
        ..manual()
    });
    let mut events = Vec::new();
    for second in 0..36u32 {
        let audio = vec![0.01 * (second as f32 + 1.0); 1_000 * MS];
        events.extend(stream.push(&audio, &mut transcribe).unwrap());
    }
    events.extend(stream.commit(&mut transcribe).unwrap());
    // Every pass (and the commit) must hear at most the transcriber's 30 s
    // window, and a settling pass must actually reach the cap rather than
    // trim early.
    for (samples, _) in &script.seen {
        assert!(
            *samples <= WHISPER_WINDOW_MS as usize * MS,
            "decoder input {samples} exceeds the whisper window"
        );
    }
    assert!(
        script
            .seen
            .iter()
            .any(|(samples, _)| *samples == WHISPER_WINDOW_MS as usize * MS),
        "a pass must be capped exactly at the whisper window: {:?}",
        script.seen
    );
    // The capped inputs must be the newest 30 s, not merely 30 s long: the
    // 32 s pass drains to the window starting at second 3, and the 36 s
    // pass settles on the window starting at second 7.
    let capped: Vec<f32> = decoder_inputs
        .iter()
        .filter(|(samples, _)| *samples == WHISPER_WINDOW_MS as usize * MS)
        .map(|(_, first)| *first)
        .collect();
    assert_eq!(
        capped,
        vec![0.01 * 3.0, 0.01 * 7.0],
        "capped inputs must start at the newest-window second: {:?}",
        decoder_inputs
    );
    assert_eq!(deltas(&events).concat(), "A B");
}

/// New speech behind a confirmed prefix whose audio left a capped window is kept.
#[test]
fn new_speech_survives_when_a_capped_window_evicts_the_confirmed_prefix() {
    let mut script = Script::new(vec![
        vec![(900, " A B")],
        vec![(900, " A B")],
        vec![(900, " A B")],
        vec![(900, " A B")],
        vec![(900, " A B")],
        vec![(900, " A B")],
        vec![(900, " A B")],
        vec![(29_000, " fresh words")],
        vec![(25_000, " fresh words"), (29_000, " today")],
        vec![(21_000, " fresh words"), (25_000, " today")],
    ]);
    let mut transcribe = |s: &[f32], o: &TranscriptionOptions| script.transcribe(s, o);
    let mut stream = SpeechStream::new(SpeechStreamConfig {
        step_ms: 4_000,
        ..manual()
    });
    let mut events = Vec::new();
    for pass in 1..=9 {
        let batch = stream.push(&loud(4_000), &mut transcribe).unwrap();
        if pass == 8 {
            assert_eq!(deltas(&batch), [" fresh words"]);
            assert_eq!(stream.confirmed_in_buffer, 2);
        } else if pass == 9 {
            assert_eq!(deltas(&batch), [" today"]);
        }
        events.extend(batch);
    }
    let done = stream.commit(&mut transcribe).unwrap();
    assert!(deltas(&done).is_empty());
    assert_eq!(
        done.last(),
        Some(&SpeechStreamEvent::Completed {
            turn: 0,
            transcript: "A B fresh words today".into(),
        })
    );
    events.extend(done);
    assert_eq!(deltas(&events).concat(), "A B fresh words today");
}

/// New speech survives when a final commit slices past the confirmed prefix.
#[test]
fn new_speech_survives_when_commit_slices_past_the_confirmed_prefix() {
    let mut script = Script::new(vec![
        vec![(900, " A B")],
        vec![(900, " A B")],
        vec![(900, " A B")],
        vec![(900, " A B")],
        vec![(900, " A B")],
        vec![(900, " A B")],
        vec![(900, " A B")],
        vec![(29_500, " final words")],
    ]);
    let mut transcribe = |s: &[f32], o: &TranscriptionOptions| script.transcribe(s, o);
    let mut stream = SpeechStream::new(SpeechStreamConfig {
        step_ms: 4_000,
        ..manual()
    });
    let mut events = Vec::new();
    for _ in 0..7 {
        events.extend(stream.push(&loud(4_000), &mut transcribe).unwrap());
    }
    // 3 s more crosses the 30 s window without triggering the 4 s pass cadence.
    events.extend(stream.push(&loud(3_000), &mut transcribe).unwrap());
    assert_eq!(deltas(&events), ["A B"]);
    let done = stream.commit(&mut transcribe).unwrap();
    assert_eq!(deltas(&done), [" final words"]);
    assert_eq!(
        done.last(),
        Some(&SpeechStreamEvent::Completed {
            turn: 0,
            transcript: "A B final words".into(),
        })
    );
    events.extend(done);
    assert_eq!(deltas(&events).concat(), "A B final words");
}

/// New speech survives after overflow drops move the window past an omitted prefix.
#[test]
fn new_speech_survives_after_an_overflow_advances_past_an_omitted_prefix() {
    let mut script = Script::new(vec![
        vec![(900, " A B")],
        vec![(900, " A B")],
        vec![],
        vec![],
        vec![],
        vec![(4_000, " fresh words")],
        vec![(3_000, " fresh words"), (3_400, " today")],
    ]);
    let mut transcribe = |s: &[f32], o: &TranscriptionOptions| script.transcribe(s, o);
    let mut stream = SpeechStream::new(SpeechStreamConfig {
        trim_after_ms: 1_500,
        max_buffer_ms: 3_500,
        ..manual()
    });
    let mut events = Vec::new();
    for pass in 1..=6 {
        let batch = stream.push(&loud(1_000), &mut transcribe).unwrap();
        if pass == 5 {
            assert_eq!(stream.buffer_start, 1_500 * MS as u64);
        } else if pass == 6 {
            assert_eq!(deltas(&batch), [" fresh words"]);
        }
        events.extend(batch);
    }
    let done = stream.commit(&mut transcribe).unwrap();
    assert_eq!(deltas(&done), [" today"]);
    assert_eq!(
        done.last(),
        Some(&SpeechStreamEvent::Completed {
            turn: 0,
            transcript: "A B fresh words today".into(),
        })
    );
    events.extend(done);
    assert_eq!(deltas(&events).concat(), "A B fresh words today");
}

/// An overflow on an unaligned prefix does not reconfirm words in retained audio.
#[test]
fn unaligned_overflow_retains_confirmed_ownership_for_surviving_audio() {
    for (max_buffer_ms, next_pass, expected_transcript) in [
        (
            3_500,
            vec![(400, " Beta"), (3_400, " fresh words")],
            "Alpha fresh words",
        ),
        (
            3_500,
            vec![(400, " Alpha"), (3_400, " fresh words")],
            "Alpha fresh words",
        ),
        (
            2_500,
            vec![(2_400, " fresh words"), (2_900, " today")],
            "Alpha fresh words today",
        ),
    ] {
        let mut script = Script::new(vec![
            vec![(900, " Alpha")],
            vec![(900, " Alpha")],
            vec![(900, " Beta"), (2_900, " fresh words")],
            vec![(900, " Beta"), (3_900, " fresh words")],
            next_pass,
        ]);
        let mut transcribe = |s: &[f32], o: &TranscriptionOptions| script.transcribe(s, o);
        let mut stream = SpeechStream::new(SpeechStreamConfig {
            trim_after_ms: 1_500,
            max_buffer_ms,
            ..manual()
        });
        let mut events = Vec::new();
        for _ in 0..4 {
            events.extend(stream.push(&loud(1_000), &mut transcribe).unwrap());
        }
        assert_eq!(deltas(&events).concat(), "Alpha fresh words");
        let done = stream.commit(&mut transcribe).unwrap();
        assert_eq!(
            done.last(),
            Some(&SpeechStreamEvent::Completed {
                turn: 0,
                transcript: expected_transcript.into(),
            })
        );
        events.extend(done);
        assert_eq!(deltas(&events).concat(), expected_transcript);
    }
}

/// Future-padded, zero-duration, negative, and merged unconfirmed segment ends still evict vanished audio.
#[test]
fn degenerate_and_merged_segment_timestamps_evict_once_confirmed_window_leaves() {
    for initial_end_ms in [30_000, i64::MAX, 0, -50] {
        let mut script = Script::new(vec![
            vec![(initial_end_ms, " A B")],
            vec![(initial_end_ms, " A B")],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![(3_500, " fresh words")],
            vec![(2_500, " fresh words"), (3_400, " today")],
        ]);
        let mut transcribe = |s: &[f32], o: &TranscriptionOptions| script.transcribe(s, o);
        let mut stream = SpeechStream::new(SpeechStreamConfig {
            trim_after_ms: 1_500,
            max_buffer_ms: 3_500,
            ..manual()
        });
        let mut events = Vec::new();
        for _ in 0..7 {
            events.extend(stream.push(&loud(1_000), &mut transcribe).unwrap());
        }
        events.extend(stream.commit(&mut transcribe).unwrap());
        assert_eq!(
            deltas(&events).concat(),
            "A B fresh words today",
            "initial_end_ms={initial_end_ms}"
        );
    }

    let mut merged = Script::new(vec![
        vec![(900, " A B")],
        vec![(900, " A B")],
        vec![(900, " A B")],
        vec![(900, " A B")],
        vec![(900, " A B")],
        vec![(900, " A B")],
        vec![(28_000, " A B flesh")],
        vec![(29_000, " fresh words today")],
    ]);
    let mut transcribe = |s: &[f32], o: &TranscriptionOptions| merged.transcribe(s, o);
    let mut stream = SpeechStream::new(SpeechStreamConfig {
        step_ms: 4_000,
        ..manual()
    });
    let mut events = Vec::new();
    for _ in 0..8 {
        events.extend(stream.push(&loud(4_000), &mut transcribe).unwrap());
    }
    assert_eq!(deltas(&events).concat(), "A B fresh words today");
}

/// Partial eviction across segments drops only the evicted segment's vanished prefix.
#[test]
fn partial_eviction_across_segments_preserves_new_speech_after_in_window_revision() {
    let mut script = Script::new(vec![
        vec![(900, " Alpha Beta C")],
        vec![(900, " Alpha Beta C"), (5_500, " Gamma")],
        vec![(5_500, " Alpha Beta C Gamma")],
        vec![(5_500, " Alpha Beta C Gamma")],
        vec![(5_500, " Alpha Beta C Gamma")],
        vec![(5_500, " Alpha Beta C Gamma")],
        vec![(5_500, " Alpha Beta C Gamma")],
        vec![(3_500, " Gemma"), (29_000, " fresh words today")],
    ]);
    let mut transcribe = |s: &[f32], o: &TranscriptionOptions| script.transcribe(s, o);
    let mut stream = SpeechStream::new(SpeechStreamConfig {
        step_ms: 4_000,
        ..manual()
    });
    let mut events = Vec::new();
    for _ in 0..8 {
        events.extend(stream.push(&loud(4_000), &mut transcribe).unwrap());
    }
    assert_eq!(
        deltas(&events).concat(),
        "Alpha Beta C Gamma fresh words today"
    );
}

/// An empty-output overflow does not freeze initial confirmation on later speech.
#[test]
fn an_unconfirmed_overflow_does_not_freeze_later_streaming_confirmation() {
    let mut script = Script::new(vec![
        vec![],
        vec![],
        vec![],
        vec![],
        vec![(4_500, " hello world")],
        vec![(5_500, " hello world")],
    ]);
    let mut transcribe = |s: &[f32], o: &TranscriptionOptions| script.transcribe(s, o);
    let mut stream = SpeechStream::new(SpeechStreamConfig {
        max_buffer_ms: 3_500,
        ..manual()
    });
    let mut events = Vec::new();
    for _ in 0..6 {
        events.extend(stream.push(&loud(1_000), &mut transcribe).unwrap());
    }
    assert_eq!(deltas(&events), ["hello world"]);
}
