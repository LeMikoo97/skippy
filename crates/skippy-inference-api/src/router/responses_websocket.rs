//! Direct Axum adapter for Responses over WebSocket.

use std::{collections::VecDeque, net::SocketAddr, sync::Arc, time::Duration};

use axum::{
    extract::{
        ConnectInfo, Extension, State,
        ws::{Message, Utf8Bytes, WebSocket, WebSocketUpgrade},
    },
    http::{HeaderMap, StatusCode},
    response::Response,
};
use futures_util::{Sink, SinkExt, StreamExt};
use serde_json::Value;
use tokio::{
    sync::{mpsc, oneshot},
    task::JoinSet,
};

use super::{FrontendState, agent_session_from_header};
use crate::{
    AgentSessionIdentity, InferenceError, InferenceErrorKind, InferenceFrontendRoute,
    InferenceLifecycleContext, InferenceRequestMethod,
    http_exchange::{HttpExchangePolicy, WebSocketTurnAdmission},
    request_lifecycle::RequestLifecycle,
    responses::{
        PendingResponseStorage, ResponsesSession, ResponsesSessionExecutor, WebSocketErrorEvent,
        caller_scope_for_http_peer, websocket_idle_timeout_error as idle_timeout_error,
    },
    wire_bytes::{WireBytesIncomplete, WireBytesTap},
};

const CONTROL_QUEUE: usize = 4;
const WRITER_SHUTDOWN_GRACE: Duration = Duration::from_secs(1);

enum OutboundFrame {
    Unobserved(Message),
    Tracked {
        text: Utf8Bytes,
        tap: Option<Box<WireBytesTap>>,
        storage: Option<Box<PendingResponseStorage>>,
        written: oneshot::Sender<Option<Box<WireBytesTap>>>,
    },
}

impl OutboundFrame {
    async fn write_to(self, sink: &mut (impl Sink<Message> + Unpin)) -> bool {
        match self {
            Self::Unobserved(message) => {
                let close = matches!(message, Message::Close(_));
                // Reading a peer Close queues the automatic reply in Tungstenite.
                if close && sink.flush().await.is_err() {
                    return false;
                }
                sink.send(message).await.is_ok() && !close
            }
            Self::Tracked {
                text,
                mut tap,
                storage,
                written,
            } => {
                if sink.send(Message::Text(text.clone())).await.is_err() {
                    if let Some(tap) = &mut tap {
                        tap.finish(Some(WireBytesIncomplete::TransportError));
                    }
                    return false;
                }
                if let Some(storage) = storage {
                    storage.commit();
                }
                if let Some(tap) = &mut tap {
                    tap.update(text.as_bytes());
                }
                let _ = written.send(tap);
                true
            }
        }
    }
}

pub(super) async fn responses_websocket(
    State(state): State<FrontendState>,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    headers: HeaderMap,
    upgrade: WebSocketUpgrade,
) -> Result<Response, InferenceError> {
    reject_cross_origin_upgrade(&headers)?;
    let header_session = agent_session_from_header(&state.config, &headers)?;
    let peer = connect_info.map(|Extension(ConnectInfo(addr))| addr.ip());
    let forwarded = crate::responses::FORWARDING_HEADERS
        .iter()
        .any(|name| headers.contains_key(*name));
    let caller_scope = caller_scope_for_http_peer(peer, forwarded);
    let max_message_bytes = state.config.max_request_body_bytes.max(1);
    let session_config = state.config.responses_websocket.clone();
    Ok(upgrade
        .max_message_size(max_message_bytes)
        .max_frame_size(max_message_bytes)
        .on_upgrade(move |socket| async move {
            let session = ResponsesSession::new(
                session_config,
                state.config.response_store.clone(),
                caller_scope,
            );
            let executor = ResponsesSessionExecutor::new(
                state.backend.clone(),
                state.config.backend_timeout,
                state.config.lifecycle_observer.clone(),
            );
            Connection::new(state, session, executor, header_session, headers)
                .run(socket)
                .await;
        }))
}

/// Browsers attach `Origin` to every WebSocket upgrade and never enforce CORS
/// on it, so a page on another site could otherwise drive this socket. A
/// request without `Origin` comes from a non-browser client and is allowed; a
/// browser origin is allowed when it is loopback or matches `Host`.
fn reject_cross_origin_upgrade(headers: &HeaderMap) -> Result<(), InferenceError> {
    let Some(origin) = headers.get(axum::http::header::ORIGIN) else {
        return Ok(());
    };
    let host = headers
        .get(axum::http::header::HOST)
        .and_then(|value| value.to_str().ok());
    if origin
        .to_str()
        .is_ok_and(|origin| crate::responses::websocket_origin_allowed(origin, host))
    {
        return Ok(());
    }
    Err(InferenceError::from_kind(
        StatusCode::FORBIDDEN,
        InferenceErrorKind::Permission,
        "cross-origin Responses WebSocket upgrade is not allowed",
    ))
}

struct Connection {
    state: FrontendState,
    session: ResponsesSession,
    executor: ResponsesSessionExecutor,
    header_session: Option<AgentSessionIdentity>,
    headers: Arc<HeaderMap>,
}

impl Connection {
    fn new(
        state: FrontendState,
        session: ResponsesSession,
        executor: ResponsesSessionExecutor,
        header_session: Option<AgentSessionIdentity>,
        headers: HeaderMap,
    ) -> Self {
        Self {
            state,
            session,
            executor,
            header_session,
            headers: Arc::new(headers),
        }
    }

    async fn run(self, socket: WebSocket) {
        let max_pending = self.session.config().max_pending_turns();
        let connection_lifetime = self.session.config().connection_lifetime();
        let outbound_capacity = self.session.config().max_outbound_events();
        let idle_timeout = self.session.config().idle_timeout();
        let deadline = tokio::time::sleep(connection_lifetime);
        tokio::pin!(deadline);
        let idle = tokio::time::sleep(idle_timeout);
        tokio::pin!(idle);
        let (mut sink, mut incoming) = socket.split();
        let (events_tx, mut events_rx) = mpsc::channel::<OutboundFrame>(outbound_capacity);
        let (control_tx, mut control_rx) = mpsc::channel::<OutboundFrame>(CONTROL_QUEUE);
        let mut writer = tokio::spawn(async move {
            let mut events_open = true;
            let mut control_open = true;
            loop {
                let message = tokio::select! {
                    biased;
                    message = control_rx.recv(), if control_open => match message {
                        Some(message) => message,
                        None => {
                            control_open = false;
                            continue;
                        }
                    },
                    message = events_rx.recv(), if events_open => match message {
                        Some(message) => message,
                        None => {
                            events_open = false;
                            continue;
                        }
                    },
                    else => break,
                };
                if !message.write_to(&mut sink).await {
                    break;
                }
            }
        });
        let _writer_abort = AbortTaskOnDrop(writer.abort_handle());

        let mut pending = VecDeque::new();
        let mut active = JoinSet::new();

        let exit = loop {
            tokio::select! {
                biased;
                () = &mut deadline => {
                    break ConnectionExit::Deadline;
                }
                _ = &mut writer => {
                    break ConnectionExit::WriterStopped;
                }
                () = &mut idle, if active.is_empty() => {
                    break ConnectionExit::Idle;
                }
                result = active.join_next(), if !active.is_empty() => {
                    let _ = result;
                    idle.as_mut().reset(tokio::time::Instant::now() + idle_timeout);
                    if !start_pending(
                        &mut pending,
                        &mut active,
                        &self,
                        events_tx.clone(),
                    ) {
                        break ConnectionExit::OutboundBackpressure;
                    }
                }
                message = incoming.next() => {
                    idle.as_mut().reset(tokio::time::Instant::now() + idle_timeout);
                    match message {
                        Some(Ok(message)) => {
                            if !self.handle_message(
                                message,
                                &mut pending,
                                &mut active,
                                max_pending,
                                &events_tx,
                                &control_tx,
                            ) {
                                break ConnectionExit::PeerClosed;
                            }
                        }
                        Some(Err(_)) | None => {
                            break ConnectionExit::PeerDisconnected;
                        }
                    }
                }
            }
        };

        active.abort_all();
        drop(active);
        drop(events_tx);
        if matches!(exit, ConnectionExit::Deadline) {
            let error = InferenceError::invalid_request(
                "Responses WebSocket connections are limited to 60 minutes",
            )
            .with_code("websocket_connection_limit_reached");
            let _ = try_send_error(&control_tx, &error);
            let _ = control_tx.try_send(OutboundFrame::Unobserved(Message::Close(None)));
        } else if matches!(exit, ConnectionExit::Idle) {
            let _ = try_send_error(&control_tx, &idle_timeout_error());
            let _ = control_tx.try_send(OutboundFrame::Unobserved(Message::Close(None)));
        } else if matches!(
            exit,
            ConnectionExit::PeerClosed | ConnectionExit::OutboundBackpressure
        ) {
            let _ = control_tx.try_send(OutboundFrame::Unobserved(Message::Close(None)));
        }
        drop(control_tx);

        if !matches!(exit, ConnectionExit::WriterStopped) {
            finish_writer(&mut writer, exit.flushes_writer()).await;
        }
    }

    fn handle_message(
        &self,
        message: Message,
        pending: &mut VecDeque<Value>,
        active: &mut JoinSet<()>,
        max_pending: usize,
        events: &mpsc::Sender<OutboundFrame>,
        control: &mpsc::Sender<OutboundFrame>,
    ) -> bool {
        match message {
            Message::Text(text) => self.handle_text(&text, pending, active, max_pending, events),
            // Tungstenite queues and flushes the matching Pong while reading.
            // Sending a second Pong here duplicates the protocol response.
            Message::Ping(_) => true,
            Message::Pong(_) => true,
            Message::Binary(_) => {
                let error = InferenceError::invalid_request(
                    "Responses WebSocket messages must be JSON text",
                );
                try_send_error(events, &error).is_ok()
            }
            Message::Close(frame) => {
                let _ = control.try_send(OutboundFrame::Unobserved(Message::Close(frame)));
                false
            }
        }
    }

    fn handle_text(
        &self,
        text: &str,
        pending: &mut VecDeque<Value>,
        active: &mut JoinSet<()>,
        max_pending: usize,
        events: &mpsc::Sender<OutboundFrame>,
    ) -> bool {
        let value = match serde_json::from_str::<Value>(text) {
            Ok(value) => value,
            Err(error) => {
                let error =
                    InferenceError::invalid_request(format!("invalid WebSocket JSON: {error}"));
                return try_send_error(events, &error).is_ok();
            }
        };
        if active.is_empty() {
            pending.push_back(value);
            return start_pending(pending, active, self, events.clone());
        }
        if pending.len() < max_pending {
            pending.push_back(value);
            return true;
        }
        self.session
            .evict_referenced(value.get("previous_response_id").and_then(Value::as_str));
        let error = InferenceError::from_kind(
            StatusCode::TOO_MANY_REQUESTS,
            InferenceErrorKind::RateLimit,
            "Responses WebSocket pending-turn queue is full",
        )
        .with_code("websocket_queue_full");
        try_send_error(events, &error).is_ok()
    }
}

#[derive(Clone, Copy)]
enum ConnectionExit {
    Deadline,
    Idle,
    WriterStopped,
    PeerClosed,
    PeerDisconnected,
    OutboundBackpressure,
}

impl ConnectionExit {
    fn flushes_writer(self) -> bool {
        matches!(
            self,
            Self::Deadline | Self::Idle | Self::PeerClosed | Self::OutboundBackpressure
        )
    }
}

fn start_pending(
    pending: &mut VecDeque<Value>,
    active: &mut JoinSet<()>,
    connection: &Connection,
    events: mpsc::Sender<OutboundFrame>,
) -> bool {
    while active.is_empty() {
        let Some(value) = pending.pop_front() else {
            return true;
        };
        let context = InferenceLifecycleContext::new(
            crate::generate_request_id(),
            InferenceRequestMethod::Post,
            InferenceFrontendRoute::Responses,
        );
        let mut request_lifecycle = RequestLifecycle::admit(
            connection.state.config.lifecycle_observer.clone(),
            context.clone(),
        );
        let policy = connection.state.config.http_exchange_policy.clone();
        let exchange = policy.as_ref().map(|_| {
            (
                Arc::clone(&connection.headers),
                serde_json::to_vec(&value).unwrap_or_default(),
            )
        });
        let prepared = match connection
            .session
            .prepare_create(value, connection.header_session.clone())
        {
            Ok(prepared) => prepared,
            Err(error) => {
                request_lifecycle.finish_with_usage(error.status(), None, None);
                if try_send_error(&events, &error).is_err() {
                    return false;
                }
                continue;
            }
        };
        let executor = connection.executor.clone();
        let session = connection.session.clone();
        let events = events.clone();
        active.spawn(async move {
            run_turn(
                executor,
                session,
                prepared,
                context,
                request_lifecycle,
                events,
                policy,
                exchange,
            )
            .await;
        });
    }
    true
}

#[allow(clippy::too_many_arguments)]
async fn run_turn(
    executor: ResponsesSessionExecutor,
    session: ResponsesSession,
    prepared: crate::responses::PreparedResponsesTurn,
    context: InferenceLifecycleContext,
    mut request_lifecycle: RequestLifecycle,
    events: mpsc::Sender<OutboundFrame>,
    policy: Option<Arc<dyn HttpExchangePolicy>>,
    exchange: Option<(Arc<HeaderMap>, Vec<u8>)>,
) {
    let previous_response_id = prepared.previous_response_id().map(ToString::to_string);
    let admission = match &exchange {
        Some((headers, body)) => {
            WebSocketTurnAdmission::admit(policy.as_ref(), headers, body, context.request_id).await
        }
        None => WebSocketTurnAdmission::default(),
    };
    let mut tap = admission
        .observer
        .clone()
        .map(|observer| Box::new(WireBytesTap::new(Some(observer))));
    if let Some(error) = &admission.denial {
        if let Some(observer) = &admission.observer {
            observer.response_status(error.status().as_u16());
        }
        session.evict_referenced(previous_response_id.as_deref());
        request_lifecycle.finish_with_usage(error.status(), None, None);
        let _ = send_error(&events, error, &mut tap).await;
        finish_turn_observation(tap);
        return;
    }
    if let Some(observer) = &admission.observer {
        observer.response_status(StatusCode::OK.as_u16());
    }
    let class = exchange
        .as_ref()
        .map(|(headers, _)| crate::InferenceRequestClass::from_headers(headers))
        .unwrap_or_default();
    admission
        .scope(async move {
            let mut execution = match executor.start(prepared, context, class).await {
                Ok(execution) => execution,
                Err(error) => {
                    session.evict_referenced(previous_response_id.as_deref());
                    request_lifecycle.finish_with_usage(error.status(), None, None);
                    let _ = send_error(&events, &error, &mut tap).await;
                    finish_turn_observation(tap);
                    return;
                }
            };
            request_lifecycle.transfer_to_stream();
            if send_events(&events, execution.start_events(), &mut tap, None)
                .await
                .is_err()
            {
                return;
            }
            while let Some((batch, storage)) = execution.next_websocket_events().await {
                if send_events(&events, batch, &mut tap, storage)
                    .await
                    .is_err()
                {
                    return;
                }
            }
            finish_turn_observation(tap);
            if execution.is_failed() {
                session.evict_referenced(previous_response_id.as_deref());
            }
        })
        .await;
}

async fn send_events(
    sender: &mpsc::Sender<OutboundFrame>,
    events: Vec<crate::responses::ResponsesStreamEvent>,
    tap: &mut Option<Box<WireBytesTap>>,
    mut storage: Option<PendingResponseStorage>,
) -> Result<(), ()> {
    for event in events {
        let storage = if event.event == "response.completed" {
            storage.take()
        } else {
            None
        };
        send_value(sender, event.data, tap, storage).await?;
    }
    Ok(())
}

async fn send_error(
    sender: &mpsc::Sender<OutboundFrame>,
    error: &InferenceError,
    tap: &mut Option<Box<WireBytesTap>>,
) -> Result<(), ()> {
    send_value(
        sender,
        WebSocketErrorEvent::from_error(error).into_value(),
        tap,
        None,
    )
    .await
}

fn try_send_error(sender: &mpsc::Sender<OutboundFrame>, error: &InferenceError) -> Result<(), ()> {
    sender
        .try_send(OutboundFrame::Unobserved(Message::Text(
            WebSocketErrorEvent::from_error(error)
                .into_value()
                .to_string()
                .into(),
        )))
        .map_err(|_| ())
}

/// Hold the tap in the writer until the socket has accepted and flushed the frame.
async fn send_value(
    sender: &mpsc::Sender<OutboundFrame>,
    value: Value,
    tap: &mut Option<Box<WireBytesTap>>,
    storage: Option<PendingResponseStorage>,
) -> Result<(), ()> {
    let text = value.to_string().into();
    if tap.is_none() && storage.is_none() {
        return sender
            .send(OutboundFrame::Unobserved(Message::Text(text)))
            .await
            .map_err(|_| ());
    }
    let (written, returned) = oneshot::channel();
    sender
        .send(OutboundFrame::Tracked {
            text,
            tap: tap.take(),
            storage: storage.map(Box::new),
            written,
        })
        .await
        .map_err(|_| ())?;
    *tap = returned.await.map_err(|_| ())?;
    Ok(())
}

fn finish_turn_observation(tap: Option<Box<WireBytesTap>>) {
    if let Some(mut tap) = tap {
        tap.finish(None);
    }
}

async fn finish_writer(writer: &mut tokio::task::JoinHandle<()>, flush: bool) {
    if flush {
        tokio::select! {
            biased;
            _ = &mut *writer => return,
            () = tokio::time::sleep(WRITER_SHUTDOWN_GRACE) => {}
        }
    }
    writer.abort();
}

struct AbortTaskOnDrop(tokio::task::AbortHandle);

impl Drop for AbortTaskOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

#[cfg(test)]
#[path = "responses_websocket/tests.rs"]
mod tests;
