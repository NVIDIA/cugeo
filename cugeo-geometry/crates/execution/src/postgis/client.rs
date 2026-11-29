// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! PostgreSQL connection, planning and binary COPY streaming.
//!
//! The connection owns a single-threaded tokio runtime and drives it only
//! inside calls, so the COPY stream is pulled one CopyData message at a time:
//! the server is backpressured through the socket instead of buffering the
//! result on the host.

use super::{
    copy_binary::{BatchBounds, CopyBinaryDecoder, CopyError, PgBatch},
    plan::{ColumnFacts, PlanError, PostgisScanPlan, PostgisSource},
};
use futures_util::StreamExt;
use std::{
    fmt,
    future::Future,
    io,
    pin::Pin,
    task::{ready, Context, Poll},
    time::Duration,
};
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio_postgres::{config::Host, CopyOutStream, NoTls};

/// Planning and scanning snapshot: one consistent, read-only view.
const BEGIN: &str = "START TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY";
const SNAPSHOT: &str =
    "SELECT current_setting('transaction_isolation'), current_setting('transaction_read_only')";
/// Succeeds only inside a transaction block, so it tells an idle session
/// (25P01) from a caller-opened transaction without changing either.
const IDLE_PROBE: &str = "SAVEPOINT cugeo_postgis_idle_probe";
const IDLE_PROBE_RELEASE: &str = "RELEASE SAVEPOINT cugeo_postgis_idle_probe";
const NO_ACTIVE_TRANSACTION: &str = "25P01";
const QUERY_CANCELED: &str = "57014";
/// How long an abandoned scan waits for the server to acknowledge its
/// cancel request (close the cancel connection).
const CANCEL_WAIT: Duration = Duration::from_secs(10);
const POSTGIS_SCHEMA: &str = "SELECT n.nspname FROM pg_catalog.pg_extension e \
     JOIN pg_catalog.pg_namespace n ON n.oid = e.extnamespace WHERE e.extname = 'postgis'";

#[derive(Debug)]
pub enum PostgisError {
    Io(String),
    /// A server or protocol error; `code` is the SQLSTATE when the server
    /// reported one.
    Postgres {
        code: Option<String>,
        message: String,
    },
    Plan(PlanError),
    Copy(CopyError),
    /// The connection is inside an unfinished scan, or was abandoned by one.
    Busy,
    /// The session is inside a transaction this connection did not open
    /// (for example a caller's `BEGIN` through
    /// [`PostgisConnection::execute_batch`]); planning and scanning need
    /// their own snapshot and leave the caller's transaction untouched.
    NotIdle,
    /// The session does not provide what planning or decoding assumes.
    Session(String),
    /// Ending a scan or plan transaction failed, or an abandoned scan's
    /// cancel was not acknowledged, so the session state is unknown. The
    /// connection refuses further work; reconnect.
    Broken(String),
}

impl fmt::Display for PostgisError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(message) => write!(f, "PostgreSQL connection: {message}"),
            Self::Postgres {
                code: Some(code),
                message,
            } => write!(f, "PostgreSQL {code}: {message}"),
            Self::Postgres {
                code: None,
                message,
            } => write!(f, "PostgreSQL: {message}"),
            Self::Plan(error) => error.fmt(f),
            Self::Copy(error) => error.fmt(f),
            Self::Busy => f.write_str("PostgreSQL connection is busy with another scan"),
            Self::NotIdle => f.write_str(
                "PostgreSQL session is inside a transaction; planning and scanning need an idle session",
            ),
            Self::Session(message) => write!(f, "unsupported PostgreSQL session: {message}"),
            Self::Broken(message) => write!(f, "PostgreSQL connection is broken: {message}"),
        }
    }
}

impl std::error::Error for PostgisError {}

impl From<tokio_postgres::Error> for PostgisError {
    fn from(error: tokio_postgres::Error) -> Self {
        let (code, message) = match error.as_db_error() {
            Some(db) => (Some(db.code().code().to_string()), db.message().to_string()),
            None => (None, error.to_string()),
        };
        Self::Postgres { code, message }
    }
}

impl From<PlanError> for PostgisError {
    fn from(error: PlanError) -> Self {
        Self::Plan(error)
    }
}

impl From<CopyError> for PostgisError {
    fn from(error: CopyError) -> Self {
        Self::Copy(error)
    }
}

impl PostgisError {
    /// SQLSTATE of a server error.
    pub fn sqlstate(&self) -> Option<&str> {
        match self {
            Self::Postgres { code, .. } => code.as_deref(),
            _ => None,
        }
    }
}

type Result<T> = std::result::Result<T, PostgisError>;

/// A caller byte stream to the server.
pub trait PostgresStream: AsyncRead + AsyncWrite + Unpin + Send {}
impl<S: AsyncRead + AsyncWrite + Unpin + Send> PostgresStream for S {}

type BoxedStream = Box<dyn PostgresStream>;
type Opener = Box<dyn Fn() -> Pin<Box<dyn Future<Output = io::Result<BoxedStream>>>> + Send>;

pub struct PostgisConnection {
    runtime: tokio::runtime::Runtime,
    client: tokio_postgres::Client,
    /// Opens a new stream to the same server, for cancel requests.
    open: Opener,
    busy: bool,
    broken: Option<String>,
}

impl PostgisConnection {
    fn runtime() -> Result<tokio::runtime::Runtime> {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|error| PostgisError::Io(error.to_string()))
    }

    /// Connect over TCP or a Unix socket with a libpq-style configuration
    /// string (`host=... port=... user=... dbname=...`). Exactly one `host`
    /// is required (a directory path selects a Unix socket); `hostaddr`,
    /// multiple hosts and TLS are not supported.
    ///
    /// # Errors
    /// Returns configuration/session errors for unsupported host/TLS settings,
    /// I/O or server connection errors, or incompatible server encoding/time settings.
    pub fn connect(config: &str) -> Result<Self> {
        let parsed: tokio_postgres::Config = config.parse()?;
        let unsupported = |what: &str| PostgisError::Session(format!("connect: {what}"));
        if !parsed.get_hostaddrs().is_empty() {
            return Err(unsupported("hostaddr is not supported"));
        }
        let [host] = parsed.get_hosts() else {
            return Err(unsupported("exactly one host is required"));
        };
        let port = match parsed.get_ports() {
            [] => 5432,
            [port] => *port,
            _ => return Err(unsupported("exactly one port is allowed")),
        };
        match host.clone() {
            Host::Tcp(name) => Self::connect_raw(config, move || {
                let name = name.clone();
                async move {
                    let stream = tokio::net::TcpStream::connect((name.as_str(), port)).await?;
                    stream.set_nodelay(true)?;
                    Ok(stream)
                }
            }),
            #[cfg(unix)]
            Host::Unix(directory) => {
                let path = directory.join(format!(".s.PGSQL.{port}"));
                Self::connect_raw(config, move || {
                    tokio::net::UnixStream::connect(path.clone())
                })
            }
            #[cfg(not(unix))]
            Host::Unix(_) => Err(unsupported(
                "Unix sockets are not supported on this platform",
            )),
        }
    }

    /// Connect over caller-built byte streams (for example a relay into a
    /// container without a network). `open` runs on this connection's
    /// runtime, once for the session and again for each cancel request an
    /// abandoned scan sends. A cancel stream must deliver the server's
    /// end-of-stream after its write half is shut down: that is how the
    /// cancel is known to have reached the server.
    ///
    /// # Errors
    /// Returns I/O/runtime, configuration or server connection errors, or a
    /// session error unless the server uses UTF-8 and integer datetimes.
    pub fn connect_raw<F, Fut, S>(config: &str, open: F) -> Result<Self>
    where
        F: Fn() -> Fut + Send + 'static,
        Fut: Future<Output = io::Result<S>> + 'static,
        S: PostgresStream + 'static,
    {
        let open: Opener = Box::new(move || {
            let stream = open();
            Box::pin(async move { Ok(Box::new(stream.await?) as BoxedStream) })
        });
        let runtime = Self::runtime()?;
        let config: tokio_postgres::Config = config.parse()?;
        let (client, connection) = runtime.block_on(async {
            let stream = open()
                .await
                .map_err(|error| PostgisError::Io(error.to_string()))?;
            config
                .connect_raw(stream, NoTls)
                .await
                .map_err(PostgisError::from)
        })?;
        runtime.spawn(connection);
        let connection = Self {
            runtime,
            client,
            open,
            busy: false,
            broken: None,
        };
        connection.ready()
    }

    fn ready(self) -> Result<Self> {
        // Binary COPY carries text in the client encoding and dates in the
        // server's integer form; require what the decoder assumes.
        let settings = self.runtime.block_on(self.client.query_one(
            "SELECT current_setting('client_encoding'), current_setting('integer_datetimes')",
            &[],
        ))?;
        let encoding: String = settings.get(0);
        let integer_datetimes: String = settings.get(1);
        if encoding != "UTF8" || integer_datetimes != "on" {
            return Err(PostgisError::Session(format!(
                "client_encoding {encoding}, integer_datetimes {integer_datetimes}"
            )));
        }
        Ok(self)
    }

    /// Run SQL that returns no rows (setup, tests). Not used by planning.
    ///
    /// # Errors
    /// Returns a session error if busy/broken, or the server/transport error.
    pub fn execute_batch(&mut self, sql: &str) -> Result<()> {
        self.idle()?;
        Ok(self.runtime.block_on(self.client.batch_execute(sql))?)
    }

    /// Run a parameterless query and return every row's text columns (NULL
    /// as `None`). For small oracle answers, not for ingest.
    ///
    /// # Errors
    /// Returns a session error if busy/broken, or the server/transport error.
    pub fn query_text(&mut self, sql: &str) -> Result<Vec<Vec<Option<String>>>> {
        self.idle()?;
        let rows = self
            .runtime
            .block_on(self.client.simple_query(sql))?
            .into_iter()
            .filter_map(|message| match message {
                tokio_postgres::SimpleQueryMessage::Row(row) => Some(
                    (0..row.len())
                        .map(|index| row.get(index).map(str::to_string))
                        .collect(),
                ),
                _ => None,
            })
            .collect();
        Ok(rows)
    }

    fn idle(&self) -> Result<()> {
        if let Some(reason) = &self.broken {
            Err(PostgisError::Broken(reason.clone()))
        } else if self.busy {
            Err(PostgisError::Busy)
        } else {
            Ok(())
        }
    }

    fn mark_broken(&mut self, reason: String) {
        self.broken.get_or_insert(reason);
    }

    /// Open this connection's read-only snapshot. The session must be idle
    /// (not inside any transaction), and the snapshot must really be
    /// `REPEATABLE READ` and read-only; otherwise nothing is left open.
    fn begin(&mut self) -> Result<()> {
        self.idle()?;
        match self.runtime.block_on(self.client.batch_execute(IDLE_PROBE)) {
            Err(error)
                if error.as_db_error().map(|db| db.code().code())
                    == Some(NO_ACTIVE_TRANSACTION) => {}
            Ok(()) => {
                // A caller's transaction is open; undo only the probe.
                if let Err(error) = self
                    .runtime
                    .block_on(self.client.batch_execute(IDLE_PROBE_RELEASE))
                {
                    self.mark_broken(format!("releasing the idle probe: {error}"));
                    return Err(error.into());
                }
                return Err(PostgisError::NotIdle);
            }
            // Includes 25P02: a caller's transaction that already failed.
            Err(error) if error.as_db_error().is_some() => return Err(PostgisError::NotIdle),
            Err(error) => return Err(error.into()),
        }
        self.runtime.block_on(self.client.batch_execute(BEGIN))?;
        let checked = match self.runtime.block_on(self.client.query_one(SNAPSHOT, &[])) {
            Ok(row) => {
                let isolation: String = row.get(0);
                let read_only: String = row.get(1);
                if isolation == "repeatable read" && read_only == "on" {
                    Ok(())
                } else {
                    Err(PostgisError::Session(format!(
                        "snapshot is {isolation}, read_only {read_only}; \
                         expected repeatable read, read_only on"
                    )))
                }
            }
            Err(error) => Err(error.into()),
        };
        if checked.is_err() {
            self.end(false)?;
        }
        checked
    }

    /// End this connection's snapshot. A failure leaves the session in an
    /// unknown state, so the connection is marked broken.
    fn end(&mut self, commit: bool) -> Result<()> {
        let result = if commit {
            self.runtime.block_on(self.client.batch_execute("COMMIT"))
        } else {
            self.rollback()
        };
        result.map_err(|error| {
            let action = if commit { "COMMIT" } else { "ROLLBACK" };
            self.mark_broken(format!("{action} failed: {error}"));
            error.into()
        })
    }

    /// `ROLLBACK`, retried once if a cancel request aimed at an abandoned
    /// COPY landed on it instead (the retry then ends the aborted block).
    fn rollback(&self) -> std::result::Result<(), tokio_postgres::Error> {
        match self.runtime.block_on(self.client.batch_execute("ROLLBACK")) {
            Err(error)
                if error.as_db_error().map(|db| db.code().code()) == Some(QUERY_CANCELED) =>
            {
                self.runtime.block_on(self.client.batch_execute("ROLLBACK"))
            }
            result => result,
        }
    }

    /// Resolve `source` into a scan plan in a read-only snapshot.
    ///
    /// # Errors
    /// Returns session/transaction, server-description or typed scan-plan errors;
    /// transaction completion failures also propagate.
    pub fn plan(&mut self, source: &PostgisSource) -> Result<PostgisScanPlan> {
        self.begin()?;
        let planned = self.runtime.block_on(describe(&self.client, source));
        let end = self.end(planned.is_ok());
        let plan = planned?;
        end?;
        Ok(plan)
    }

    /// Stream `plan` as bounded batches. The scan re-describes the plan's
    /// `SELECT` in its own snapshot and fails with
    /// [`PlanError::SchemaChanged`] if the row description or any geometry
    /// SRID differs from the plan. The whole result is read by one COPY.
    ///
    /// # Errors
    /// Returns session/transaction or server COPY errors, or `PlanError::SchemaChanged`
    /// when the current row description, query or SRID differs from the plan.
    pub fn scan(&mut self, plan: &PostgisScanPlan, bounds: BatchBounds) -> Result<PostgisScan<'_>> {
        self.begin()?;
        let client = &self.client;
        let opened = self.runtime.block_on(async {
            let current = describe(client, plan.source()).await?;
            if current.columns() != plan.columns() || current.select_sql() != plan.select_sql() {
                return Err(PostgisError::Plan(PlanError::SchemaChanged));
            }
            let statement = client.prepare(&plan.copy_sql()).await?;
            Ok(client.copy_out(&statement).await?)
        });
        let stream = match opened {
            Ok(stream) => stream,
            Err(error) => {
                // The original error wins; a failed ROLLBACK marks the
                // connection broken.
                let _ = self.end(false);
                return Err(error);
            }
        };
        self.busy = true;
        Ok(PostgisScan {
            connection: self,
            stream: Some(Box::pin(stream)),
            decoder: CopyBinaryDecoder::new(plan.wire_types(), bounds),
            finished: false,
        })
    }

    /// Stop a COPY that is still streaming: ask the server to cancel it,
    /// wait for the cancel to be acknowledged, then drain what is already in
    /// flight. The transaction is ended by the caller.
    fn abandon_copy(&mut self, mut stream: Pin<Box<CopyOutStream>>) {
        let token = self.client.cancel_token();
        let open = (self.open)();
        let cancel = self.runtime.block_on(async {
            let stream = open.await.map_err(|error| error.to_string())?;
            match tokio::time::timeout(
                CANCEL_WAIT,
                token.cancel_query_raw(AwaitClose::new(stream), NoTls),
            )
            .await
            {
                Ok(Ok(())) => Ok(()),
                Ok(Err(error)) => Err(error.to_string()),
                Err(_) => Err(format!("not acknowledged within {CANCEL_WAIT:?}")),
            }
        });
        // Canceled or not, the stream ends (57014 or completion) once the
        // server stops sending.
        self.runtime.block_on(async {
            while let Some(message) = stream.next().await {
                if message.is_err() {
                    break;
                }
            }
        });
        if let Err(reason) = cancel {
            // A cancel that may still arrive could abort a later statement.
            self.mark_broken(format!("cancel of an abandoned scan: {reason}"));
        }
    }
}

/// Shuts down its write half, then reads to end-of-stream: the server closes
/// a cancel connection only after it has processed the request.
struct AwaitClose<S> {
    inner: S,
    write_closed: bool,
}

impl<S> AwaitClose<S> {
    fn new(inner: S) -> Self {
        Self {
            inner,
            write_closed: false,
        }
    }
}

impl<S: AsyncRead + Unpin> AsyncRead for AwaitClose<S> {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        Pin::new(&mut self.get_mut().inner).poll_read(cx, buf)
    }
}

impl<S: AsyncRead + AsyncWrite + Unpin> AsyncWrite for AwaitClose<S> {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.get_mut().inner).poll_write(cx, buf)
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.get_mut().inner).poll_flush(cx)
    }

    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        let this = self.get_mut();
        if !this.write_closed {
            ready!(Pin::new(&mut this.inner).poll_shutdown(cx))?;
            this.write_closed = true;
        }
        let mut scratch = [0u8; 64];
        loop {
            let mut buf = ReadBuf::new(&mut scratch);
            ready!(Pin::new(&mut this.inner).poll_read(cx, &mut buf))?;
            if buf.filled().is_empty() {
                return Poll::Ready(Ok(()));
            }
        }
    }
}

async fn describe(
    client: &tokio_postgres::Client,
    source: &PostgisSource,
) -> Result<PostgisScanPlan> {
    let postgis_schema = client
        .query_opt(POSTGIS_SCHEMA, &[])
        .await?
        .map(|row| row.get::<_, String>(0));
    let statement = client.prepare(&source.describe_sql()).await?;
    let facts: Vec<ColumnFacts> = statement
        .columns()
        .iter()
        .map(|column| ColumnFacts {
            name: column.name().to_string(),
            type_oid: column.type_().oid(),
            type_name: column.type_().name().to_string(),
            type_schema: column.type_().schema().to_string(),
            typmod: column.type_modifier(),
        })
        .collect();
    Ok(PostgisScanPlan::resolve(
        source,
        &facts,
        postgis_schema.as_deref(),
    )?)
}

/// An open binary COPY scan. Batches are decoded as the stream is pulled.
///
/// Dropping an unfinished scan, or any error, cancels the COPY on the server
/// and rolls its transaction back, so the connection is idle again without
/// reading the rest of the result. If ending the transaction fails, or the
/// cancel is not acknowledged, the connection is marked broken.
pub struct PostgisScan<'a> {
    connection: &'a mut PostgisConnection,
    /// Present while the server may still be sending COPY data.
    stream: Option<Pin<Box<CopyOutStream>>>,
    decoder: CopyBinaryDecoder,
    finished: bool,
}

impl PostgisScan<'_> {
    /// The next batch, or `None` after the last one. Any error ends the scan;
    /// a failed `COMMIT` after the last batch is returned as an error.
    ///
    /// # Errors
    /// Returns transport/server, COPY decode or transaction-completion errors;
    /// a failure ends the scan.
    pub fn next_batch(&mut self) -> Result<Option<PgBatch>> {
        if self.finished {
            return Ok(None);
        }
        match self.advance() {
            Ok(Some(batch)) => Ok(Some(batch)),
            Ok(None) => {
                self.close(true)?;
                Ok(None)
            }
            Err(error) => {
                // The scan error wins; a failed ROLLBACK marks the
                // connection broken.
                let _ = self.close(false);
                Err(error)
            }
        }
    }

    fn advance(&mut self) -> Result<Option<PgBatch>> {
        loop {
            if let Some(batch) = self.decoder.pop_batch() {
                return Ok(Some(batch));
            }
            let Some(stream) = self.stream.as_mut() else {
                return Ok(self.decoder.finish()?);
            };
            match self.connection.runtime.block_on(stream.next()) {
                Some(Ok(bytes)) => self.decoder.push(&bytes)?,
                Some(Err(error)) => {
                    self.stream = None;
                    return Err(error.into());
                }
                None => {
                    self.stream = None;
                    if let Some(batch) = self.decoder.finish()? {
                        return Ok(Some(batch));
                    }
                    return Ok(None);
                }
            }
        }
    }

    fn close(&mut self, commit: bool) -> Result<()> {
        if self.finished {
            return Ok(());
        }
        self.finished = true;
        let connection = &mut *self.connection;
        let streaming = self.stream.take();
        let commit = commit && streaming.is_none();
        if let Some(stream) = streaming {
            connection.abandon_copy(stream);
        }
        let end = connection.end(commit);
        connection.busy = false;
        end
    }
}

impl Iterator for PostgisScan<'_> {
    type Item = Result<PgBatch>;

    fn next(&mut self) -> Option<Self::Item> {
        self.next_batch().transpose()
    }
}

impl Drop for PostgisScan<'_> {
    fn drop(&mut self) {
        // Errors mark the connection broken; there is no caller to return to.
        let _ = self.close(false);
    }
}
