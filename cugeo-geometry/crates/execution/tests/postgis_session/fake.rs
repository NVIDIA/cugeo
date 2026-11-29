// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! An in-process PostgreSQL server for the connector's session tests.
//!
//! It speaks frontend/backend protocol 3.0 over `tokio::io::duplex` streams:
//! startup, `CancelRequest` on a second stream, the simple query flow and the
//! extended flow (Parse, Describe, Bind, Execute, Sync) with binary COPY OUT.
//! Transaction state follows the protocol's `ReadyForQuery` status: a
//! transaction block opened by `BEGIN` or `START TRANSACTION` is idle (`I`),
//! open (`T`) or failed (`E`); `SAVEPOINT` outside a block is 25P01, any
//! statement in a failed block is 25P02, and a data-modifying statement in a
//! read-only transaction is 25006. A Parse message holds one statement (42601
//! otherwise). The server runs as tasks of the connection's own runtime, so it
//! advances only while the connector is inside a call.

use std::{
    collections::HashMap,
    io,
    sync::{Arc, Mutex, MutexGuard},
};
use tokio::io::{duplex, AsyncReadExt, AsyncWriteExt, DuplexStream};

pub const INT4: u32 = 23;
pub const TEXT: u32 = 25;

const BACKEND_KEY: (i32, i32) = (4242, 0x5eed_c0de);
const CANCEL_REQUEST: i32 = 80_877_102;
/// Chunks an endless COPY sends before it completes on its own.
const ENDLESS_CHUNKS: u64 = 20_000;

#[derive(Clone, Debug)]
pub struct Col {
    pub name: String,
    pub oid: u32,
    pub typmod: i32,
}

impl Col {
    pub fn new(name: &str, oid: u32, typmod: i32) -> Self {
        Self {
            name: name.into(),
            oid,
            typmod,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Txn {
    Idle,
    Open {
        read_only: bool,
        repeatable_read: bool,
    },
    Failed,
}

#[derive(Clone)]
pub enum CopyScript {
    /// These CopyData payloads, then CopyDone.
    Payloads(Vec<Vec<u8>>),
    /// A header, then `row(n)` for n = 0, 1, ... .
    Endless(fn(u64) -> Vec<u8>),
}

pub struct State {
    pub txn: Txn,
    /// A server that ignores a `BEGIN` mode reports the default for it: read
    /// write, read committed.
    pub ignores_read_only: bool,
    pub ignores_isolation: bool,
    /// The row description of every statement that is not a recognized one.
    pub source: Vec<Col>,
    pub postgis_schema: Option<String>,
    /// `(typname, schema)` of each non-built-in type OID in `source`.
    pub types: HashMap<u32, (String, String)>,
    pub copy: CopyScript,
    /// Fail the COPY with this SQLSTATE after sending this many payloads.
    pub copy_fails_after: Option<(usize, &'static str)>,
    /// A cancel request that arrives while the session is not streaming
    /// affects the next statement, as when it races a finishing COPY. When
    /// set, a cancel never interrupts a COPY.
    pub cancel_lands_late: bool,
    /// Statements containing this text fail with this SQLSTATE.
    pub reject: Vec<(&'static str, &'static str)>,
    /// Simple-query statements and Parse statements received, in order.
    pub simple: Vec<String>,
    pub parsed: Vec<String>,
    /// Cancel requests carrying this session's key.
    pub cancels: u32,
    /// COPY statements ended early by a cancel.
    pub interrupted: u32,
    /// COPY statements started.
    pub copies: u32,
    /// Data-modifying statements executed.
    pub writes: u32,
    streaming: bool,
    cancel_now: bool,
    cancel_next: bool,
}

#[derive(Clone)]
pub struct Server(Arc<Mutex<State>>);

impl Server {
    pub fn new() -> Self {
        Self(Arc::new(Mutex::new(State {
            txn: Txn::Idle,
            ignores_read_only: false,
            ignores_isolation: false,
            source: vec![Col::new("i", INT4, -1)],
            postgis_schema: Some("public".into()),
            types: HashMap::new(),
            copy: CopyScript::Payloads(vec![copy_header(), copy_trailer()]),
            copy_fails_after: None,
            cancel_lands_late: false,
            reject: Vec::new(),
            simple: Vec::new(),
            parsed: Vec::new(),
            cancels: 0,
            interrupted: 0,
            copies: 0,
            writes: 0,
            streaming: false,
            cancel_now: false,
            cancel_next: false,
        })))
    }

    pub fn state(&self) -> MutexGuard<'_, State> {
        self.0.lock().unwrap()
    }

    /// A stream opener for `PostgisConnection::connect_raw`: each call is a
    /// new connection to this server.
    pub fn opener(
        &self,
    ) -> impl Fn() -> std::pin::Pin<Box<dyn std::future::Future<Output = io::Result<DuplexStream>>>>
           + Send
           + 'static {
        let state = self.0.clone();
        move || {
            let state = state.clone();
            Box::pin(async move {
                let (client, server) = duplex(64 * 1024);
                tokio::spawn(async move {
                    let _ = serve(server, state).await;
                });
                Ok(client)
            })
        }
    }
}

// ---- SQL lexing -----------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Tok {
    Word(String),
    /// A double-quoted identifier, unescaped.
    Ident(String),
    /// A single-quoted string, unescaped.
    Str(String),
    Punct(char),
}

impl Tok {
    fn is_word(&self, text: &str) -> bool {
        matches!(self, Self::Word(word) if word.eq_ignore_ascii_case(text))
    }
}

/// Tokens of `sql` by PostgreSQL's lexical rules: quoted identifiers and
/// strings double their quote, `--` and `/* */` are comments. Each token comes
/// with its starting byte offset.
pub fn lex_with_offsets(sql: &str) -> Vec<(Tok, usize)> {
    let chars: Vec<(usize, char)> = sql.char_indices().collect();
    let mut tokens = Vec::new();
    let mut i = 0;
    let at = |i: usize| chars.get(i).map(|&(_, c)| c);
    while i < chars.len() {
        let (start, c) = chars[i];
        match c {
            c if c.is_whitespace() => i += 1,
            '-' if at(i + 1) == Some('-') => {
                while i < chars.len() && chars[i].1 != '\n' {
                    i += 1;
                }
            }
            '/' if at(i + 1) == Some('*') => {
                i += 2;
                while i < chars.len() && !(chars[i].1 == '*' && at(i + 1) == Some('/')) {
                    i += 1;
                }
                i += 2;
            }
            '"' | '\'' => {
                let mut text = String::new();
                i += 1;
                while i < chars.len() {
                    if chars[i].1 == c {
                        if at(i + 1) == Some(c) {
                            text.push(c);
                            i += 2;
                            continue;
                        }
                        break;
                    }
                    text.push(chars[i].1);
                    i += 1;
                }
                i += 1;
                tokens.push((
                    if c == '"' {
                        Tok::Ident(text)
                    } else {
                        Tok::Str(text)
                    },
                    start,
                ));
            }
            c if c.is_alphanumeric() || c == '_' || c == '$' => {
                let mut text = String::new();
                while let Some(c) = at(i).filter(|c| c.is_alphanumeric() || *c == '_' || *c == '$')
                {
                    text.push(c);
                    i += 1;
                }
                tokens.push((Tok::Word(text), start));
            }
            c => {
                tokens.push((Tok::Punct(c), start));
                i += 1;
            }
        }
    }
    tokens
}

pub fn lex(sql: &str) -> Vec<Tok> {
    lex_with_offsets(sql)
        .into_iter()
        .map(|(tok, _)| tok)
        .collect()
}

/// The statements of a simple query: `sql` split at `;` outside quotes and
/// comments.
fn statements(sql: &str) -> Vec<&str> {
    let tokens = lex_with_offsets(sql);
    let mut parts = Vec::new();
    let mut from = 0;
    for (tok, offset) in &tokens {
        if *tok == Tok::Punct(';') {
            parts.push(&sql[from..*offset]);
            from = offset + 1;
        }
    }
    parts.push(&sql[from..]);
    parts
        .into_iter()
        .filter(|part| !lex(part).is_empty())
        .collect()
}

// ---- Wire encoding --------------------------------------------------------

fn message(tag: u8, body: &[u8]) -> Vec<u8> {
    let mut out = vec![tag];
    out.extend(((body.len() + 4) as i32).to_be_bytes());
    out.extend(body);
    out
}

fn cstr(out: &mut Vec<u8>, text: &str) {
    out.extend(text.as_bytes());
    out.push(0);
}

fn ready(txn: Txn) -> Vec<u8> {
    message(
        b'Z',
        &[match txn {
            Txn::Idle => b'I',
            Txn::Open { .. } => b'T',
            Txn::Failed => b'E',
        }],
    )
}

fn error(code: &str, text: &str) -> Vec<u8> {
    let mut body = Vec::new();
    for (field, value) in [(b'S', "ERROR"), (b'V', "ERROR"), (b'C', code), (b'M', text)] {
        body.push(field);
        cstr(&mut body, value);
    }
    body.push(0);
    message(b'E', &body)
}

fn complete(tag: &str) -> Vec<u8> {
    let mut body = Vec::new();
    cstr(&mut body, tag);
    message(b'C', &body)
}

fn row_description(columns: &[Col]) -> Vec<u8> {
    let mut body = (columns.len() as i16).to_be_bytes().to_vec();
    for column in columns {
        cstr(&mut body, &column.name);
        body.extend(0i32.to_be_bytes());
        body.extend(0i16.to_be_bytes());
        body.extend(column.oid.to_be_bytes());
        body.extend((-1i16).to_be_bytes());
        body.extend(column.typmod.to_be_bytes());
        body.extend(0i16.to_be_bytes());
    }
    message(b'T', &body)
}

fn data_row(values: &[Option<&[u8]>]) -> Vec<u8> {
    let mut body = (values.len() as i16).to_be_bytes().to_vec();
    for value in values {
        match value {
            Some(bytes) => {
                body.extend((bytes.len() as i32).to_be_bytes());
                body.extend(*bytes);
            }
            None => body.extend((-1i32).to_be_bytes()),
        }
    }
    message(b'D', &body)
}

/// The binary COPY signature, flags and header extension length.
pub fn copy_header() -> Vec<u8> {
    let mut out = b"PGCOPY\n\xff\r\n\0".to_vec();
    out.extend([0u8; 8]);
    out
}

/// One tuple of binary COPY; `None` is NULL.
pub fn copy_tuple(fields: &[Option<&[u8]>]) -> Vec<u8> {
    let mut out = (fields.len() as i16).to_be_bytes().to_vec();
    for field in fields {
        match field {
            Some(bytes) => {
                out.extend((bytes.len() as i32).to_be_bytes());
                out.extend(*bytes);
            }
            None => out.extend((-1i32).to_be_bytes()),
        }
    }
    out
}

pub fn copy_trailer() -> Vec<u8> {
    (-1i16).to_be_bytes().to_vec()
}

// ---- Statements -----------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Begin,
    Savepoint,
    Release,
    Commit,
    Rollback,
    Copy,
    /// A statement with a fixed text answer (settings, snapshot, schema, ...).
    Text,
    /// The client's catalog lookup of a type it does not know, by OID.
    TypeInfo,
    Source,
}

fn kind(sql: &str) -> Kind {
    let tokens = lex(sql);
    let first = |word: &str| tokens.first().is_some_and(|tok| tok.is_word(word));
    if first("BEGIN") || (first("START") && tokens.get(1).is_some_and(|t| t.is_word("TRANSACTION")))
    {
        Kind::Begin
    } else if first("SAVEPOINT") {
        Kind::Savepoint
    } else if first("RELEASE") {
        Kind::Release
    } else if first("COMMIT") {
        Kind::Commit
    } else if first("ROLLBACK") {
        Kind::Rollback
    } else if first("COPY") {
        Kind::Copy
    } else if sql.contains("pg_catalog.pg_type") {
        Kind::TypeInfo
    } else if text_answer_key(sql).is_some() {
        Kind::Text
    } else {
        Kind::Source
    }
}

fn text_answer_key(sql: &str) -> Option<&'static str> {
    ["client_encoding", "transaction_isolation", "pg_extension"]
        .into_iter()
        .find(|key| sql.contains(key))
        .or_else(|| (sql == "SELECT 1").then_some("one"))
}

fn text_columns(names: &[&str]) -> Vec<Col> {
    names.iter().map(|name| Col::new(name, TEXT, -1)).collect()
}

/// The row description and rows of a text-answer statement.
fn text_answer(state: &State, sql: &str) -> (Vec<Col>, Vec<Vec<Option<String>>>) {
    match text_answer_key(sql).unwrap() {
        "client_encoding" => (
            text_columns(&["client_encoding", "integer_datetimes"]),
            vec![vec![Some("UTF8".into()), Some("on".into())]],
        ),
        "transaction_isolation" => {
            let (repeatable, read_only) = match state.txn {
                Txn::Open {
                    read_only,
                    repeatable_read,
                } => (repeatable_read, read_only),
                _ => (false, false),
            };
            (
                text_columns(&["isolation", "read_only"]),
                vec![vec![
                    Some(
                        if repeatable {
                            "repeatable read"
                        } else {
                            "read committed"
                        }
                        .into(),
                    ),
                    Some(if read_only { "on" } else { "off" }.into()),
                ]],
            )
        }
        "pg_extension" => (
            text_columns(&["nspname"]),
            state
                .postgis_schema
                .iter()
                .map(|schema| vec![Some(schema.clone())])
                .collect(),
        ),
        "one" => (text_columns(&["?column?"]), vec![vec![Some("1".into())]]),
        key => panic!("fake server: unexpected statement {key}: {sql}"),
    }
}

fn has_word(sql: &str, word: &str) -> bool {
    lex(sql).iter().any(|tok| tok.is_word(word))
}

// ---- Session --------------------------------------------------------------

async fn serve(mut io: DuplexStream, state: Arc<Mutex<State>>) -> io::Result<()> {
    let mut length = [0u8; 4];
    io.read_exact(&mut length).await?;
    let mut startup = vec![0u8; i32::from_be_bytes(length) as usize - 4];
    io.read_exact(&mut startup).await?;
    let word = |at: usize| i32::from_be_bytes(startup[at..at + 4].try_into().unwrap());
    if word(0) == CANCEL_REQUEST {
        // The request is processed before the stream closes: closing is the
        // acknowledgement.
        let mut state = state.lock().unwrap();
        if (word(4), word(8)) == BACKEND_KEY {
            state.cancels += 1;
            if state.streaming && !state.cancel_lands_late {
                state.cancel_now = true;
            } else {
                state.cancel_next = true;
            }
        }
        return Ok(());
    }
    let mut out = message(b'R', &0i32.to_be_bytes());
    for (name, value) in [("client_encoding", "UTF8"), ("integer_datetimes", "on")] {
        let mut body = Vec::new();
        cstr(&mut body, name);
        cstr(&mut body, value);
        out.extend(message(b'S', &body));
    }
    let mut key = BACKEND_KEY.0.to_be_bytes().to_vec();
    key.extend(BACKEND_KEY.1.to_be_bytes());
    out.extend(message(b'K', &key));
    out.extend(ready(Txn::Idle));
    io.write_all(&out).await?;

    let mut statements_by_name: HashMap<String, String> = HashMap::new();
    let mut portals: HashMap<String, (String, Vec<Vec<u8>>)> = HashMap::new();
    let mut skip_to_sync = false;
    loop {
        let tag = io.read_u8().await?;
        let length = io.read_i32().await?;
        let mut body = vec![0u8; length as usize - 4];
        io.read_exact(&mut body).await?;
        if skip_to_sync && tag != b'S' && tag != b'X' {
            continue;
        }
        let strings = || -> Vec<String> {
            body.split(|&b| b == 0)
                .map(|part| String::from_utf8_lossy(part).into_owned())
                .collect()
        };
        let mut out = Vec::new();
        match tag {
            b'X' => return Ok(()),
            b'H' => {}
            b'Q' => {
                let sql = strings().remove(0);
                simple_query(&state, &sql, &mut out);
            }
            b'P' => {
                let fields = strings();
                let (name, sql) = (fields[0].clone(), fields[1].clone());
                let mut state = state.lock().unwrap();
                state.parsed.push(sql.clone());
                if statements(&sql).len() > 1 {
                    out.extend(error(
                        "42601",
                        "cannot insert multiple commands into a prepared statement",
                    ));
                    skip_to_sync = true;
                } else {
                    statements_by_name.insert(name, sql);
                    out.extend(message(b'1', &[]));
                }
            }
            b'D' => {
                let name = strings()[0][1..].to_string();
                let sql = &statements_by_name[&name];
                describe(&state.lock().unwrap(), sql, &mut out);
            }
            b'B' => {
                let fields = strings();
                let after_names = fields[0].len() + fields[1].len() + 2;
                portals.insert(
                    fields[0].clone(),
                    (
                        statements_by_name[&fields[1]].clone(),
                        bind_parameters(&body[after_names..]),
                    ),
                );
                out.extend(message(b'2', &[]));
            }
            b'C' => out.extend(message(b'3', &[])),
            b'E' => {
                let (sql, parameters) = portals[&strings()[0]].clone();
                if !execute(&mut io, &state, &sql, &parameters, &mut out).await? {
                    skip_to_sync = true;
                }
            }
            b'S' => {
                skip_to_sync = false;
                out.extend(ready(state.lock().unwrap().txn));
            }
            other => panic!("fake server: unexpected message {:?}", other as char),
        }
        io.write_all(&out).await?;
    }
}

/// The parameter values of a Bind message, given its bytes after the portal and
/// statement names. Result formats must be binary, as the type lookup answer
/// assumes.
fn bind_parameters(mut rest: &[u8]) -> Vec<Vec<u8>> {
    let mut take = |count: usize| {
        let (head, tail) = rest.split_at(count);
        rest = tail;
        head.to_vec()
    };
    let formats = i16::from_be_bytes(take(2).try_into().unwrap());
    take(2 * formats as usize);
    let count = i16::from_be_bytes(take(2).try_into().unwrap());
    let parameters = (0..count)
        .map(|_| {
            let length = i32::from_be_bytes(take(4).try_into().unwrap());
            take(length.max(0) as usize)
        })
        .collect();
    let results = i16::from_be_bytes(take(2).try_into().unwrap());
    let formats: Vec<i16> = (0..results)
        .map(|_| i16::from_be_bytes(take(2).try_into().unwrap()))
        .collect();
    assert!(
        formats.iter().all(|&format| format == 1),
        "fake server: the type lookup answer is binary only"
    );
    parameters
}

const OID: u32 = 26;
const NAME: u32 = 19;
const CHAR: u32 = 18;

fn type_info_columns() -> Vec<Col> {
    [
        ("typname", NAME),
        ("typtype", CHAR),
        ("typelem", OID),
        ("rngsubtype", OID),
        ("typbasetype", OID),
        ("nspname", NAME),
        ("typrelid", OID),
    ]
    .map(|(name, oid)| Col::new(name, oid, -1))
    .into()
}

fn describe(state: &State, sql: &str, out: &mut Vec<u8>) {
    let parameters: &[u32] = if kind(sql) == Kind::TypeInfo {
        &[OID]
    } else {
        &[]
    };
    let mut body = (parameters.len() as i16).to_be_bytes().to_vec();
    for oid in parameters {
        body.extend(oid.to_be_bytes());
    }
    out.extend(message(b't', &body));
    match kind(sql) {
        Kind::TypeInfo => out.extend(row_description(&type_info_columns())),
        Kind::Text => out.extend(row_description(&text_answer(state, sql).0)),
        Kind::Source => out.extend(row_description(&state.source)),
        _ => out.extend(message(b'n', &[])),
    }
}

/// Apply a statement's transaction effects; `Err` is the SQLSTATE and text of
/// the error it raises.
fn guard(state: &mut State, sql: &str) -> Result<(), (&'static str, String)> {
    fn fail(
        state: &mut State,
        code: &'static str,
        text: String,
    ) -> Result<(), (&'static str, String)> {
        if matches!(state.txn, Txn::Open { .. }) {
            state.txn = Txn::Failed;
        }
        Err((code, text))
    }
    if state.txn == Txn::Failed {
        return Err((
            "25P02",
            "current transaction is aborted, commands ignored until end of transaction block"
                .into(),
        ));
    }
    if let Some(&(_, code)) = state.reject.iter().find(|(text, _)| sql.contains(text)) {
        return fail(state, code, "rejected".into());
    }
    let writes = ["INSERT", "UPDATE", "DELETE"]
        .iter()
        .any(|word| has_word(sql, word));
    if writes {
        if matches!(
            state.txn,
            Txn::Open {
                read_only: true,
                ..
            }
        ) {
            return fail(
                state,
                "25006",
                "cannot execute a write in a read-only transaction".into(),
            );
        }
        state.writes += 1;
    }
    Ok(())
}

fn simple_query(state: &Mutex<State>, sql: &str, out: &mut Vec<u8>) {
    let mut state = state.lock().unwrap();
    for statement in statements(sql) {
        state.simple.push(statement.to_string());
        let outcome = run_simple(&mut state, statement, out);
        if let Err((code, text)) = outcome {
            out.extend(error(code, &text));
            break;
        }
    }
    out.extend(ready(state.txn));
}

fn run_simple(
    state: &mut State,
    statement: &str,
    out: &mut Vec<u8>,
) -> Result<(), (&'static str, String)> {
    if std::mem::take(&mut state.cancel_next) {
        if matches!(state.txn, Txn::Open { .. }) {
            state.txn = Txn::Failed;
        }
        return Err(("57014", "canceling statement due to user request".into()));
    }
    let kind = kind(statement);
    match kind {
        Kind::Begin => {
            let tokens = lex(statement);
            let has = |a: &str, b: &str| {
                tokens
                    .windows(2)
                    .any(|pair| pair[0].is_word(a) && pair[1].is_word(b))
            };
            if state.txn == Txn::Idle {
                state.txn = Txn::Open {
                    read_only: !state.ignores_read_only && has("READ", "ONLY"),
                    repeatable_read: !state.ignores_isolation && has("REPEATABLE", "READ"),
                };
            }
            out.extend(complete("BEGIN"));
        }
        Kind::Commit | Kind::Rollback => {
            let tag = if state.txn == Txn::Failed {
                "ROLLBACK"
            } else {
                "COMMIT"
            };
            state.txn = Txn::Idle;
            out.extend(complete(if kind == Kind::Rollback {
                "ROLLBACK"
            } else {
                tag
            }));
        }
        Kind::Savepoint | Kind::Release => match state.txn {
            Txn::Idle => {
                return Err((
                    "25P01",
                    "SAVEPOINT can only be used in transaction blocks".into(),
                ))
            }
            Txn::Failed => guard(state, statement)?,
            Txn::Open { .. } => out.extend(complete(if kind == Kind::Savepoint {
                "SAVEPOINT"
            } else {
                "RELEASE"
            })),
        },
        Kind::TypeInfo => unreachable!("the type lookup is an extended-protocol statement"),
        Kind::Text => {
            guard(state, statement)?;
            let (columns, rows) = text_answer(state, statement);
            out.extend(row_description(&columns));
            for row in &rows {
                let values: Vec<Option<&[u8]>> = row
                    .iter()
                    .map(|v| v.as_ref().map(|v| v.as_bytes()))
                    .collect();
                out.extend(data_row(&values));
            }
            out.extend(complete(&format!("SELECT {}", rows.len())));
        }
        Kind::Copy | Kind::Source => {
            if statement.trim() == "SELECT 1/0" {
                if matches!(state.txn, Txn::Open { .. }) {
                    state.txn = Txn::Failed;
                }
                return Err(("22012", "division by zero".into()));
            }
            guard(state, statement)?;
            out.extend(complete("OK"));
        }
    }
    Ok(())
}

/// Run one Execute. `Ok(false)` means an error was sent and the server skips
/// to Sync.
async fn execute(
    io: &mut DuplexStream,
    state: &Mutex<State>,
    sql: &str,
    parameters: &[Vec<u8>],
    out: &mut Vec<u8>,
) -> io::Result<bool> {
    let script = {
        let mut state = state.lock().unwrap();
        if let Err((code, text)) = guard(&mut state, sql) {
            out.extend(error(code, &text));
            return Ok(false);
        }
        match kind(sql) {
            Kind::TypeInfo => {
                let oid = u32::from_be_bytes(parameters[0].clone().try_into().unwrap());
                let mut rows = 0;
                if let Some((name, schema)) = state.types.get(&oid) {
                    let zero = 0u32.to_be_bytes();
                    out.extend(data_row(&[
                        Some(name.as_bytes()),
                        Some(b"b"),
                        Some(&zero),
                        None,
                        Some(&zero),
                        Some(schema.as_bytes()),
                        Some(&zero),
                    ]));
                    rows = 1;
                }
                out.extend(complete(&format!("SELECT {rows}")));
                return Ok(true);
            }
            Kind::Text => {
                let (_, rows) = text_answer(&state, sql);
                for row in &rows {
                    let values: Vec<Option<&[u8]>> = row
                        .iter()
                        .map(|v| v.as_ref().map(|v| v.as_bytes()))
                        .collect();
                    out.extend(data_row(&values));
                }
                out.extend(complete(&format!("SELECT {}", rows.len())));
                return Ok(true);
            }
            Kind::Copy => {
                state.copies += 1;
                state.streaming = true;
                state.copy.clone()
            }
            _ => {
                out.extend(complete("SELECT 0"));
                return Ok(true);
            }
        }
    };
    let columns = state.lock().unwrap().source.len() as i16;
    let mut body = vec![1u8];
    body.extend(columns.to_be_bytes());
    for _ in 0..columns {
        body.extend(1i16.to_be_bytes());
    }
    out.extend(message(b'H', &body));
    io.write_all(out).await?;
    out.clear();

    let mut sent = 0usize;
    let mut next = 0u64;
    let outcome = loop {
        let payload = match &script {
            CopyScript::Payloads(payloads) => payloads.get(sent).cloned(),
            CopyScript::Endless(row) => match sent as u64 {
                0 => Some(copy_header()),
                n if n <= ENDLESS_CHUNKS => {
                    next += 1;
                    Some(row(next - 1))
                }
                n if n == ENDLESS_CHUNKS + 1 => Some(copy_trailer()),
                _ => None,
            },
        };
        {
            let mut state = state.lock().unwrap();
            if std::mem::take(&mut state.cancel_now) {
                state.interrupted += 1;
                break Some(("57014", "canceling statement due to user request"));
            }
            if let Some((after, code)) = state.copy_fails_after {
                if sent >= after {
                    break Some((code, "COPY failed"));
                }
            }
        }
        let Some(payload) = payload else { break None };
        io.write_all(&message(b'd', &payload)).await?;
        sent += 1;
    };
    let mut state = state.lock().unwrap();
    state.streaming = false;
    state.cancel_now = false;
    match outcome {
        Some((code, text)) => {
            if matches!(state.txn, Txn::Open { .. }) {
                state.txn = Txn::Failed;
            }
            out.extend(error(code, text));
            Ok(false)
        }
        None => {
            out.extend(message(b'c', &[]));
            out.extend(complete("COPY"));
            Ok(true)
        }
    }
}
