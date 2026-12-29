//! CLI entrypoint for `kestrel-gateway`.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use clap::Parser;
use kestrel_gateway::{
    build_router, tokenizer::TokenizerEngine, worker_client::WorkerClient, AppState,
    ReconnectConfig, WorkerConnectionManager,
};
use tokio::net::{TcpListener, UnixStream};
use tokio::process::{Child, Command};
use tracing::{info, warn};

#[derive(Debug, Parser)]
#[command(
    name = "kestrel-gateway",
    about = "OpenAI-compatible Rust HTTP/SSE inference gateway for Kestrel GPU workers"
)]
struct Args {
    /// Interface to bind the HTTP server.
    #[arg(long, default_value = "127.0.0.1")]
    host: String,

    /// TCP port to listen on.
    #[arg(long, default_value_t = 8000)]
    port: u16,

    /// Unix domain socket path for the Python GPU worker.
    #[arg(long, default_value = "/tmp/kestrel-worker.sock")]
    worker_socket: PathBuf,

    /// Spawn a managed Python GPU worker (`python -m tiny_llm.cli.worker`) alongside the gateway.
    #[arg(long)]
    spawn_worker: bool,

    /// Python executable used when `--spawn-worker` is enabled.
    #[arg(long, default_value = "python3")]
    python_bin: String,

    /// Extra arguments forwarded to `tiny_llm.cli.worker` when `--spawn-worker` is enabled.
    #[arg(long = "worker-arg")]
    worker_args: Vec<String>,

    /// Optional local model snapshot directory containing tokenizer.json and tokenizer_config.json.
    /// When set, chat template rendering, tokenization, and streaming detokenization run in Rust.
    #[arg(long)]
    tokenizer_dir: Option<PathBuf>,

    /// Maximum unacknowledged tokens + reserved steps per request.
    #[arg(long)]
    stream_window: Option<usize>,

    /// Maximum concurrent in-flight HTTP requests before returning 429.
    #[arg(long)]
    max_in_flight: Option<usize>,

    /// Seconds to wait for the worker socket handshake on startup (`0` starts serving immediately
    /// in external-worker mode with `/health` returning 503 until the worker connects).
    #[arg(long, default_value_t = 60)]
    connect_timeout_secs: u64,

    /// Initial backoff delay in milliseconds when reconnecting to an external worker.
    #[arg(long, default_value_t = 50)]
    reconnect_initial_ms: u64,

    /// Maximum backoff delay in milliseconds when reconnecting to an external worker.
    #[arg(long, default_value_t = 5000)]
    reconnect_max_ms: u64,

    /// Handshake timeout in seconds for each external worker connection attempt.
    #[arg(long, default_value_t = 10)]
    handshake_timeout_secs: u64,
}

fn validate_args(args: &Args) -> Result<(), Box<dyn std::error::Error>> {
    if args.stream_window == Some(0) {
        return Err("--stream-window must be a positive integer".into());
    }
    if args.max_in_flight == Some(0) {
        return Err("--max-in-flight must be a positive integer".into());
    }
    if args.handshake_timeout_secs == 0 {
        return Err("--handshake-timeout-secs must be a positive integer".into());
    }
    Ok(())
}

fn build_reconnect_config(args: &Args) -> ReconnectConfig {
    let default_cfg = ReconnectConfig::default();
    ReconnectConfig {
        initial_backoff: Duration::from_millis(args.reconnect_initial_ms),
        max_backoff: Duration::from_millis(args.reconnect_max_ms),
        backoff_multiplier: default_cfg.backoff_multiplier,
        handshake_timeout: Duration::from_secs(args.handshake_timeout_secs),
        initial_conn_gen: default_cfg.initial_conn_gen,
    }
}

async fn connect_external_worker(
    socket_path: &Path,
    config: ReconnectConfig,
    initial_timeout: Duration,
) -> Result<Arc<WorkerConnectionManager>, Box<dyn std::error::Error>> {
    if initial_timeout.is_zero() {
        return Ok(WorkerConnectionManager::start(socket_path, config));
    }
    Ok(WorkerConnectionManager::connect(socket_path, config, initial_timeout).await?)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "kestrel_gateway=info".into()),
        )
        .init();

    let args = Args::parse();
    validate_args(&args)?;

    let mut child: Option<Child> = None;
    let manager = if args.spawn_worker {
        if args.worker_socket.exists() {
            let _ = std::fs::remove_file(&args.worker_socket);
        }
        let mut cmd = Command::new(&args.python_bin);
        if let Ok(cwd) = std::env::current_dir() {
            let src_dir = cwd.join("src");
            if src_dir.is_dir() {
                let mut paths = vec![src_dir];
                if let Some(existing) = std::env::var_os("PYTHONPATH") {
                    paths.extend(std::env::split_paths(&existing));
                }
                if let Ok(joined) = std::env::join_paths(paths) {
                    cmd.env("PYTHONPATH", joined);
                }
            }
        }
        cmd.arg("-m")
            .arg("tiny_llm.cli.worker")
            .arg("--socket")
            .arg(&args.worker_socket)
            .args(&args.worker_args)
            .stdin(Stdio::null())
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit());
        child = Some(cmd.spawn()?);
        info!(
            "spawned managed GPU worker on {}",
            args.worker_socket.display()
        );

        let worker = connect_worker_watching_child(
            &args.worker_socket,
            1,
            Duration::from_secs(args.connect_timeout_secs),
            child.as_mut(),
        )
        .await?;
        info!(
            "connected to managed worker: model={} max_seq_len={} max_batch_size={} unified_pages={} prefix_cache_pages={}",
            worker.info().model_name,
            worker.info().max_seq_len,
            worker.info().max_batch_size,
            worker.info().unified_pages,
            worker.info().prefix_cache_pages,
        );
        WorkerConnectionManager::from_client(worker)
    } else {
        let reconnect_config = build_reconnect_config(&args);
        let manager = connect_external_worker(
            &args.worker_socket,
            reconnect_config,
            Duration::from_secs(args.connect_timeout_secs),
        )
        .await?;
        if let Some(worker_info) = manager.info() {
            info!(
                "connected to external worker (conn_gen={}): model={} max_seq_len={} max_batch_size={} unified_pages={} prefix_cache_pages={}",
                manager.conn_gen(),
                worker_info.model_name,
                worker_info.max_seq_len,
                worker_info.max_batch_size,
                worker_info.unified_pages,
                worker_info.prefix_cache_pages,
            );
        } else {
            info!(
                "started external worker connection manager on {} (/health returns 503 until connected)",
                args.worker_socket.display(),
            );
        }
        manager
    };

    let tokenizer = match &args.tokenizer_dir {
        Some(dir) => {
            let tok = TokenizerEngine::from_dir(dir)?;
            info!(
                "loaded Rust tokenizer and chat template from {}",
                dir.display()
            );
            Some(tok)
        }
        None => None,
    };

    let state = AppState::with_manager(
        Arc::clone(&manager),
        tokenizer,
        args.stream_window,
        args.max_in_flight,
    );
    let app = build_router(state);
    let addr: SocketAddr = format!("{}:{}", args.host, args.port).parse()?;
    let listener = TcpListener::bind(addr).await?;
    info!(
        "kestrel-gateway listening on http://{}",
        listener.local_addr()?
    );

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;

    manager.shutdown();
    if let Some(mut worker_proc) = child {
        shutdown_child(&mut worker_proc).await;
    }
    Ok(())
}

async fn connect_worker_watching_child(
    socket_path: &Path,
    conn_gen: u64,
    timeout: Duration,
    mut child: Option<&mut Child>,
) -> Result<Arc<WorkerClient>, Box<dyn std::error::Error>> {
    let deadline = tokio::time::Instant::now() + timeout;
    loop {
        if let Some(proc) = child.as_deref_mut() {
            if let Some(status) = proc.try_wait()? {
                return Err(
                    format!("spawned worker exited early before handshake: {status}").into(),
                );
            }
        }
        match UnixStream::connect(socket_path).await {
            Ok(stream) => {
                let remaining = deadline
                    .saturating_duration_since(tokio::time::Instant::now())
                    .max(Duration::from_millis(100));
                return Ok(
                    WorkerClient::from_stream_with_timeout(stream, conn_gen, remaining).await?,
                );
            }
            Err(err) => {
                if tokio::time::Instant::now() >= deadline {
                    return Err(err.into());
                }
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
        }
    }
}

async fn shutdown_child(worker_proc: &mut Child) {
    #[cfg(unix)]
    if let Some(pid) = worker_proc.id() {
        unsafe {
            libc::kill(pid as libc::pid_t, libc::SIGTERM);
        }
        match tokio::time::timeout(Duration::from_secs(5), worker_proc.wait()).await {
            Ok(Ok(_)) => return,
            Ok(Err(err)) => warn!("failed waiting for worker shutdown: {err}"),
            Err(_) => warn!("managed worker did not exit within 5s after SIGTERM; sending SIGKILL"),
        }
    }
    let _ = worker_proc.kill().await;
    let _ = worker_proc.wait().await;
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpStream, UnixListener};
    use tokio::sync::watch;

    static CLI_SOCK_SEQ: AtomicU64 = AtomicU64::new(1);

    struct TempSock(PathBuf);

    impl TempSock {
        fn new(tag: &str) -> Self {
            let id = CLI_SOCK_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = PathBuf::from(format!("/tmp/kcli-{tag}-{}-{id}.sock", std::process::id()));
            let _ = std::fs::remove_file(&path);
            Self(path)
        }
    }

    impl Drop for TempSock {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn frame(json: &str) -> Vec<u8> {
        let bytes = json.as_bytes();
        let mut out = Vec::with_capacity(4 + bytes.len());
        out.extend_from_slice(&(bytes.len() as u32).to_be_bytes());
        out.extend_from_slice(bytes);
        out
    }

    fn extract_json_u64(json: &str, key: &str) -> Option<u64> {
        let needle = format!("\"{key}\":");
        let rest = json.split(&needle).nth(1)?;
        let digits: String = rest
            .trim_start()
            .chars()
            .take_while(|c| c.is_ascii_digit())
            .collect();
        digits.parse().ok()
    }

    fn extract_json_str<'a>(json: &'a str, key: &str) -> Option<&'a str> {
        let needle = format!("\"{key}\":\"");
        let rest = json.split(&needle).nth(1)?;
        rest.split('"').next()
    }

    async fn read_one_frame(sock: &mut UnixStream) -> Option<String> {
        let mut len_buf = [0u8; 4];
        sock.read_exact(&mut len_buf).await.ok()?;
        let len = u32::from_be_bytes(len_buf) as usize;
        let mut payload = vec![0u8; len];
        sock.read_exact(&mut payload).await.ok()?;
        String::from_utf8(payload).ok()
    }

    struct MockUdsWorker {
        stop_tx: watch::Sender<bool>,
        join: tokio::task::JoinHandle<()>,
    }

    impl MockUdsWorker {
        fn spawn(socket_path: &Path, model_name: &str) -> Self {
            let _ = std::fs::remove_file(socket_path);
            let listener = UnixListener::bind(socket_path).expect("bind mock worker socket");
            let (stop_tx, mut stop_rx) = watch::channel(false);
            let model = model_name.to_string();

            let join = tokio::spawn(async move {
                let mut conn_tasks = Vec::new();
                loop {
                    let accepted = tokio::select! {
                        biased;
                        _ = stop_rx.changed() => {
                            if *stop_rx.borrow() {
                                break;
                            }
                            continue;
                        }
                        res = listener.accept() => res,
                    };
                    let Ok((mut sock, _)) = accepted else {
                        break;
                    };
                    let mut conn_stop = stop_rx.clone();
                    let model_c = model.clone();
                    conn_tasks.push(tokio::spawn(async move {
                        let mut conn_gen = 0u64;
                        loop {
                            let msg = tokio::select! {
                                biased;
                                _ = conn_stop.changed() => {
                                    if *conn_stop.borrow() {
                                        break;
                                    }
                                    continue;
                                }
                                frame = read_one_frame(&mut sock) => match frame {
                                    Some(f) => f,
                                    None => break,
                                },
                            };
                            if msg.contains("\"type\":\"hello\"") {
                                conn_gen = extract_json_u64(&msg, "conn_gen").unwrap_or(1);
                                let ready = format!(
                                    "{{\"type\":\"ready\",\"protocol_version\":1,\"model_name\":\"{model_c}\",\"max_seq_len\":256,\"max_batch_size\":4,\"unified_pages\":true,\"prefix_cache_pages\":0}}"
                                );
                                if sock.write_all(&frame(&ready)).await.is_err() {
                                    break;
                                }
                            } else if msg.contains("\"type\":\"submit\"") {
                                let req_id = extract_json_str(&msg, "request_id").unwrap_or("req");
                                let tok = format!(
                                    "{{\"type\":\"token\",\"conn_gen\":{conn_gen},\"request_id\":\"{req_id}\",\"seq\":1,\"token_id\":1,\"text\":\"ok-g{conn_gen}\",\"prompt_tokens\":2,\"completion_tokens\":1}}"
                                );
                                let fin = format!(
                                    "{{\"type\":\"finished\",\"conn_gen\":{conn_gen},\"request_id\":\"{req_id}\",\"seq\":2,\"finish_reason\":\"stop\",\"final_text\":\"\",\"prompt_tokens\":2,\"completion_tokens\":1}}"
                                );
                                if sock.write_all(&frame(&tok)).await.is_err()
                                    || sock.write_all(&frame(&fin)).await.is_err()
                                {
                                    break;
                                }
                            }
                        }
                    }));
                }
                for t in conn_tasks {
                    let _ = t.await;
                }
            });

            Self { stop_tx, join }
        }

        async fn stop(self) {
            let _ = self.stop_tx.send_replace(true);
            let _ = self.join.await;
        }
    }

    async fn http_request(addr: SocketAddr, method: &str, path: &str, body: Option<&str>) -> String {
        let mut stream = TcpStream::connect(addr).await.expect("connect test http");
        let req = match body {
            Some(payload) => format!(
                "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                payload.len()
            ),
            None => format!(
                "{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
            ),
        };
        stream.write_all(req.as_bytes()).await.unwrap();
        let mut resp = Vec::new();
        stream.read_to_end(&mut resp).await.unwrap();
        String::from_utf8(resp).unwrap()
    }

    #[test]
    fn cli_flags_are_backward_compatible_and_validated() {
        let args = Args::try_parse_from([
            "kestrel-gateway",
            "--host",
            "127.0.0.1",
            "--port",
            "8123",
            "--worker-socket",
            "/tmp/custom.sock",
            "--stream-window",
            "4",
            "--max-in-flight",
            "8",
            "--connect-timeout-secs",
            "15",
        ])
        .expect("legacy flags should parse");
        validate_args(&args).expect("valid args");
        assert!(!args.spawn_worker);
        assert_eq!(args.port, 8123);
        assert_eq!(args.stream_window, Some(4));
        assert_eq!(args.max_in_flight, Some(8));
        assert_eq!(args.connect_timeout_secs, 15);
        assert_eq!(args.reconnect_initial_ms, 50);
        assert_eq!(args.reconnect_max_ms, 5000);
        assert_eq!(args.handshake_timeout_secs, 10);

        let custom = Args::try_parse_from([
            "kestrel-gateway",
            "--reconnect-initial-ms",
            "15",
            "--reconnect-max-ms",
            "120",
            "--handshake-timeout-secs",
            "3",
        ])
        .expect("optional reconnect flags should parse");
        validate_args(&custom).expect("valid reconnect flags");
        let cfg = build_reconnect_config(&custom);
        assert_eq!(cfg.initial_backoff, Duration::from_millis(15));
        assert_eq!(cfg.max_backoff, Duration::from_millis(120));
        assert_eq!(cfg.handshake_timeout, Duration::from_secs(3));

        for bad_flag in [
            ["kestrel-gateway", "--stream-window", "0"],
            ["kestrel-gateway", "--max-in-flight", "0"],
            ["kestrel-gateway", "--handshake-timeout-secs", "0"],
        ] {
            let parsed = Args::try_parse_from(bad_flag).unwrap();
            assert!(validate_args(&parsed).is_err(), "expected error for {bad_flag:?}");
        }
    }

    #[tokio::test]
    async fn external_worker_cli_router_auto_reconnects_with_503_gating() {
        let sock = TempSock::new("reconnect");
        let worker1 = MockUdsWorker::spawn(&sock.0, "cli-w1");

        let args = Args::try_parse_from([
            "kestrel-gateway",
            "--worker-socket",
            sock.0.to_str().unwrap(),
            "--reconnect-initial-ms",
            "15",
            "--reconnect-max-ms",
            "60",
            "--handshake-timeout-secs",
            "2",
            "--connect-timeout-secs",
            "2",
        ])
        .unwrap();
        validate_args(&args).unwrap();

        let manager = connect_external_worker(
            &args.worker_socket,
            build_reconnect_config(&args),
            Duration::from_secs(args.connect_timeout_secs),
        )
        .await
        .expect("initial external worker connect");

        let state = AppState::with_manager(Arc::clone(&manager), None, Some(2), Some(4));
        let app = build_router(state);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (server_stop_tx, mut server_stop_rx) = watch::channel(false);
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app)
                .with_graceful_shutdown(async move {
                    while server_stop_rx.changed().await.is_ok() {
                        if *server_stop_rx.borrow() {
                            break;
                        }
                    }
                })
                .await;
        });

        // 1. Initial /health returns 200 OK with worker 1 model, completion succeeds on gen 1.
        let health1 = http_request(addr, "GET", "/health", None).await;
        assert!(health1.starts_with("HTTP/1.1 200"), "{health1}");
        assert!(health1.contains("\"model\":\"cli-w1\""), "{health1}");

        let body = r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":8}"#;
        let comp1 = http_request(addr, "POST", "/v1/chat/completions", Some(body)).await;
        assert!(comp1.starts_with("HTTP/1.1 200"), "{comp1}");
        assert!(comp1.contains("ok-g1"), "{comp1}");

        // 2. Stop external worker 1 without restarting gateway -> /health and completions return 503.
        worker1.stop().await;
        tokio::time::timeout(Duration::from_secs(2), manager.wait_until_disconnected())
            .await
            .expect("manager noticed disconnect");

        let health_down = http_request(addr, "GET", "/health", None).await;
        assert!(health_down.starts_with("HTTP/1.1 503"), "{health_down}");
        let comp_down = http_request(addr, "POST", "/v1/chat/completions", Some(body)).await;
        assert!(comp_down.starts_with("HTTP/1.1 503"), "{comp_down}");

        // 3. Restart external worker 2 on same socket -> gateway auto-reconnects without restart.
        let worker2 = MockUdsWorker::spawn(&sock.0, "cli-w2");
        let new_gen = tokio::time::timeout(Duration::from_secs(3), manager.wait_until_connected(2))
            .await
            .expect("auto-reconnect timed out")
            .expect("reconnected");
        assert_eq!(new_gen, 2);

        let health2 = http_request(addr, "GET", "/health", None).await;
        assert!(health2.starts_with("HTTP/1.1 200"), "{health2}");
        assert!(health2.contains("\"model\":\"cli-w2\""), "{health2}");

        let comp2 = http_request(addr, "POST", "/v1/chat/completions", Some(body)).await;
        assert!(comp2.starts_with("HTTP/1.1 200"), "{comp2}");
        assert!(comp2.contains("ok-g2"), "{comp2}");

        let _ = server_stop_tx.send_replace(true);
        let _ = server.await;
        manager.shutdown();
        worker2.stop().await;
    }

    #[tokio::test]
    async fn external_worker_zero_connect_timeout_starts_503_then_connects() {
        let sock = TempSock::new("lazy-start");
        let cfg = ReconnectConfig {
            initial_backoff: Duration::from_millis(15),
            max_backoff: Duration::from_millis(40),
            backoff_multiplier: 2.0,
            handshake_timeout: Duration::from_secs(1),
            initial_conn_gen: 1,
        };
        let manager = connect_external_worker(&sock.0, cfg, Duration::ZERO)
            .await
            .expect("zero timeout starts background reconnect immediately");
        assert!(!manager.is_connected());

        let worker = MockUdsWorker::spawn(&sock.0, "cli-lazy");
        let gen = tokio::time::timeout(Duration::from_secs(2), manager.wait_until_connected(1))
            .await
            .expect("lazy connect timed out")
            .expect("connected");
        assert_eq!(gen, 1);
        assert_eq!(manager.info().unwrap().model_name, "cli-lazy");

        manager.shutdown();
        worker.stop().await;
    }
}
