//! CLI entrypoint for `kestrel-agent`.

use std::collections::HashSet;
use std::fs;
use std::io::{self, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use clap::Parser;
use kestrel_agent::eval::{evaluate_run, EvaluationCase, EvaluationReport};
use kestrel_agent::model_client::{OpenAiClient, OpenAiClientConfig};
use kestrel_agent::protocol::{AgentError, ChatMessage, ToolAction, ToolExecutor};
use kestrel_agent::session::{
    fork_workspace_dir, resume_agent, run_agent, run_branch, select_branch, select_first_passing,
    snapshot_checkpoint, AgentCheckpoint, AgentLimits, AgentRun, BranchOutcome, BranchSpec,
    HttpBranchGenerator,
};
use kestrel_agent::tools::{
    ApprovalDecision, ApprovalFn, ArtifactStore, BoundedEvidenceWorkspace, ReceiptStore,
    ToolPolicy, Workspace,
};

#[derive(Debug, Parser)]
#[command(
    name = "kestrel-agent",
    about = "Sandboxed Rust coding agent talking to kestrel-gateway over OpenAI HTTP/SSE"
)]
struct Args {
    /// Natural-language task goal (required unless `--resume` is set).
    task: Vec<String>,

    /// Pre-created workspace root directory.
    #[arg(long)]
    root: PathBuf,

    /// OpenAI-compatible HTTP server URL (e.g. http://127.0.0.1:8000).
    #[arg(long, default_value = "http://127.0.0.1:8000")]
    server_url: String,

    /// Model identifier sent to `/v1/chat/completions`.
    #[arg(long, default_value = "qwen3-0.6b")]
    model: String,

    #[arg(long, default_value_t = 8)]
    max_steps: usize,

    #[arg(long, default_value_t = 256)]
    max_tokens: usize,

    #[arg(long, default_value_t = 48_000)]
    max_context_chars: usize,

    #[arg(long)]
    enable_thinking: bool,

    /// Use SSE streaming instead of single JSON responses.
    #[arg(long)]
    stream: bool,

    /// Enable write_file and edit_file tools.
    #[arg(long)]
    allow_writes: bool,

    /// Allow one exact command string (POSIX shell-quoted argv); repeatable.
    #[arg(long = "allow-command")]
    allow_commands: Vec<String>,

    /// Optional workspace-relative JSONL receipt log path.
    #[arg(long)]
    receipt_log: Option<PathBuf>,

    /// Optional externalized artifact directory for oversized observations.
    #[arg(long)]
    artifact_dir: Option<PathBuf>,

    /// Resume from a saved AgentCheckpoint JSON file.
    #[arg(long)]
    resume: Option<PathBuf>,

    /// Optional path to write an AgentCheckpoint JSON snapshot after the run.
    #[arg(long)]
    checkpoint_out: Option<PathBuf>,

    /// Optional operator steering instruction appended on start/resume.
    #[arg(long)]
    steer: Option<String>,

    /// Optional JSON EvaluationCase file to grade the run from observable facts (Week 4 Day 7).
    #[arg(long)]
    eval_case: Option<PathBuf>,

    /// Fork and run one isolated steered branch as `NAME=STEERING` (repeatable; requires `--resume` and `--eval-case`).
    #[arg(long = "branch")]
    branches: Vec<String>,

    /// Explicitly select one named passing branch from `--branch` outcomes (Week 4 Day 8).
    #[arg(long)]
    select_branch: Option<String>,

    /// Optional directory where forked branch workspaces are materialized (defaults to a temporary directory).
    #[arg(long)]
    branch_work_dir: Option<PathBuf>,

    /// Auto-approve side-effecting actions without interactive TTY prompt.
    #[arg(long)]
    yes: bool,

    /// Print machine-readable JSON run result to stdout.
    #[arg(long)]
    json: bool,

    /// HTTP request timeout in seconds.
    #[arg(long, default_value_t = 60)]
    timeout_secs: u64,
}

fn tty_approval(action: &ToolAction) -> ApprovalDecision {
    let payload = serde_json::json!({
        "tool": action.tool,
        "arguments": action.arguments,
    });
    eprintln!("\napproval requested> {payload}");
    if !io::stdin().is_terminal() {
        eprintln!("approval denied> interactive confirmation requires a TTY");
        return ApprovalDecision::deny("interactive confirmation requires a TTY").unwrap();
    }
    eprint!("approve this effect? [y/N] ");
    let _ = io::stderr().flush();
    let mut line = String::new();
    if io::stdin().read_line(&mut line).is_err() {
        return ApprovalDecision::deny("no answer received").unwrap();
    }
    let ans = line.trim().to_ascii_lowercase();
    if ans == "y" || ans == "yes" {
        ApprovalDecision::approve()
    } else {
        ApprovalDecision::deny("operator declined").unwrap()
    }
}

#[tokio::main]
async fn main() {
    let code = match run().await {
        Ok(c) => c,
        Err(err) => {
            eprintln!("error: {err}");
            2
        }
    };
    std::process::exit(code);
}

async fn run() -> Result<i32, Box<dyn std::error::Error>> {
    let args = Args::parse();
    if args.max_tokens == 0 {
        return Err("--max-tokens must be a positive integer".into());
    }
    let mut allowed_cmds = Vec::new();
    for raw in &args.allow_commands {
        let parts = split_shell_words(raw)?;
        if parts.is_empty() {
            return Err("--allow-command must not be empty".into());
        }
        allowed_cmds.push(parts);
    }

    let policy = ToolPolicy::new(&args.root)?
        .with_writes(args.allow_writes)
        .with_allowed_commands(allowed_cmds)?;

    if let Some(ref rel) = args.receipt_log {
        if rel.is_absolute()
            || rel
                .components()
                .any(|c| matches!(c, std::path::Component::ParentDir))
        {
            return Err("--receipt-log must be a workspace-relative path".into());
        }
    }

    let eval_case = match &args.eval_case {
        Some(path) => {
            let raw = fs::read_to_string(path)?;
            Some(EvaluationCase::from_json_str(&raw)?)
        }
        None => None,
    };

    let client = OpenAiClient::new(OpenAiClientConfig {
        base_url: args.server_url,
        model: args.model,
        max_tokens: args.max_tokens,
        temperature: 0.0,
        enable_thinking: args.enable_thinking,
        stream: args.stream,
        timeout: Duration::from_secs(args.timeout_secs),
    });

    let limits = AgentLimits {
        max_steps: args.max_steps,
        max_context_chars: args.max_context_chars,
        ..Default::default()
    };

    // Week 4 Day 8 branch-exploration mode: fork isolated workspaces from `--resume` checkpoint.
    if !args.branches.is_empty() {
        let cp_path = args
            .resume
            .as_ref()
            .ok_or("--branch requires --resume <checkpoint.json>")?;
        let case = eval_case
            .as_ref()
            .ok_or("--branch requires --eval-case <case.json>")?;
        let raw = fs::read_to_string(cp_path)?;
        let checkpoint = AgentCheckpoint::from_json_str(&raw)?;
        let specs = parse_branch_specs(&args.branches)?;
        return run_branch_mode(
            &policy,
            args.receipt_log.as_deref(),
            args.yes,
            client,
            &checkpoint,
            case,
            limits,
            &specs,
            args.select_branch.as_deref(),
            args.branch_work_dir.as_deref(),
            args.json,
        )
        .await;
    }
    if args.select_branch.is_some() {
        return Err("--select-branch requires at least one --branch".into());
    }

    let receipt_store = match &args.receipt_log {
        Some(rel) => {
            let full = policy.root.join(rel);
            ReceiptStore::open(full, true)?
        }
        None => ReceiptStore::in_memory(),
    };

    let confirm: ApprovalFn = if args.yes {
        Box::new(|_| ApprovalDecision::approve())
    } else {
        Box::new(tty_approval)
    };
    let ws = Workspace::new(policy, Some(confirm), receipt_store)?;

    let (task_text, checkpoint) = if let Some(ref cp_path) = args.resume {
        let raw = fs::read_to_string(cp_path)?;
        let cp = AgentCheckpoint::from_json_str(&raw)?;
        (cp.task.clone(), Some(cp))
    } else {
        let joined = args.task.join(" ").trim().to_string();
        if joined.is_empty() {
            return Err("task must not be empty (or pass --resume)".into());
        }
        (joined, None)
    };

    let (result, eval_report) = match args.artifact_dir {
        Some(dir) => {
            let store = ArtifactStore::new(dir)?;
            let mut bounded = BoundedEvidenceWorkspace::new(ws, store);
            let run = execute_run(
                &client,
                &mut bounded,
                &task_text,
                checkpoint.as_ref(),
                limits,
                args.steer.as_deref(),
            )
            .await?;
            let report = match &eval_case {
                Some(case) => Some(evaluate_run(
                    &run,
                    &bounded.workspace,
                    &bounded.workspace.receipt_store,
                    case,
                )?),
                None => None,
            };
            (run, report)
        }
        None => {
            let mut ws = ws;
            let run = execute_run(
                &client,
                &mut ws,
                &task_text,
                checkpoint.as_ref(),
                limits,
                args.steer.as_deref(),
            )
            .await?;
            let report = match &eval_case {
                Some(case) => Some(evaluate_run(&run, &ws, &ws.receipt_store, case)?),
                None => None,
            };
            (run, report)
        }
    };

    if let Some(cp_out) = args.checkpoint_out {
        let cp = snapshot_checkpoint(&task_text, &result.messages, result.events.len())?;
        fs::write(cp_out, serde_json::to_string_pretty(&cp)?)?;
    }

    let eval_passed = eval_report.as_ref().is_none_or(EvaluationReport::passed);

    if args.json {
        if let Some(ref report) = eval_report {
            let payload = serde_json::json!({
                "run": result,
                "evaluation": {
                    "passed": report.passed(),
                    "checks": report.checks,
                    "rendered": report.render(),
                },
            });
            println!("{}", serde_json::to_string(&payload)?);
        } else {
            println!("{}", serde_json::to_string(&result)?);
        }
    } else {
        if result.completed {
            println!("finished> {}", result.final_answer.as_deref().unwrap_or(""));
        } else {
            println!("stopped> {}", result.reason);
        }
        println!(
            "file-tool changes> {}",
            serde_json::to_string(&result.modified_files)?
        );
        if let Some(ref report) = eval_report {
            println!("{}", report.render());
        }
    }

    Ok(if result.completed && eval_passed {
        0
    } else {
        1
    })
}

fn parse_branch_specs(raw_specs: &[String]) -> Result<Vec<BranchSpec>, String> {
    let mut specs = Vec::with_capacity(raw_specs.len());
    let mut seen = HashSet::with_capacity(raw_specs.len());
    for raw in raw_specs {
        let Some((name, steering)) = raw.split_once('=') else {
            return Err(format!(
                "invalid --branch value {raw:?}: expected NAME=STEERING"
            ));
        };
        let spec = BranchSpec::new(name, steering).map_err(|e| e.to_string())?;
        if !seen.insert(spec.name.clone()) {
            return Err(format!("duplicate --branch name: {}", spec.name));
        }
        specs.push(spec);
    }
    Ok(specs)
}

#[allow(clippy::too_many_arguments)]
async fn run_branch_mode(
    base_policy: &ToolPolicy,
    receipt_log_rel: Option<&Path>,
    auto_approve: bool,
    client: OpenAiClient,
    checkpoint: &AgentCheckpoint,
    case: &EvaluationCase,
    limits: AgentLimits,
    specs: &[BranchSpec],
    selected_name: Option<&str>,
    branch_work_dir: Option<&Path>,
    json_output: bool,
) -> Result<i32, Box<dyn std::error::Error>> {
    let (work_root, cleanup_temp) = match branch_work_dir {
        Some(dir) => {
            fs::create_dir_all(dir)?;
            (dir.to_path_buf(), false)
        }
        None => {
            let stamp = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let dir = std::env::temp_dir().join(format!(
                "kestrel-branches-{}-{}",
                std::process::id(),
                stamp
            ));
            fs::create_dir_all(&dir)?;
            (dir, true)
        }
    };

    let base_gen = HttpBranchGenerator::from_checkpoint(client, checkpoint.clone())?;
    let mut join_set = tokio::task::JoinSet::new();

    for (idx, spec) in specs.iter().enumerate() {
        let safe_name: String = spec
            .name
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let branch_dir = work_root.join(format!("branch-{idx}-{safe_name}"));
        fork_workspace_dir(&base_policy.root, &branch_dir)?;

        let mut branch_policy = ToolPolicy::new(&branch_dir)?
            .with_writes(base_policy.allow_writes)
            .with_allowed_commands(base_policy.allowed_commands.clone())?
            .with_timeout(base_policy.command_timeout)?;
        branch_policy.max_file_bytes = base_policy.max_file_bytes;
        branch_policy.max_list_entries = base_policy.max_list_entries;
        branch_policy.max_write_bytes = base_policy.max_write_bytes;

        let receipt_store = match receipt_log_rel {
            Some(rel) => ReceiptStore::open(branch_policy.root.join(rel), true)?,
            None => ReceiptStore::in_memory(),
        };
        let confirm: ApprovalFn = if auto_approve {
            Box::new(|_| ApprovalDecision::approve())
        } else {
            Box::new(tty_approval)
        };
        let mut ws = Workspace::new(branch_policy, Some(confirm), receipt_store)?;
        let mut gen = base_gen.fork();
        gen.restore_checkpoint(checkpoint)?;

        let spec = spec.clone();
        let cp = checkpoint.clone();
        let case = case.clone();
        join_set.spawn(async move {
            let outcome = run_branch(
                &spec.name,
                &spec.steering,
                &cp,
                &mut gen,
                &mut ws,
                &case,
                limits,
            )
            .await;
            (idx, outcome)
        });
    }

    let mut ordered: Vec<Option<BranchOutcome>> = (0..specs.len()).map(|_| None).collect();
    while let Some(res) = join_set.join_next().await {
        let (idx, outcome_res) = res?;
        ordered[idx] = Some(outcome_res?);
    }
    let outcomes: Vec<BranchOutcome> = ordered.into_iter().map(Option::unwrap).collect();

    if cleanup_temp {
        let _ = fs::remove_dir_all(&work_root);
    }

    let selected = match selected_name {
        Some(name) => Some(select_branch(&outcomes, name)?),
        None => select_first_passing(&outcomes),
    };
    let overall_passed = selected.is_some();

    if json_output {
        let branch_views: Vec<serde_json::Value> = outcomes
            .iter()
            .map(|o| {
                serde_json::json!({
                    "name": o.name,
                    "steering": o.steering,
                    "completed": o.run.completed,
                    "reason": o.run.reason,
                    "final_answer": o.run.final_answer,
                    "modified_files": o.run.modified_files,
                    "reuse": o.reuse,
                    "evaluation": {
                        "passed": o.report.passed(),
                        "checks": o.report.checks,
                        "rendered": o.report.render(),
                    },
                })
            })
            .collect();
        let payload = serde_json::json!({
            "passed": overall_passed,
            "selected_branch": selected.map(|s| s.name.as_str()),
            "branches": branch_views,
        });
        println!("{}", serde_json::to_string(&payload)?);
    } else {
        for o in &outcomes {
            println!("branch> {} ({})", o.name, o.steering);
            println!("{}", o.report.render());
        }
        match selected {
            Some(s) => println!("selected> {}", s.name),
            None => println!("selected> none"),
        }
    }

    Ok(if overall_passed { 0 } else { 1 })
}

async fn execute_run<W: ToolExecutor>(
    client: &OpenAiClient,
    workspace: &mut W,
    task: &str,
    checkpoint: Option<&AgentCheckpoint>,
    limits: AgentLimits,
    steer: Option<&str>,
) -> Result<AgentRun, AgentError> {
    let gen = |msgs: &[ChatMessage]| {
        let owned = msgs.to_vec();
        async move { client.complete(&owned).await.map_err(|e| e.to_string()) }
    };
    if let Some(cp) = checkpoint {
        resume_agent(cp, gen, workspace, limits, steer).await
    } else {
        run_agent(task, gen, workspace, limits, steer).await
    }
}

/// Split a POSIX-style shell command string into argv tokens (matching `shlex.split`).
fn split_shell_words(input: &str) -> Result<Vec<String>, String> {
    let mut words = Vec::new();
    let mut current = String::new();
    let mut in_word = false;
    let mut chars = input.chars().peekable();

    while let Some(ch) = chars.next() {
        match ch {
            c if c.is_whitespace() => {
                if in_word {
                    words.push(std::mem::take(&mut current));
                    in_word = false;
                }
            }
            '\'' => {
                in_word = true;
                let mut closed = false;
                for inner in chars.by_ref() {
                    if inner == '\'' {
                        closed = true;
                        break;
                    }
                    current.push(inner);
                }
                if !closed {
                    return Err("unterminated single quote in --allow-command".into());
                }
            }
            '"' => {
                in_word = true;
                let mut closed = false;
                while let Some(inner) = chars.next() {
                    match inner {
                        '"' => {
                            closed = true;
                            break;
                        }
                        '\\' => match chars.peek().copied() {
                            Some(next @ ('"' | '\\' | '$' | '`')) => {
                                chars.next();
                                current.push(next);
                            }
                            Some('\n') => {
                                chars.next();
                            }
                            _ => current.push('\\'),
                        },
                        other => current.push(other),
                    }
                }
                if !closed {
                    return Err("unterminated double quote in --allow-command".into());
                }
            }
            '\\' => {
                in_word = true;
                match chars.next() {
                    Some('\n') => {}
                    Some(escaped) => current.push(escaped),
                    None => return Err("dangling escape in --allow-command".into()),
                }
            }
            other => {
                in_word = true;
                current.push(other);
            }
        }
    }

    if in_word {
        words.push(current);
    }
    Ok(words)
}

#[cfg(test)]
mod tests {
    use super::{parse_branch_specs, split_shell_words};

    #[test]
    fn split_shell_words_matches_shlex() {
        assert_eq!(
            split_shell_words(r#"python3 -c "print('hello world')""#).unwrap(),
            vec!["python3", "-c", "print('hello world')"]
        );
        assert_eq!(
            split_shell_words(r#"/bin/echo 'a b' c\ d"#).unwrap(),
            vec!["/bin/echo", "a b", "c d"]
        );
        assert!(split_shell_words(r#"python3 -c "unterminated"#).is_err());
    }

    #[test]
    fn parse_branch_specs_validates_format_and_uniqueness() {
        let specs = parse_branch_specs(&[
            "fix-a=Try fixing via edit_file".to_string(),
            "fix-b=Try running tests=strict".to_string(),
        ])
        .unwrap();
        assert_eq!(specs.len(), 2);
        assert_eq!(specs[0].name, "fix-a");
        assert_eq!(specs[0].steering, "Try fixing via edit_file");
        assert_eq!(specs[1].steering, "Try running tests=strict");

        assert!(parse_branch_specs(&["missing_equals".to_string()]).is_err());
        assert!(parse_branch_specs(&[" =blank name".to_string()]).is_err());
        assert!(parse_branch_specs(&["a=   ".to_string()]).is_err());
        assert!(parse_branch_specs(&["dup=one".to_string(), "dup=two".to_string()]).is_err());
    }
}
