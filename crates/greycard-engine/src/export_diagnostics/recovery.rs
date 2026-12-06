//! Read surviving evidence after a reboot without changing the original event log.
use super::{BufRead, BufReader, File, Path, Value, fs, json, kernel_sample};
use crate::export_job::{MANIFEST, RECEIPT};
use std::io;
use std::process::Command;

/// Called off the window thread. Receipts may already have been consumed,
/// in which case their job directory has also been removed.
pub fn recover_interrupted(jobs: &Path, diagnostics: &Path) -> io::Result<()> {
    let current = fs::read_to_string("/proc/sys/kernel/random/boot_id")?;
    let mut boots = None;
    for entry in fs::read_dir(jobs)?.flatten() {
        let job = entry.path();
        let log = diagnostics.join(entry.file_name());
        if !job.join(MANIFEST).is_file()
            || job.join(RECEIPT).exists()
            || log.join("recovery.json").is_file()
            || !log.join("events.jsonl").is_file()
        {
            continue;
        }
        if let Err(error) = recover_one(&log, current.trim(), &mut boots) {
            tracing::warn!(
                "recovering export diagnostics in {}: {error}",
                log.display()
            );
        }
    }
    Ok(())
}

fn recover_one(log: &Path, current: &str, boots: &mut Option<Vec<Value>>) -> io::Result<()> {
    let Some(session) = interrupted(&log.join("events.jsonl"), current)? else {
        return Ok(());
    };
    let boots = boots.get_or_insert_with(boot_list);
    let boot = session.boot.replace('-', "");
    let next = boots
        .windows(2)
        .find(|pair| pair[0]["boot_id"].as_str() == Some(&boot))
        .and_then(|pair| pair[1]["boot_id"].as_str());
    // Bound each report even if a driver flooded the journal.
    let since = format!(
        "@{}.{:06}",
        session.start.timestamp(),
        session.start.timestamp_subsec_micros()
    );
    let previous = journal(
        &[
            "--boot",
            &boot,
            "--dmesg",
            "--since",
            &since,
            "--lines=1024",
            "--output-fields=MESSAGE,PRIORITY",
        ],
        kernel_sample,
    );
    // systemd-pstore records the firmware dump in FILE on the following boot.
    // Keep it separate: the service's timestamp is when Linux retrieved it.
    let pstore = next.map(|id| {
        journal(
            &[
                "--boot",
                id,
                "--unit=systemd-pstore.service",
                "SYSLOG_IDENTIFIER=systemd-pstore",
                "--lines=64",
                "--all",
                "--output-fields=MESSAGE,FILE",
            ],
            |line| serde_json::from_str::<Value>(line).ok(),
        )
    });
    let complete =
        previous["error"].is_null() && pstore.as_ref().is_some_and(|v| v["error"].is_null());
    let report = json!({
        "job_boot_id": session.boot,
        "session_start": session.start.to_rfc3339(),
        "last_recorded_ms": session.last_ms,
        "previous_boot_kernel_last_1024": previous,
        "following_recorded_boot_id": next,
        "pstore_last_64": pstore,
        "captured_at": chrono::Utc::now().to_rfc3339(),
    });
    let pending = log.join(format!("recovery-{}.tmp", std::process::id()));
    let file = File::create(&pending)?;
    serde_json::to_writer_pretty(&file, &report)?;
    file.sync_all()?;
    let name = if complete {
        "recovery.json"
    } else {
        "recovery-partial.json"
    };
    fs::rename(pending, log.join(name))?;
    if complete && log.join("recovery-partial.json").is_file() {
        let _ = fs::remove_file(log.join("recovery-partial.json"));
    }
    File::open(log)?.sync_all()
}

fn boot_list() -> Vec<Value> {
    Command::new("journalctl")
        .args(["--list-boots", "--output=json", "--no-pager"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| serde_json::from_slice(&o.stdout).ok())
        .unwrap_or_default()
}

fn journal(args: &[&str], parse: fn(&str) -> Option<Value>) -> Value {
    match Command::new("journalctl")
        .args(["--no-pager", "--output=json"])
        .args(args)
        .output()
    {
        Ok(output) => {
            let entries: Vec<_> = String::from_utf8_lossy(&output.stdout)
                .lines()
                .filter_map(parse)
                .collect();
            let mut result = json!({ "entries": entries });
            if !output.status.success() || !output.stderr.is_empty() {
                result["error"] = json!(String::from_utf8_lossy(&output.stderr).trim());
                result["status"] = json!(output.status.code());
            }
            result
        }
        Err(e) => json!({"error":e.to_string()}),
    }
}

struct Session {
    boot: String,
    start: chrono::DateTime<chrono::FixedOffset>,
    last_ms: u64,
}

fn interrupted(events: &Path, current: &str) -> io::Result<Option<Session>> {
    let mut session = None;
    for line in BufReader::new(File::open(events)?).split(b'\n') {
        let Ok(e) = serde_json::from_slice::<Value>(&line?) else {
            continue;
        };
        match e["kind"].as_str() {
            Some("session_begin") => {
                let data = &e["data"];
                let boot = data["boot_id"].as_str().unwrap_or_default();
                // A worker on this boot may still be appending.
                if boot == current {
                    return Ok(None);
                }
                session = data["utc"]
                    .as_str()
                    .and_then(|s| chrono::DateTime::parse_from_rfc3339(s).ok())
                    .filter(|_| {
                        boot.len() == 36 && boot.bytes().all(|b| b == b'-' || b.is_ascii_hexdigit())
                    })
                    .map(|start| Session {
                        boot: boot.to_owned(),
                        start,
                        last_ms: 0,
                    });
            }
            Some("result" | "session_end") => session = None,
            _ => {
                if let Some(s) = &mut session
                    && let Some(ms) = e["ms"].as_u64()
                {
                    s.last_ms = ms;
                }
            }
        }
    }
    Ok(session)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn only_an_unfinished_session_from_another_boot_is_recovered() {
        let dir = crate::testing::scratch_dir("export-recovery-boot");
        let log = dir.join("events.jsonl");
        let boot = "12800000-0000-0000-0000-000000000001";
        let start =
            json!({"kind":"session_begin","data":{"boot_id":boot, "utc":"2026-12-03T05:50:00Z"}});
        fs::write(
            &log,
            format!("{start}\n{{\"kind\":\"heartbeat\",\"ms\":1240}}\n{{\"truncated\":"),
        )
        .unwrap();
        assert!(interrupted(&log, boot).unwrap().is_none());
        assert_eq!(interrupted(&log, "another").unwrap().unwrap().last_ms, 1240);
        let mut file = fs::OpenOptions::new().append(true).open(&log).unwrap();
        writeln!(file, "\n{{\"kind\":\"session_end\"}}").unwrap();
        assert!(interrupted(&log, "another").unwrap().is_none());
    }

    #[test]
    fn informational_machine_checks_and_gpu_errors_survive_the_priority_filter() {
        for (message, priority, expected) in [
            (
                "mce: [Hardware Error]: Machine check events logged",
                "6",
                true,
            ),
            ("NVRM: Xid (PCI:0000:06:00): 79", "6", true),
            ("critical driver warning", "3", true),
            ("ordinary driver activity", "6", false),
        ] {
            let line =
                json!({"PRIORITY":priority, "MESSAGE":message, "__REALTIME_TIMESTAMP":"123"});
            assert_eq!(kernel_sample(&line.to_string()).is_some(), expected);
        }
    }
}
