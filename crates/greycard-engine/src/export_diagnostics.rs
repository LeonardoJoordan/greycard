//! Local, best-effort diagnostic recording for an export-job process.

use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Write};
#[cfg(target_os = "linux")]
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::process::Child;
#[cfg(target_os = "linux")]
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::{Arc, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
#[cfg(target_os = "linux")]
use std::{collections::BTreeMap, sync::Mutex};

use serde_json::{Value, json};

#[cfg(target_os = "linux")]
pub(crate) mod recovery;

const PERIOD: Duration = Duration::from_secs(1);
const EVENT_LIMIT: usize = 2048;
static CURRENT: RwLock<Option<Arc<Emitter>>> = RwLock::new(None);

#[derive(serde::Serialize)]
struct Event {
    ms: u64,
    kind: &'static str,
    data: Value,
}

#[cfg(target_os = "linux")]
#[derive(serde::Serialize)]
struct Activity {
    stage: &'static str,
    photo: Option<String>,
}

struct Emitter {
    origin: Instant,
    tx: SyncSender<Event>,
    next: AtomicU64,
    #[cfg(target_os = "linux")]
    active: Mutex<BTreeMap<u64, Activity>>,
    dropped: AtomicU64,
    stop: AtomicBool,
}

impl Emitter {
    fn event(&self, kind: &'static str, data: Value) -> Event {
        Event {
            ms: self.origin.elapsed().as_millis() as u64,
            kind,
            data,
        }
    }

    fn send(&self, kind: &'static str, data: Value) {
        if matches!(
            self.tx.try_send(self.event(kind, data)),
            Err(mpsc::TrySendError::Full(_))
        ) {
            self.dropped.fetch_add(1, Relaxed);
        }
    }
}

fn current() -> Option<Arc<Emitter>> {
    CURRENT.read().ok()?.clone()
}

pub(crate) fn event(kind: &'static str, data: impl FnOnce() -> Value) {
    if let Some(log) = current() {
        log.send(kind, data());
    }
}

pub(crate) struct Span(Option<(Arc<Emitter>, u64, Option<u64>)>);

/// Set, each span's end says the minor page faults its thread took
/// while it ran: what a stage's fresh memory costs the kernel.
const FAULTS_VAR: &str = "GREYCARD_EXPORT_FAULTS";

/// This thread's minor page faults so far, where [`FAULTS_VAR`] asks.
fn thread_faults() -> Option<u64> {
    static ASKED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ASKED.get_or_init(|| std::env::var_os(FAULTS_VAR).is_some_and(|v| !v.is_empty())) {
        return None;
    }
    let stat = fs::read_to_string("/proc/thread-self/stat").ok()?;
    // Past the command's parenthesis, minflt is the eighth field.
    stat.rsplit_once(')')?
        .1
        .split_whitespace()
        .nth(7)?
        .parse()
        .ok()
}

pub(crate) fn span(stage: &'static str, photo: Option<&Path>) -> Span {
    Span(current().map(|log| {
        let id = log.next.fetch_add(1, Relaxed);
        #[cfg(target_os = "linux")]
        if let Ok(mut active) = log.active.lock() {
            active.insert(
                id,
                Activity {
                    stage,
                    photo: photo
                        .and_then(Path::file_name)
                        .map(|s| s.to_string_lossy().into_owned()),
                },
            );
        }
        log.send(
            "begin",
            json!({
                "id": id, "stage": stage,
                "photo": photo.and_then(Path::file_name).map(|name| name.to_string_lossy()),
                "path": photo.map(Path::to_string_lossy),
                "thread": thread::current().name(),
            }),
        );
        (log, id, thread_faults())
    }))
}

impl Drop for Span {
    fn drop(&mut self) {
        if let Some((log, id, faults)) = self.0.take() {
            #[cfg(target_os = "linux")]
            if let Ok(mut active) = log.active.lock() {
                active.remove(&id);
            }
            let mut end = json!({ "id": id, "panicking": thread::panicking() });
            if let (Some(before), Some(now)) = (faults, thread_faults()) {
                end["faults"] = json!(now.saturating_sub(before));
            }
            log.send("end", end);
        }
    }
}

pub(crate) struct Recorder {
    log: Arc<Emitter>,
    writer: Option<JoinHandle<()>>,
    collectors: Vec<Child>,
}

impl Recorder {
    pub(crate) fn start(dir: &Path) -> io::Result<Self> {
        let mut current = CURRENT.write().expect("export diagnostics lock");
        if current.is_some() {
            return Err(io::Error::other("an export recorder is already active"));
        }
        fs::create_dir_all(dir)?;
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(dir.join("events.jsonl"))?;
        let (tx, rx) = mpsc::sync_channel(EVENT_LIMIT);
        let log = Arc::new(Emitter {
            origin: Instant::now(),
            tx,
            stop: AtomicBool::new(false),
            next: AtomicU64::new(0),
            #[cfg(target_os = "linux")]
            active: Mutex::default(),
            dropped: AtomicU64::new(0),
        });
        let started = chrono::Utc::now();
        write(
            &mut file,
            &log.event("session_begin", json!({
                "schema": 2, "utc": started.to_rfc3339(),
                "pid": std::process::id(), "os": std::env::consts::OS,
                "boot_id": fs::read_to_string("/proc/sys/kernel/random/boot_id").ok().map(|s| s.trim().to_owned()),
                "kernel": fs::read_to_string("/proc/sys/kernel/osrelease").ok().map(|s| s.trim().to_owned()),
            })),
        )?;
        file.sync_data()?;
        #[cfg(unix)]
        for path in dir.ancestors().take(3) {
            let _ = File::open(path).and_then(|directory| directory.sync_all());
        }
        let worker_log = log.clone();
        let writer = thread::Builder::new()
            .name("export diagnostics".into())
            .spawn(move || {
                if let Err(err) = collect(file, &worker_log, rx) {
                    tracing::warn!("export diagnostics stopped: {err}");
                }
            })?;
        *current = Some(log.clone());
        drop(current);

        #[cfg(target_os = "linux")]
        let collectors = {
            let reader_log = log.clone();
            monitor(&log, "host", PERIOD, move || {
                let mut host = Host::new();
                memory_configuration(&reader_log);
                move |log: &Emitter| log.send("host", host.sample())
            });
            let mut journal = Command::new("journalctl");
            journal.args([
                "--dmesg",
                "--follow",
                "--no-tail",
                "--no-pager",
                "--output=json",
                "--output-fields=MESSAGE,PRIORITY",
                "--since",
                &format!(
                    "@{}.{:06}",
                    started.timestamp(),
                    started.timestamp_subsec_micros()
                ),
            ]);
            let kernel = lines(journal, &log, "kernel", kernel_sample);
            let mut gpu = Command::new("nvidia-smi");
            gpu.args([
                "--query-gpu=index,name,driver_version,temperature.gpu,power.draw,power.limit,utilization.gpu,utilization.memory,memory.used,memory.total,clocks.current.graphics,pstate,pcie.link.gen.current,pcie.link.width.current",
                "--format=csv,noheader,nounits", "--loop-ms=1000",
            ]);
            kernel
                .into_iter()
                .chain(lines(gpu, &log, "nvidia", gpu_sample))
                .collect()
        };
        #[cfg(not(target_os = "linux"))]
        let collectors = Vec::new();
        Ok(Self {
            log,
            writer: Some(writer),
            collectors,
        })
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        if let Ok(mut current) = CURRENT.write() {
            *current = None;
        }
        for mut child in self.collectors.drain(..) {
            let _ = child.kill();
            // A driver stall can keep nvidia-smi inside the kernel.
            // Reap it without making a finished export wait for it.
            let _ = thread::Builder::new()
                .name("export diagnostics reap".into())
                .spawn(move || child.wait());
        }
        // Wake the writer, which drains any preceding events before closing.
        let _ = self.log.tx.send(
            self.log
                .event("session_end", json!({ "panicking": thread::panicking() })),
        );
        self.log.stop.store(true, Relaxed);
        if let Some(writer) = self.writer.take() {
            let _ = writer.join();
        }
    }
}

fn write(file: &mut impl Write, event: &Event) -> io::Result<()> {
    serde_json::to_writer(&mut *file, event)?;
    file.write_all(b"\n")
}

fn collect(file: File, log: &Emitter, rx: Receiver<Event>) -> io::Result<()> {
    let mut file = BufWriter::new(file);
    let mut next = Instant::now();
    loop {
        match rx.recv_timeout(next.saturating_duration_since(Instant::now())) {
            Ok(event) => {
                write(&mut file, &event)?;
                if event.kind == "kernel" {
                    file.flush()?;
                    file.get_ref().sync_data()?;
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
            Err(mpsc::RecvTimeoutError::Timeout) => {}
        }
        if Instant::now() >= next {
            let dropped = log.dropped.swap(0, Relaxed);
            if dropped > 0 {
                write(
                    &mut file,
                    &log.event("dropped_events", json!({ "count": dropped })),
                )?;
            }
            write(&mut file, &log.event("heartbeat", json!({})))?;
            file.flush()?;
            file.get_ref().sync_data()?;
            next = Instant::now() + PERIOD;
        }
        if log.stop.load(Relaxed) {
            for event in rx.try_iter() {
                write(&mut file, &event)?;
            }
            break;
        }
    }
    file.flush()?;
    file.get_ref().sync_data()
}

#[cfg(target_os = "linux")]
fn monitor<F: FnMut(&Emitter)>(
    log: &Arc<Emitter>,
    name: &'static str,
    interval: Duration,
    setup: impl FnOnce() -> F + Send + 'static,
) {
    let log = log.clone();
    let reader = log.clone();
    let result = thread::Builder::new()
        .name(format!("export diagnostics {name}"))
        .spawn(move || {
            let mut sample = setup();
            while !reader.stop.load(Relaxed) {
                sample(&reader);
                thread::sleep(interval);
            }
        });
    if let Err(err) = result {
        log.send(
            "collector_unavailable",
            json!({ "collector": name, "error": err.to_string() }),
        );
    }
}

#[cfg(target_os = "linux")]
fn kernel_sample(line: &str) -> Option<Value> {
    let event: Value = serde_json::from_str(line).ok()?;
    let priority: u8 = event["PRIORITY"].as_str()?.parse().ok()?;
    let message = event["MESSAGE"].as_str()?;
    // Some hardware notices are logged at info level, including the
    // first line of an AMD machine check and certain NVIDIA Xids.
    let lower = message.to_ascii_lowercase();
    if priority > 4
        && ![
            "hardware error",
            "machine check",
            "nvrm: xid",
            "edac mc",
            "aer:",
            "gpu has fallen",
            "hard lockup",
            "soft lockup",
        ]
        .iter()
        .any(|needle| lower.contains(needle))
    {
        return None;
    }
    Some(
        json!({"utc_us":event["__REALTIME_TIMESTAMP"],"priority":event["PRIORITY"],"message":message}),
    )
}

#[cfg(target_os = "linux")]
fn memory_configuration(log: &Emitter) {
    let result = Command::new("udevadm")
        .args(["info", "--query=property", "--path=/devices/virtual/dmi/id"])
        .output();
    if let Ok(output) = result
        && output.status.success()
    {
        let speeds: BTreeMap<_, _> = String::from_utf8_lossy(&output.stdout)
            .lines()
            .filter_map(|line| line.strip_prefix("MEMORY_DEVICE_")?.split_once('='))
            .filter_map(|(key, value)| {
                Some((
                    key.strip_suffix("_CONFIGURED_SPEED_MTS")?.to_owned(),
                    value.parse::<u32>().ok()?,
                ))
            })
            .collect();
        if !speeds.is_empty() {
            log.send(
                "memory_configuration",
                json!({"configured_mt_s_by_slot": speeds}),
            );
        }
    }
}

#[cfg(target_os = "linux")]
fn lines(
    mut command: Command,
    log: &Arc<Emitter>,
    kind: &'static str,
    parse: fn(&str) -> Option<Value>,
) -> Option<Child> {
    let mut child = match command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
    {
        Ok(child) => child,
        Err(err) => {
            log.send(
                "collector_unavailable",
                json!({ "collector": kind, "error": err.to_string() }),
            );
            return None;
        }
    };
    let stdout = child.stdout.take().expect("the collector stdout is piped");
    let reader_log = log.clone();
    let reader = thread::Builder::new()
        .name(format!("export diagnostics {kind}"))
        .spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let Ok(line) = line else { break };
                if reader_log.stop.load(Relaxed) {
                    return;
                }
                if let Some(mut sample) = parse(&line) {
                    if kind == "kernel" {
                        if let Ok(active) = reader_log.active.lock() {
                            sample["active_at_receipt"] = json!(&*active);
                        }
                        // Only the journal reader waits for capacity. Never drop a
                        // hardware alert just because many photos finished together.
                        if reader_log.tx.send(reader_log.event(kind, sample)).is_err() {
                            break;
                        }
                    } else {
                        reader_log.send(kind, sample);
                    }
                }
            }
            if !reader_log.stop.load(Relaxed) {
                reader_log.send("collector_ended", json!({ "collector": kind }));
            }
        });
    if reader.is_err() {
        let _ = child.kill();
    }
    Some(child)
}

#[cfg(target_os = "linux")]
fn gpu_sample(line: &str) -> Option<Value> {
    let fields: Vec<_> = line.split(',').map(str::trim).collect();
    let [
        index,
        name,
        driver,
        temp,
        power,
        limit,
        gpu,
        memory,
        used,
        total,
        clock,
        state,
        generation,
        width,
    ] = fields.as_slice()
    else {
        return Some(json!({ "message": line }));
    };
    let number = |s: &str| s.parse::<f64>().ok();
    Some(json!({
        "index": number(index), "name": name, "driver": driver, "temperature_c": number(temp),
        "power_w": number(power), "power_limit_w": number(limit), "gpu_pct": number(gpu),
        "memory_activity_pct": number(memory), "vram_used_mib": number(used), "vram_total_mib": number(total),
        "clock_mhz": number(clock), "pstate": state, "pcie_gen": number(generation), "pcie_width": number(width),
    }))
}

#[cfg(target_os = "linux")]
struct Host {
    previous_cpu: Option<(u64, u64)>,
    temperatures: Vec<(String, std::path::PathBuf)>,
}

#[cfg(target_os = "linux")]
impl Host {
    fn new() -> Self {
        Self {
            previous_cpu: None,
            temperatures: temperatures(),
        }
    }

    fn sample(&mut self) -> Value {
        let cpu = fs::read_to_string("/proc/stat").ok().and_then(|text| {
            // Guest times are already included in user and nice.
            let ticks: Vec<u64> = text
                .lines()
                .next()?
                .split_whitespace()
                .skip(1)
                .take(8)
                .filter_map(|value| value.parse().ok())
                .collect();
            let total = ticks.iter().sum::<u64>();
            let idle = ticks.get(3)? + ticks.get(4)?;
            let (old_total, old_idle) = self.previous_cpu.replace((total, idle))?;
            let delta = total.saturating_sub(old_total);
            (delta > 0).then(|| 100.0 * (1.0 - idle.saturating_sub(old_idle) as f64 / delta as f64))
        });
        let temps: Vec<_> = self
            .temperatures
            .iter()
            .filter_map(|(sensor, path)| {
                let degrees = fs::read_to_string(path).ok()?.trim().parse::<f64>().ok()? / 1e3;
                Some(json!({ "sensor": sensor, "c": degrees }))
            })
            .collect();
        let pressure = |path| {
            fs::read_to_string(path)
                .ok()
                .map(|text| text.trim().to_owned())
        };
        json!({
            "cpu_busy_pct": cpu, "temperatures": temps,
            "memory_kib": counters("/proc/meminfo", &["MemAvailable", "MemTotal", "SwapTotal", "SwapFree", "Dirty", "Writeback"]),
            "process": counters("/proc/self/status", &["VmRSS", "VmHWM", "VmSwap", "Threads"]),
            "process_io_bytes": counters("/proc/self/io", &["read_bytes", "write_bytes"]),
            "pressure_cpu": pressure("/proc/pressure/cpu"),
            "pressure_io": pressure("/proc/pressure/io"),
            "pressure_memory": pressure("/proc/pressure/memory"),
        })
    }
}

#[cfg(target_os = "linux")]
fn counters(path: &str, names: &[&str]) -> serde_json::Map<String, Value> {
    let Ok(text) = fs::read_to_string(path) else {
        return Default::default();
    };
    text.lines()
        .filter_map(|line| {
            let (name, value) = line.split_once(':')?;
            if !names.contains(&name) {
                return None;
            }
            let value = value.split_whitespace().next()?.parse::<u64>().ok()?;
            Some((name.to_owned(), json!(value)))
        })
        .collect()
}

#[cfg(target_os = "linux")]
fn temperatures() -> Vec<(String, std::path::PathBuf)> {
    let Ok(hwmon) = fs::read_dir("/sys/class/hwmon") else {
        return Vec::new();
    };
    let mut all = Vec::new();
    for entry in hwmon.flatten() {
        let root = entry.path();
        let Ok(name) = fs::read_to_string(root.join("name")) else {
            continue;
        };
        let name = name.trim();
        if !matches!(name, "k10temp" | "coretemp" | "zenpower" | "nvme") {
            continue;
        }
        let Ok(files) = fs::read_dir(&root) else {
            continue;
        };
        for file in files.flatten() {
            let file_name = file.file_name();
            let Some(index) = file_name
                .to_str()
                .and_then(|s| s.strip_prefix("temp"))
                .and_then(|s| s.strip_suffix("_input"))
            else {
                continue;
            };
            let label = fs::read_to_string(root.join(format!("temp{index}_label")))
                .unwrap_or_else(|_| format!("temp{index}"));
            all.push((
                format!(
                    "{name}/{}/{}",
                    entry.file_name().to_string_lossy(),
                    label.trim()
                ),
                file.path(),
            ));
        }
    }
    all.sort_by(|a, b| a.0.cmp(&b.0));
    all
}
