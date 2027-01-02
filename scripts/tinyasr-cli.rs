//! Minimal CLI wrapper around tinyasr's live Session engine for deng and deng-blood.
//! Usage: tinyasr-cli --model <model.tzf> [--vad <silero_vad.onnx>] [--lang ku-Sorani] [--threads 4] <audio.wav>

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const MAX_WAV_BYTES: u64 = 64 * 1024 * 1024;

fn open_wav_file(path: &Path) -> std::io::Result<std::fs::File> {
    let mut opts = std::fs::OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        #[cfg(any(target_os = "linux", target_os = "android"))]
        const O_NONBLOCK: i32 = 0o4000;
        #[cfg(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "freebsd",
            target_os = "netbsd",
            target_os = "openbsd",
            target_os = "dragonfly",
        ))]
        const O_NONBLOCK: i32 = 0x0004;
        #[cfg(any(
            target_os = "linux",
            target_os = "android",
            target_os = "macos",
            target_os = "ios",
            target_os = "freebsd",
            target_os = "netbsd",
            target_os = "openbsd",
            target_os = "dragonfly",
        ))]
        opts.custom_flags(O_NONBLOCK);
    }
    opts.open(path)
}

fn read_wav_16k_mono_f32(path: &Path) -> Result<Vec<f32>, String> {
    let file = open_wav_file(path)
        .map_err(|e| format!("failed to open WAV {}: {e}", path.display()))?;
    let meta = file
        .metadata()
        .map_err(|e| format!("failed to stat WAV {}: {e}", path.display()))?;
    if !meta.is_file() {
        return Err(format!("WAV path is not a regular file: {}", path.display()));
    }
    if meta.len() > MAX_WAV_BYTES {
        return Err(format!("WAV file exceeds {} byte limit", MAX_WAV_BYTES));
    }
    let mut b = Vec::new();
    file.take(MAX_WAV_BYTES + 1)
        .read_to_end(&mut b)
        .map_err(|e| format!("failed to read WAV {}: {e}", path.display()))?;
    if b.len() as u64 > MAX_WAV_BYTES {
        return Err(format!("WAV file exceeds {} byte limit", MAX_WAV_BYTES));
    }
    if b.len() < 12 || &b[0..4] != b"RIFF" || &b[8..12] != b"WAVE" {
        return Err("expected RIFF/WAVE file".to_string());
    }
    let riff_size = u32::from_le_bytes([b[4], b[5], b[6], b[7]]) as usize;
    let container_end = 8usize
        .checked_add(riff_size)
        .filter(|&e| e >= 12 && e <= b.len())
        .ok_or_else(|| "invalid or truncated RIFF container size".to_string())?;
    let mut off = 12usize;
    let mut audio_fmt = 0u16;
    let mut sr = 0u32;
    let mut ch = 0u16;
    let mut bits = 0u16;
    let mut has_fmt = false;
    while off < container_end {
        let hdr_end = off
            .checked_add(8)
            .filter(|&end| end <= container_end)
            .ok_or_else(|| "truncated WAV chunk header".to_string())?;
        let id = &b[off..off + 4];
        let sz = u32::from_le_bytes([b[off + 4], b[off + 5], b[off + 6], b[off + 7]]) as usize;
        let end = hdr_end
            .checked_add(sz)
            .filter(|&e| e <= container_end)
            .ok_or_else(|| "truncated WAV chunk data".to_string())?;
        let data = &b[hdr_end..end];
        if id == b"fmt " {
            if data.len() < 16 {
                return Err(format!("WAV fmt chunk too short: {} bytes", data.len()));
            }
            audio_fmt = u16::from_le_bytes([data[0], data[1]]);
            ch = u16::from_le_bytes([data[2], data[3]]);
            sr = u32::from_le_bytes([data[4], data[5], data[6], data[7]]);
            bits = u16::from_le_bytes([data[14], data[15]]);
            has_fmt = true;
        } else if id == b"data" {
            if !has_fmt {
                return Err("WAV data chunk appeared before fmt chunk".to_string());
            }
            if audio_fmt != 1 {
                return Err(format!("expected uncompressed PCM WAV (format 1), got format {audio_fmt}"));
            }
            if sr != 16000 || ch != 1 || bits != 16 {
                return Err(format!("expected 16kHz mono 16-bit PCM WAV, got sr={sr} ch={ch} bits={bits}"));
            }
            if data.len() % 2 != 0 {
                return Err(format!("misaligned PCM16 WAV data length: {} bytes", data.len()));
            }
            return Ok(data
                .chunks_exact(2)
                .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
                .collect());
        }
        off = end
            .checked_add(sz & 1)
            .ok_or_else(|| "WAV chunk offset overflow".to_string())?;
    }
    Err("WAV missing data chunk".to_string())
}

fn find_vad_path(explicit: Option<PathBuf>, model_path: &Path) -> Result<PathBuf, String> {
    if let Some(p) = explicit {
        return if p.is_file() {
            Ok(p)
        } else {
            Err(format!("VAD model not found: {}", p.display()))
        };
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            let beside_exe = exe_dir.join("silero_vad.onnx");
            if beside_exe.is_file() {
                return Ok(beside_exe);
            }
        }
    }
    if let Some(dir) = model_path.parent() {
        let sibling = dir.join("silero_vad.onnx");
        if sibling.is_file() {
            return Ok(sibling);
        }
        if let Some(parent) = dir.parent() {
            let up = parent.join("silero_vad.onnx");
            if up.is_file() {
                return Ok(up);
            }
        }
    }
    Err("silero_vad.onnx not found next to model or tinyasr-cli; pass --vad <path>".to_string())
}

fn run() -> Result<(), String> {
    let args: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();
    let mut model_path: Option<PathBuf> = None;
    let mut vad_path: Option<PathBuf> = None;
    let mut lang: Option<String> = None;
    let mut threads: usize = 4;
    let mut wav_path: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].to_str() {
            Some("--model") => {
                i += 1;
                model_path = Some(PathBuf::from(args.get(i).ok_or("--model requires a path")?));
            }
            Some("--vad") => {
                i += 1;
                vad_path = Some(PathBuf::from(args.get(i).ok_or("--vad requires a path")?));
            }
            Some("--lang") => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or("--lang requires a language code")?
                    .to_str()
                    .ok_or("--lang must be valid UTF-8")?;
                lang = Some(val.to_string());
            }
            Some("--threads") => {
                i += 1;
                threads = args
                    .get(i)
                    .ok_or("--threads requires a number")?
                    .to_str()
                    .ok_or("invalid --threads value")?
                    .parse::<usize>()
                    .map_err(|_| "invalid --threads value".to_string())?
                    .clamp(1, 16);
            }
            Some("-h") | Some("--help") => {
                println!("Usage: tinyasr-cli --model <model.tzf> [--vad <silero_vad.onnx>] [--lang <code>] [--threads N] <audio.wav>");
                return Ok(());
            }
            Some(other) if other.starts_with('-') => {
                return Err(format!("unknown flag: {other}"));
            }
            _ => {
                if wav_path.is_some() {
                    return Err("only one input WAV file is supported".to_string());
                }
                wav_path = Some(PathBuf::from(&args[i]));
            }
        }
        i += 1;
    }

    let model_path = model_path.ok_or("--model is required")?;
    let wav_path = wav_path.ok_or("input WAV path is required")?;
    let vad_path = find_vad_path(vad_path, &model_path)?;

    let mut models = tinyasr::Models::load_file(&model_path, &vad_path)
        .map_err(|e| format!("failed to load TinyASR model: {e}"))?;
    models.set_threads(threads);

    let chosen_lang = match lang {
        Some(l) if !l.trim().is_empty() => l,
        _ => {
            let langs = models.langs();
            if langs.contains(&"ku-Sorani") {
                "ku-Sorani".to_string()
            } else {
                langs.first().copied().ok_or("model exposes no languages")?.to_string()
            }
        }
    };

    let pcm = read_wav_16k_mono_f32(&wav_path)?;
    let mut session = tinyasr::Session::new(&models, &chosen_lang, Default::default())
        .map_err(|e| format!("failed to start TinyASR session: {e}"))?;

    let mut words = Vec::new();
    for chunk in pcm.chunks(1600) {
        for ev in session.push(chunk) {
            if let tinyasr::Event::Commit(ws) = ev {
                for w in ws {
                    if !w.text.is_empty() {
                        words.push(w);
                    }
                }
            }
        }
    }
    for ev in session.finish() {
        if let tinyasr::Event::Commit(ws) = ev {
            for w in ws {
                if !w.text.is_empty() {
                    words.push(w);
                }
            }
        }
    }

    let mut out = String::new();
    for w in words {
        if !out.is_empty() && !w.join {
            out.push(' ');
        }
        out.push_str(&w.text);
    }
    println!("text: {out}");
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}
