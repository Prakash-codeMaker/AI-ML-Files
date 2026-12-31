use std::env;
use std::fs;
use std::path::Path;

use tinyasr::{Models, Transcription};

fn json_string(s: &str) -> String {
    let mut out = String::from("\"");
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    if args.len() != 5 {
        return Err("usage: runtime_eval MODEL.tzf VAD.onnx MANIFEST.tsv BEAM".into());
    }
    let model_path = Path::new(&args[1]);
    let vad_path = Path::new(&args[2]);
    let manifest_path = Path::new(&args[3]);
    let beam: usize = args[4].parse().map_err(|_| "beam must be an integer")?;

    let models = Models::load_file(model_path, vad_path)
        .map_err(|e| format!("TinyASR model load failed: {e}"))?;
    let available = models.langs();
    eprintln!("TinyASR runtime v{}; languages={:?}; beam={}", tinyasr::version(), available, beam);
    let mut models = models;
    models.set_threads(2);

    let manifest = fs::read_to_string(manifest_path)
        .map_err(|e| format!("cannot read manifest: {e}"))?;
    for (line_no, line) in manifest.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let mut fields = line.splitn(3, '\t');
        let lang = fields.next().ok_or("manifest row missing language")?;
        let audio_path = fields.next().ok_or("manifest row missing audio path")?;
        let reference = fields.next().ok_or("manifest row missing reference")?;
        if lang.is_empty() || reference.contains('\n') {
            return Err(format!("invalid manifest row {}", line_no + 1));
        }

        let bytes = fs::read(audio_path)
            .map_err(|e| format!("cannot read audio {}: {e}", audio_path))?;
        if bytes.len() % 4 != 0 {
            return Err(format!("audio file is not raw little-endian f32: {}", audio_path));
        }
        let pcm: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        if pcm.is_empty() || pcm.iter().any(|x| !x.is_finite()) {
            return Err(format!("empty or invalid PCM: {}", audio_path));
        }

        let mut transcription = Transcription::new(&models, lang, beam)
            .map_err(|e| format!("cannot create transcription for {lang}: {e}"))?;
        transcription.push(&pcm);
        transcription.finish();

        let mut hypothesis = String::new();
        for words in transcription {
            for word in words {
                if !hypothesis.is_empty() && !word.join {
                    hypothesis.push(' ');
                }
                hypothesis.push_str(&word.text);
            }
        }
        println!(
            "{{\"language\":{},\"reference\":{},\"hypothesis\":{}}}",
            json_string(lang),
            json_string(reference),
            json_string(&hypothesis)
        );
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(2);
    }
}
