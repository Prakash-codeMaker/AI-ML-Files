use std::env;
use std::fs;
use std::io::{self, Read, Write};
use std::path::Path;

use tinyasr::{Models, Transcription, Word};

const READY_MARKER: u64 = u64::MAX;
const MAX_AUDIO_SAMPLES: u64 = 16_000 * 60 * 60 * 2;

fn read_u16_or_eof<R: Read>(reader: &mut R) -> io::Result<Option<u16>> {
    let mut first = [0u8; 1];
    if reader.read(&mut first)? == 0 {
        return Ok(None);
    }
    let mut second = [0u8; 1];
    reader.read_exact(&mut second)?;
    Ok(Some(u16::from_le_bytes([first[0], second[0]])))
}

fn read_u64<R: Read>(reader: &mut R) -> io::Result<u64> {
    let mut raw = [0u8; 8];
    reader.read_exact(&mut raw)?;
    Ok(u64::from_le_bytes(raw))
}

fn format_words(words: impl IntoIterator<Item = Word>) -> String {
    let mut output = String::new();
    for word in words {
        if !word.join && !output.is_empty() {
            output.push(' ');
        }
        output.push_str(&word.text);
    }
    output
}

fn transcribe(models: &Models, language: &str, beam: usize, pcm: &[f32]) -> Result<String, String> {
    let mut transcription = Transcription::new(models, language, beam)?;
    transcription.push(pcm);
    transcription.finish();
    let words = transcription.flat_map(|piece| piece.into_iter());
    Ok(format_words(words))
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    if args.len() != 5 {
        return Err(
            "usage: tinyasr_runner <model.tzf> <silero_vad.onnx> <threads> <beam>".into(),
        );
    }
    let model_path = Path::new(&args[1]);
    let vad_path = Path::new(&args[2]);
    let threads: usize = args[3].parse()?;
    let beam: usize = args[4].parse()?;
    if !(1..=64).contains(&threads) {
        return Err("threads must be between 1 and 64".into());
    }
    if !(1..=16).contains(&beam) {
        return Err("beam must be between 1 and 16".into());
    }
    if !model_path.is_file() || !vad_path.is_file() {
        return Err("the model and VAD files must exist".into());
    }

    let mut models = Models::load_file(model_path, vad_path)
        .map_err(|reason| io::Error::new(io::ErrorKind::InvalidData, reason))?;
    models.set_threads(threads);

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut input = stdin.lock();
    let mut output = stdout.lock();

    // A ready marker means model and VAD loading have finished. Python can now
    // attribute startup/download time separately from per-clip inference time.
    output.write_all(&READY_MARKER.to_le_bytes())?;
    output.flush()?;

    loop {
        let Some(language_length) = read_u16_or_eof(&mut input)? else {
            break;
        };
        if !(1..=32).contains(&language_length) {
            return Err("invalid language-code length in request".into());
        }
        let mut language_bytes = vec![0u8; language_length as usize];
        input.read_exact(&mut language_bytes)?;
        let language = String::from_utf8(language_bytes)?;
        if !language.is_ascii() {
            return Err("language code must be ASCII".into());
        }

        let sample_count = read_u64(&mut input)?;
        if sample_count == 0 || sample_count > MAX_AUDIO_SAMPLES {
            return Err("audio sample count is outside the supported 1-sample to 2-hour range".into());
        }
        let byte_count = usize::try_from(sample_count)?
            .checked_mul(4)
            .ok_or("audio byte count overflow")?;
        let mut pcm_bytes = vec![0u8; byte_count];
        input.read_exact(&mut pcm_bytes)?;
        let pcm: Vec<f32> = pcm_bytes
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();
        if pcm.iter().any(|sample| !sample.is_finite()) {
            return Err("audio contains a non-finite sample".into());
        }

        let transcript = transcribe(&models, &language, beam, &pcm)
            .map_err(|reason| io::Error::new(io::ErrorKind::InvalidData, reason))?;
        let transcript_bytes = transcript.as_bytes();
        output.write_all(&(transcript_bytes.len() as u64).to_le_bytes())?;
        output.write_all(transcript_bytes)?;
        output.flush()?;
    }

    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("tinyasr_runner: {error}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::format_words;
    use tinyasr::Word;

    #[test]
    fn respects_tinyasr_join_flag_and_punctuation() {
        let words = vec![
            Word { text: "नमस्ते".into(), start: 0.0, end: 0.5, join: false },
            Word { text: ",".into(), start: 0.5, end: 0.55, join: true },
            Word { text: "दुनिया".into(), start: 0.6, end: 1.0, join: false },
            Word { text: "!".into(), start: 1.0, end: 1.05, join: true },
        ];
        assert_eq!(format_words(words), "नमस्ते, दुनिया!");
    }
}
