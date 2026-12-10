//! CPU-only comparison using 20 random original shader containers. No cache writes.
use larp_pipeline::{CacheKey, Converter};
use std::{
    hint::black_box,
    path::PathBuf,
    time::{Instant, SystemTime, UNIX_EPOCH},
};
use xxhash_rust::xxh3::xxh3_128;

struct Shader;
impl Converter for Shader {
    fn id(&self) -> &'static str {
        "shader.dxil"
    }
    fn version(&self) -> u32 {
        2
    }
    fn convert(&self, _: &[u8]) -> anyhow::Result<Vec<u8>> {
        unreachable!()
    }
}

const COUNT: usize = 20;
const ROUNDS: usize = 9;
const TARGET_NS: f64 = 20_000_000.0;

fn batch<T>(input: &[u8], iterations: u64, f: impl Fn(&[u8]) -> T) -> f64 {
    let began = Instant::now();
    for _ in 0..iterations {
        black_box(f(black_box(input)));
    }
    began.elapsed().as_nanos() as f64 / iterations as f64
}

fn measure<T>(input: &[u8], f: impl Fn(&[u8]) -> T) -> (u64, Vec<f64>) {
    let mut iterations = 16;
    let ns = loop {
        let ns = batch(input, iterations, &f);
        if ns * iterations as f64 >= 2_000_000.0 {
            break ns;
        }
        iterations *= 2;
    };
    let iterations = (TARGET_NS / ns).clamp(16.0, 20_000_000.0) as u64;
    (iterations, Vec::with_capacity(ROUNDS))
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted[sorted.len() / 2]
}

fn next(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

fn below(seed: &mut u64, upper: u64) -> u64 {
    let limit = u64::MAX - u64::MAX % upper;
    loop {
        let n = next(seed);
        if n < limit {
            return n % upper;
        }
    }
}

fn key_blake(input: &[u8]) -> CacheKey {
    CacheKey::new(&Shader, input)
}

fn key_xxh(input: &[u8]) -> CacheKey {
    CacheKey::xxh3(&Shader, input)
}

fn json_string(s: &str) -> String {
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() < 3 {
        return Err("usage: hash_bench <created-shaders.bin> <results.json> [seed]".into());
    }
    let catalog = std::fs::read(&args[1])?;
    if !catalog.starts_with(b"VICPSHD1") {
        return Err("unrecognized shader catalog".into());
    }
    let seed = if let Some(seed) = args.get(3) {
        seed.parse()?
    } else {
        SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos() as u64 | 1
    };
    let mut rng = seed;
    let mut selected = Vec::new();
    let mut at = 8usize;
    let mut records = 0usize;
    // Reservoir sampling of complete records; ignore a concurrently appended torn tail.
    while let Some(header) = catalog.get(at..at + 4) {
        let length = u32::from_le_bytes(header.try_into()?) as usize;
        let start = at + 4;
        let Some(end) = start
            .checked_add(length)
            .filter(|&end| end <= catalog.len())
        else {
            break;
        };
        if length == 0 {
            return Err("empty catalog record".into());
        }
        records += 1;
        if selected.len() < COUNT {
            selected.push((records - 1, start, length));
        } else {
            let slot = below(&mut rng, records as u64) as usize;
            if slot < COUNT {
                selected[slot] = (records - 1, start, length);
            }
        }
        at = end;
    }
    if selected.len() != COUNT {
        return Err("fewer than 20 complete shaders".into());
    }
    println!(
        "Sampled {COUNT} of {records} shaders; seed {seed}. All input is in RAM; disk I/O is outside timing."
    );
    let began = Instant::now();
    let mut rows = Vec::new();
    for (sample, &(record, offset, length)) in selected.iter().enumerate() {
        let input = &catalog[offset..offset + length];
        // Same 66-byte build/wave/diagnostics/rules prefix shape as shader_cache::cached.
        // Prefix values are synthetic; hashing cost depends on size, not those settings.
        let mut framed = vec![0; 66];
        framed.extend_from_slice(input);
        let (ib, mut rb) = measure(input, blake3::hash);
        let (ix, mut rx) = measure(input, xxh3_128);
        let (ikb, mut rkb) = measure(&framed, key_blake);
        let (ikx, mut rkx) = measure(&framed, key_xxh);
        // Alternate execution order to reduce fixed thermal/order bias.
        for round in 0..ROUNDS {
            if (sample + round) % 2 == 0 {
                rb.push(batch(input, ib, blake3::hash));
                rx.push(batch(input, ix, xxh3_128));
                rkb.push(batch(&framed, ikb, key_blake));
                rkx.push(batch(&framed, ikx, key_xxh));
            } else {
                rkx.push(batch(&framed, ikx, key_xxh));
                rkb.push(batch(&framed, ikb, key_blake));
                rx.push(batch(input, ix, xxh3_128));
                rb.push(batch(input, ib, blake3::hash));
            }
        }
        println!(
            "{:2}: {:7} bytes; raw {:8.1}/{:8.1} ns; framed key {:8.1}/{:8.1} ns (BLAKE3/XXH3)",
            sample + 1,
            length,
            median(&rb),
            median(&rx),
            median(&rkb),
            median(&rkx)
        );
        rows.push(format!("{{\"sample\":{},\"record\":{},\"offset\":{},\"bytes\":{},\"raw_blake3_ns\":{:?},\"raw_xxh3_ns\":{:?},\"key_blake3_ns\":{:?},\"key_xxh3_ns\":{:?},\"iterations\":[{ib},{ix},{ikb},{ikx}]}}",sample+1,record,offset,length,rb,rx,rkb,rkx));
    }
    let result = format!(
        "{{\n\"catalog\":{},\n\"catalog_snapshot_bytes\":{},\n\"complete_records\":{records},\n\"seed\":{seed},\n\"rounds\":{ROUNDS},\n\"target_round_ms\":20,\n\"elapsed_seconds\":{},\n\"method\":\"Single-thread release build; cache-hot RAM input; black_box; alternating order; raw one-shot and existing streaming cache-key framing; prefix settings synthetic\",\n\"cpu\":{},\n\"avx2\":{},\n\"avx512f\":{},\n\"samples\":[\n{}\n]\n}}\n",
        json_string(&args[1]),
        catalog.len(),
        began.elapsed().as_secs_f64(),
        json_string(&std::env::var("BENCH_CPU_NAME").unwrap_or_default()),
        std::is_x86_feature_detected!("avx2"),
        std::is_x86_feature_detected!("avx512f"),
        rows.join(",\n")
    );
    let out = PathBuf::from(&args[2]);
    if let Some(parent) = out.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(out, result)?;
    Ok(())
}
