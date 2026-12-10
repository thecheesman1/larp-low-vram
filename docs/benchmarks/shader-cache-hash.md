# Shader-cache lookup hashing

This change replaces only the per-lookup shader key digest. Converter ID,
NUL separator, little-endian converter version, build/settings/rule prefix
and shader-container bytes retain their existing order. Other converters
retain BLAKE3. The translator's once-per-process build fingerprint and native
PSO blob identities/checksums also retain BLAKE3.

XXH3-128 is non-cryptographic. It provides a 128-bit lookup identity, rather
than BLAKE3's 256-bit cryptographic digest; this change does not claim equal
adversarial collision resistance. The remaining 16 key bytes are zero so the
existing 64-character cache paths and directory sharding remain unchanged.

## Reproduction

Use a user-owned recorded shader catalog; no shader bytes are distributed here:

```powershell
cargo run --locked --release -p larp-pipeline --example hash_bench -- "<cache>/pipelines/created-shaders.bin" "<results.json>" 1796769295415112801
```

The benchmark uses reservoir sampling of 20 complete shader containers, nine
rounds, alternating algorithm order, black_box, and calibrated iteration
counts. Catalog reading and allocation of a synthetic 66-byte
build/wave/diagnostics/rules prefix occur outside the timed loops. The prefix
has the production layout; its values are synthetic. The framed comparison
calls the production CacheKey constructors. Each table entry below is the
arithmetic mean of the 20 per-sample round medians.

CPU: AMD Ryzen 7 9850X3D, Windows x86-64, rustc 1.98.1/MSVC. Ordinary release
flags use XXH3 SSE2 and BLAKE3's runtime SIMD selection. These are cache-hot,
single-thread CPU microbenchmarks, not cold-disk or end-to-end startup tests.

## Earlier local measurements (2026-12-08)

These used equivalent streaming key framing in the original comparison
harness, 20 random samples from 19,061 complete catalog records and the same
seed above. Results are retained separately from the clean-PR rerun.

| Build | Measurement | BLAKE3 | XXH3-128 | Ratio |
| --- | --- | ---: | ---: | ---: |
| Normal release | Raw container | 2.495 us | 0.169 us | 14.77x |
| Normal release | Framed lookup key | 4.908 us | 0.217 us | 22.62x |
| CPU-native experiment | Raw container | 2.421 us | 0.055 us | 44.24x |
| CPU-native experiment | Framed lookup key | 4.871 us | 0.109 us | 44.50x |

The CPU-native experiment used `-C target-cpu=native` (XXH3 AVX512 on this
machine). The PR does not change compiler target flags or require AVX512.
Normal-release framed-key hashing saved 4.691 us per lookup (95.58% less
hashing time). At one lookup per shader, 20,000 lookups would save about
0.094 CPU-seconds; repeated lookups scale that cost. These measurements do
not establish a comparable improvement in loading time, compilation time,
FPS, frame-time p99, disk throughput or memory use.

## Clean contribution rerun (2026-12-09)

The committed benchmark calls the real CacheKey constructors. This rerun was
performed after the workspace tests, diagnostics check and release build
completed, with normal release flags and no target-cpu override. The catalog
snapshot contained 19,090 complete records (197,466,928 bytes); the same seed
selected 20 containers ranging from 832 to 19,400 bytes. No raw shader content
or catalog is included in this repository.

| Build | Measurement | BLAKE3 | XXH3-128 | Ratio |
| --- | --- | ---: | ---: | ---: |
| Normal release | Raw container | 2.470 us | 0.171 us | 14.45x |
| Normal release | Framed lookup key | 4.798 us | 0.222 us | 21.65x |

## Cache impact

Existing shader lookup keys miss once and translations are cached under new
keys. Old files remain untouched. DXIL generation/encoding is unchanged;
existing native pipeline blobs remain reusable when their DXIL and normal
adapter/driver/PIX scope match. There is no migration, pack format, payload
checksum change, new environment variable, or extra runtime verification.
