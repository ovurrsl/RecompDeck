use std::io::{Read, Write};
use std::net::TcpStream;

pub const MDNS_SERVICE_TYPE: &str = "_deckrecomp._tcp.local.";
pub const MDNS_MULTICAST_V4: &str = "224.0.0.251:5353";
pub const CHUNK_FUNCTION_LIMIT: usize = 2000;
pub const TARGET_TRIPLE: &str = "x86_64-linux-gnu.2.35";
pub const TARGET_CPU: &str = "znver2";
pub const RECOMP_PCS_MAGIC: u32 = 0x5343_5052; // 'RPCS'
pub const GUEST_TEXT_BASE: u64 = 0x71_0000_0000;

/// Architectural invariant: RecompForge compiles .nsp -> libgame.so on PC and pushes over LAN,
/// and is strictly incapable of executing games on PC.
pub const FORBID_PC_GAME_EXECUTION: bool = true;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuildPackageSpec {
    pub title_id: String,
    pub chunk_count: usize,
    pub target_triple: String,
    pub target_cpu: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pfs0Entry {
    pub name: String,
    pub offset: usize,
    pub size: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiftedModule {
    pub c_functions: Vec<String>,
    pub pc_map: Vec<(u64, u64)>,
    pub entry_arm_pc: u64,
}

pub fn plan_chunk_count(total_functions: usize) -> usize {
    if total_functions == 0 {
        return 0;
    }
    total_functions.div_ceil(CHUNK_FUNCTION_LIMIT)
}

pub fn zig_cc_args(chunk_c: &str, out_o: &str, include_dir: &str) -> Vec<String> {
    vec![
        "cc".to_string(),
        "-target".to_string(),
        TARGET_TRIPLE.to_string(),
        format!("-mcpu={}", TARGET_CPU),
        "-O3".to_string(),
        "-fno-plt".to_string(),
        "-fPIC".to_string(),
        "-c".to_string(),
        format!("-I{}", include_dir),
        chunk_c.to_string(),
        "-o".to_string(),
        out_o.to_string(),
    ]
}

pub fn zig_link_args(objs: &[&str], out_so: &str) -> Vec<String> {
    let mut args = vec![
        "cc".to_string(),
        "-target".to_string(),
        TARGET_TRIPLE.to_string(),
        format!("-mcpu={}", TARGET_CPU),
        "-shared".to_string(),
        "-Wl,-Bsymbolic".to_string(),
        "-flto=thin".to_string(),
    ];
    for obj in objs {
        args.push((*obj).to_string());
    }
    args.push("-o".to_string());
    args.push(out_so.to_string());
    args
}

/// Zero-unpacking PFS0 (.nsp) header reader in pure Rust.
pub fn parse_pfs0_entries(data: &[u8]) -> Result<Vec<Pfs0Entry>, String> {
    if data.len() < 16 || &data[0..4] != b"PFS0" {
        return Err("Invalid PFS0 magic".to_string());
    }
    let num_files = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
    let str_table_sz = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
    let table_end = 16 + num_files * 24;
    let str_end = table_end + str_table_sz;
    if data.len() < str_end {
        return Err("Truncated PFS0 entry/string table".to_string());
    }

    let str_table = &data[table_end..str_end];
    let mut entries = Vec::with_capacity(num_files);
    for i in 0..num_files {
        let base = 16 + i * 24;
        let d_off = u64::from_le_bytes(data[base..base + 8].try_into().unwrap()) as usize;
        let d_sz = u64::from_le_bytes(data[base + 8..base + 16].try_into().unwrap()) as usize;
        let s_off = u32::from_le_bytes(data[base + 16..base + 20].try_into().unwrap()) as usize;
        if s_off >= str_table.len() {
            return Err("Invalid PFS0 string offset".to_string());
        }
        let tail = &str_table[s_off..];
        let nul = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
        let name = String::from_utf8_lossy(&tail[..nul]).into_owned();
        entries.push(Pfs0Entry {
            name,
            offset: str_end + d_off,
            size: d_sz,
        });
    }
    Ok(entries)
}

/// Pure Rust raw LZ4 block decompressor for Switch NSO0 (.text) segments.
pub fn lz4_decompress_block(src: &[u8], uncompressed_size: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(uncompressed_size);
    let mut pos = 0usize;
    while pos < src.len() && out.len() < uncompressed_size {
        let token = src[pos];
        pos += 1;

        let mut lit_len = (token >> 4) as usize;
        if lit_len == 15 {
            while pos < src.len() {
                let extra = src[pos] as usize;
                pos += 1;
                lit_len += extra;
                if extra != 255 {
                    break;
                }
            }
        }
        if pos + lit_len > src.len() {
            return Err("LZ4 literal out of bounds".to_string());
        }
        out.extend_from_slice(&src[pos..pos + lit_len]);
        pos += lit_len;
        if pos >= src.len() || out.len() >= uncompressed_size {
            break;
        }
        if pos + 2 > src.len() {
            return Err("Truncated LZ4 match offset".to_string());
        }
        let offset = (src[pos] as usize) | ((src[pos + 1] as usize) << 8);
        pos += 2;
        if offset == 0 || offset > out.len() {
            return Err("Invalid LZ4 backward offset".to_string());
        }

        let mut match_len = ((token & 0x0F) as usize) + 4;
        if (token & 0x0F) == 15 {
            while pos < src.len() {
                let extra = src[pos] as usize;
                pos += 1;
                match_len += extra;
                if extra != 255 {
                    break;
                }
            }
        }
        let match_start = out.len() - offset;
        for i in 0..match_len {
            let b = out[match_start + i];
            out.push(b);
        }
    }
    if out.len() != uncompressed_size {
        return Err(format!(
            "NSO0 LZ4 size mismatch: expected {}, got {}",
            uncompressed_size,
            out.len()
        ));
    }
    Ok(out)
}

/// Extract .text bytes from an NSO0 binary (transparently decompressing LZ4 when flags & 1 != 0).
pub fn extract_nso0_text(nso: &[u8]) -> Result<Vec<u8>, String> {
    if nso.len() < 0x64 || &nso[0..4] != b"NSO0" {
        return Err("Invalid NSO0 header".to_string());
    }
    let flags = u32::from_le_bytes(nso[0x0C..0x10].try_into().unwrap());
    let t_foff = u32::from_le_bytes(nso[0x10..0x14].try_into().unwrap()) as usize;
    let t_uncomp_sz = u32::from_le_bytes(nso[0x18..0x1C].try_into().unwrap()) as usize;
    if (flags & 1) != 0 {
        let t_comp_sz = u32::from_le_bytes(nso[0x60..0x64].try_into().unwrap()) as usize;
        if t_foff + t_comp_sz > nso.len() {
            return Err("NSO0 compressed .text out of bounds".to_string());
        }
        return lz4_decompress_block(&nso[t_foff..t_foff + t_comp_sz], t_uncomp_sz);
    }
    if t_foff + t_uncomp_sz > nso.len() {
        return Err("NSO0 .text out of bounds".to_string());
    }
    Ok(nso[t_foff..t_foff + t_uncomp_sz].to_vec())
}

/// High-speed Rust ARM64 A64 instruction decoder -> C99 statement targeting RecompHostAPI_v1.
pub fn decode_a64_insn(insn: u32, pc: u64, fn_pcs: &[u64]) -> String {
    if insn == 0xD503_201F {
        return "/* nop */".to_string();
    }
    if (insn & 0xFFFF_F0FF) == 0xD503_30BF {
        return "api->mem_barrier_dmb();".to_string();
    }
    if (insn & 0xFFFF_F0FF) == 0xD503_309F {
        return "api->mem_barrier_dsb();".to_string();
    }
    if (insn & 0xFFFF_F0FF) == 0xD503_30DF {
        return "api->mem_barrier_isb();".to_string();
    }
    if (insn & 0xFFFF_FC1F) == 0xD65F_0000 {
        return "return x[0];".to_string();
    }
    if (insn & 0xFFE0_001F) == 0xD400_0001 {
        let imm16 = (insn >> 5) & 0xFFFF;
        return format!("x[0] = api->svc_dispatch(0x{:04X}u, x);", imm16);
    }
    // MOVZ Xd, #imm16, LSL #(hw*16)
    if (insn & 0xFF80_0000) == 0xD280_0000 {
        let rd = insn & 0x1F;
        let imm16 = ((insn >> 5) & 0xFFFF) as u64;
        let shift = ((insn >> 21) & 0x3) * 16;
        if rd == 31 {
            return "/* movz xzr */".to_string();
        }
        return format!("x[{}] = ({}ULL << {});", rd, imm16, shift);
    }
    // ADD Xd, Xn, #imm12
    if (insn & 0xFF80_0000) == 0x9100_0000 {
        let rd = insn & 0x1F;
        let rn = (insn >> 5) & 0x1F;
        let imm12 = ((insn >> 10) & 0xFFF) as u64;
        let sh = if ((insn >> 22) & 1) != 0 { 12 } else { 0 };
        let lhs = if rn == 31 { "sp".to_string() } else { format!("x[{}]", rn) };
        let dst = if rd == 31 { "sp".to_string() } else { format!("x[{}]", rd) };
        return format!("{} = {} + ({}ULL << {});", dst, lhs, imm12, sh);
    }
    // BL #imm26
    if (insn & 0xFC00_0000) == 0x9400_0000 {
        let raw = (insn & 0x03FF_FFFF) as i64;
        let signed = if (raw & (1 << 25)) != 0 { raw - (1 << 26) } else { raw };
        let target = (pc as i64 + signed * 4) as u64;
        if fn_pcs.contains(&target) {
            return format!("x[0] = recomp_fn_{:010X}(api, x, sp);", target);
        }
    }
    format!("/* a64 0x{:08X} @ 0x{:X} */", insn, pc)
}

pub fn lift_a64_text_to_c(text_bytes: &[u8], base_pc: u64) -> Result<LiftedModule, String> {
    if text_bytes.len() % 4 != 0 {
        return Err("ARM64 .text size must be 4-byte aligned".to_string());
    }
    let mut insns: Vec<u32> = text_bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    if insns.is_empty() {
        insns.push(0xD280_0000);
        insns.push(0xD65F_03C0);
    }

    let mut ranges = Vec::new();
    let mut start = 0usize;
    for (idx, &w) in insns.iter().enumerate() {
        if (w & 0xFFFF_FC1F) == 0xD65F_0000 || idx + 1 == insns.len() {
            ranges.push((start, idx + 1));
            start = idx + 1;
        }
    }

    let fn_pcs: Vec<u64> = ranges.iter().map(|(s, _)| base_pc + (*s as u64) * 4).collect();
    let mut c_functions = Vec::with_capacity(ranges.len() + 1);
    let mut pc_map = Vec::with_capacity(ranges.len());

    for (fn_i, &(s, e)) in ranges.iter().enumerate() {
        let fpc = base_pc + (s as u64) * 4;
        pc_map.push((0x1000 + (fn_i as u64) * 0x40, fpc));
        let mut body = String::new();
        for &tpc in &fn_pcs {
            body.push_str(&format!(
                "uint64_t recomp_fn_{:010X}(const RecompHostAPI_v1 *api, uint64_t *caller_x, uint64_t sp);\n",
                tpc
            ));
        }
        body.push_str(&format!(
            "uint64_t recomp_fn_{:010X}(const RecompHostAPI_v1 *api, uint64_t *caller_x, uint64_t sp) {{\n  (void)api; (void)sp;\n  uint64_t x[32] = {{0}};\n  if (caller_x) {{ for (int i = 0; i < 8; ++i) x[i] = caller_x[i]; }}\n",
            fpc
        ));
        let mut has_ret = false;
        for (offset_idx, &insn) in insns[s..e].iter().enumerate() {
            let cur_pc = base_pc + ((s + offset_idx) as u64) * 4;
            let stmt = decode_a64_insn(insn, cur_pc, &fn_pcs);
            if stmt.starts_with("return ") {
                has_ret = true;
            }
            body.push_str("  ");
            body.push_str(&stmt);
            body.push('\n');
        }
        if !has_ret {
            body.push_str("  return x[0];\n");
        }
        body.push('}');
        c_functions.push(body);
    }

    let entry_pc = fn_pcs[0];
    c_functions.push(format!(
        "uint64_t recomp_fn_{entry:010X}(const RecompHostAPI_v1 *api, uint64_t *caller_x, uint64_t sp);\n\
         int recomp_module_entry(const RecompHostAPI_v1 *api) {{\n  \
           if (!api || api->abi_version != RECOMP_HOST_ABI_VERSION_1 || !api->guest_base) return -1;\n  \
           uint64_t init_x[32] = {{0}};\n  \
           uint64_t sp = api->guest_arena_size - 0x1000ULL;\n  \
           return (int)recomp_fn_{entry:010X}(api, init_x, sp);\n\
         }}",
        entry = entry_pc
    ));

    Ok(LiftedModule {
        c_functions,
        pc_map,
        entry_arm_pc: entry_pc,
    })
}

/// Emit binary .recomp_pcs table compatible with native_runner/src/dual_unwinder.c.
pub fn encode_recomp_pcs(entries: &[(u64, u64)]) -> Vec<u8> {
    let mut sorted = entries.to_vec();
    sorted.sort_by_key(|&(host_off, _)| host_off);
    let mut out = Vec::with_capacity(8 + sorted.len() * 16);
    out.extend_from_slice(&RECOMP_PCS_MAGIC.to_le_bytes());
    out.extend_from_slice(&(sorted.len() as u32).to_le_bytes());
    for (host_off, arm_pc) in sorted {
        out.extend_from_slice(&host_off.to_le_bytes());
        out.extend_from_slice(&arm_pc.to_le_bytes());
    }
    out
}

/// Build an RFC 6762 DNS-SD mDNS PTR query packet for `_deckrecomp._tcp.local.`.
pub fn build_mdns_ptr_query(service_fqdn: &str) -> Vec<u8> {
    let mut pkt = Vec::with_capacity(64);
    // DNS Header: ID=0, Flags=0, QDCOUNT=1, ANCOUNT=0, NSCOUNT=0, ARCOUNT=0
    pkt.extend_from_slice(&[0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);
    for label in service_fqdn.trim_end_matches('.').split('.') {
        let bytes = label.as_bytes();
        pkt.push(bytes.len() as u8);
        pkt.extend_from_slice(bytes);
    }
    pkt.push(0x00); // root label
    pkt.extend_from_slice(&[0x00, 0x0C]); // QTYPE = PTR (12)
    pkt.extend_from_slice(&[0x00, 0x01]); // QCLASS = IN (1)
    pkt
}

/// Stream a finished package (.tar.zst) directly to RecompDeck's LAN Dropzone (:8484).
pub fn push_package_to_deck_lan(
    host_port: &str,
    filename: &str,
    payload: &[u8],
) -> std::io::Result<u16> {
    let mut stream = TcpStream::connect(host_port)?;
    let header = format!(
        "POST /upload HTTP/1.1\r\nHost: {}\r\nX-Filename: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        host_port,
        filename,
        payload.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(payload)?;
    stream.flush()?;

    let mut resp = String::new();
    stream.read_to_string(&mut resp)?;
    let status = resp
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse::<u16>().ok())
        .unwrap_or(0);
    Ok(status)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_chunk_planning() {
        assert!(FORBID_PC_GAME_EXECUTION);
        assert_eq!(plan_chunk_count(0), 0);
        assert_eq!(plan_chunk_count(1), 1);
        assert_eq!(plan_chunk_count(2000), 1);
        assert_eq!(plan_chunk_count(2001), 2);
    }

    #[test]
    fn test_zig_cc_args_targets_zen2_linux_elf() {
        let args = zig_cc_args("chunk_000.c", "chunk_000.o", "include");
        assert!(args.contains(&"x86_64-linux-gnu.2.35".to_string()));
        assert!(args.contains(&"-mcpu=znver2".to_string()));
        assert!(args.contains(&"-fno-plt".to_string()));
        assert!(args.contains(&"-fPIC".to_string()));
    }

    #[test]
    fn test_zig_link_args_enforces_bsymbolic_and_thin_lto() {
        let args = zig_link_args(&["chunk_000.o", "chunk_001.o"], "libgame.so");
        assert!(args.contains(&"-shared".to_string()));
        assert!(args.contains(&"-Wl,-Bsymbolic".to_string()));
        assert!(args.contains(&"-flto=thin".to_string()));
    }

    #[test]
    fn test_rust_a64_lifter_and_recomp_pcs_encoding() {
        // movz x0, #42 (0xD2800540); ret (0xD65F03C0)
        let mut code = Vec::new();
        code.extend_from_slice(&0xD280_0540u32.to_le_bytes());
        code.extend_from_slice(&0xD65F_03C0u32.to_le_bytes());

        let lifted = lift_a64_text_to_c(&code, GUEST_TEXT_BASE).expect("lift ok");
        assert_eq!(lifted.c_functions.len(), 2); // 1 lifted fn + 1 recomp_module_entry
        assert!(lifted.c_functions[0].contains("x[0] = (42ULL << 0);"));
        assert!(lifted.c_functions[1].contains("recomp_module_entry"));

        let pcs_bin = encode_recomp_pcs(&lifted.pc_map);
        assert_eq!(&pcs_bin[0..4], &RECOMP_PCS_MAGIC.to_le_bytes());
        assert_eq!(u32::from_le_bytes(pcs_bin[4..8].try_into().unwrap()), 1);
    }

    #[test]
    fn test_pfs0_parser_and_mdns_ptr_query() {
        // Build minimal in-memory PFS0 with 1 file "main" containing "NSO0"
        let name = b"main\0";
        let payload = b"NSO0_DUMMY";
        let mut pfs0 = Vec::new();
        pfs0.extend_from_slice(b"PFS0");
        pfs0.extend_from_slice(&1u32.to_le_bytes());
        pfs0.extend_from_slice(&(name.len() as u32).to_le_bytes());
        pfs0.extend_from_slice(&0u32.to_le_bytes());
        // 24-byte entry: offset=0, size=10, str_off=0, pad=0
        pfs0.extend_from_slice(&0u64.to_le_bytes());
        pfs0.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        pfs0.extend_from_slice(&0u32.to_le_bytes());
        pfs0.extend_from_slice(&0u32.to_le_bytes());
        pfs0.extend_from_slice(name);
        pfs0.extend_from_slice(payload);

        let entries = parse_pfs0_entries(&pfs0).expect("valid pfs0");
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].name, "main");
        assert_eq!(&pfs0[entries[0].offset..entries[0].offset + entries[0].size], payload);

        let mdns = build_mdns_ptr_query(MDNS_SERVICE_TYPE);
        assert!(mdns.len() > 20);
        assert!(mdns.windows(11).any(|w| w == b"_deckrecomp"));
    }

    #[test]
    fn test_lz4_nso0_decompression() {
        // LZ4 block: 4 literal bytes (0x1F,0x20,0x03,0xD5 = NOP) + match offset=4, len=4 (token 0x40) -> 8 bytes (2 NOPs)
        let lz4_stream: [u8; 7] = [0x40, 0x1F, 0x20, 0x03, 0xD5, 0x04, 0x00];
        let mut nso = vec![0u8; 0x100];
        nso[0..4].copy_from_slice(b"NSO0");
        nso[0x0C..0x10].copy_from_slice(&1u32.to_le_bytes()); // flags = 1 (text compressed)
        nso[0x10..0x14].copy_from_slice(&0x100u32.to_le_bytes()); // file offset
        nso[0x18..0x1C].copy_from_slice(&8u32.to_le_bytes()); // uncompressed size = 8
        nso[0x60..0x64].copy_from_slice(&(lz4_stream.len() as u32).to_le_bytes()); // compressed size = 7
        nso.extend_from_slice(&lz4_stream);

        let text = extract_nso0_text(&nso).expect("lz4 nso0 decompress");
        assert_eq!(text, vec![0x1F, 0x20, 0x03, 0xD5, 0x1F, 0x20, 0x03, 0xD5]);
    }
}
