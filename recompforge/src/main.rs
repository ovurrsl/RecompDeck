use recompforge::{
    build_mdns_ptr_query, plan_chunk_count, push_package_to_deck_lan, FORBID_PC_GAME_EXECUTION,
    MDNS_MULTICAST_V4, MDNS_SERVICE_TYPE, TARGET_CPU, TARGET_TRIPLE,
};
use std::fs;
use std::net::UdpSocket;

fn main() {
    assert!(FORBID_PC_GAME_EXECUTION);
    let args: Vec<String> = std::env::args().collect();

    if args.iter().any(|a| a == "--version") {
        println!("recompforge 2.0.0 ({} -mcpu={})", TARGET_TRIPLE, TARGET_CPU);
        return;
    }

    if args.iter().any(|a| a == "--run" || a == "--exec") {
        eprintln!("Error: RecompForge is a headless builder for Steam Deck and cannot execute games on PC.");
        std::process::exit(2);
    }

    if args.iter().any(|a| a == "--discover") {
        let query = build_mdns_ptr_query(MDNS_SERVICE_TYPE);
        if let Ok(sock) = UdpSocket::bind("0.0.0.0:0") {
            let _ = sock.send_to(&query, MDNS_MULTICAST_V4);
        }
        println!("Sent mDNS discovery query for {}", MDNS_SERVICE_TYPE);
        return;
    }

    // --push <host:port> <package.tar.zst>
    if let Some(pos) = args.iter().position(|a| a == "--push") {
        if pos + 2 < args.len() {
            let addr = &args[pos + 1];
            let pkg_path = &args[pos + 2];
            let data = fs::read(pkg_path).expect("Failed to read package");
            let fname = std::path::Path::new(pkg_path)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("package.tar.zst");
            match push_package_to_deck_lan(addr, fname, &data) {
                Ok(code) => println!("Pushed {} to {} (HTTP {})", fname, addr, code),
                Err(e) => {
                    eprintln!("LAN push failed: {}", e);
                    std::process::exit(1);
                }
            }
            return;
        }
    }

    println!(
        "RecompForge v2.0 Headless Builder ready (target={} -mcpu={}, mDNS={}).",
        TARGET_TRIPLE, TARGET_CPU, MDNS_SERVICE_TYPE
    );
    println!("Note: Headless build & LAN stream only; PC game execution is strictly disabled.");
    let _ = plan_chunk_count(2000);
}
