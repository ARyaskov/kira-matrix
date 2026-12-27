use std::process::Command;
fn main() {
    let mut features: Vec<_> = std::env::vars_os()
        .filter_map(|(name, _)| {
            name.to_str()?
                .strip_prefix("CARGO_FEATURE_")
                .map(str::to_ascii_lowercase)
        })
        .collect();
    features.sort();
    println!("cargo:rustc-env=KIRA_BUILD_FEATURES={}", features.join(","));
    println!(
        "cargo:rustc-env=KIRA_BUILD_TARGET={}",
        std::env::var("TARGET").unwrap()
    );
    let version = Command::new(std::env::var_os("RUSTC").unwrap())
        .arg("--version")
        .output()
        .expect("read compiler identity");
    assert!(version.status.success());
    println!(
        "cargo:rustc-env=KIRA_BUILD_RUSTC={}",
        String::from_utf8(version.stdout).unwrap().trim()
    );
    println!("cargo:rerun-if-changed=Cargo.lock");
    println!("cargo:rerun-if-changed=.git/HEAD");
    for dir in ["src", "crates", "Cargo.toml"] {
        println!("cargo:rerun-if-changed={dir}");
    }
    let git = |args: &[&str]| {
        Command::new("git")
            .args(args)
            .output()
            .ok()
            .filter(|v| v.status.success())
            .and_then(|v| String::from_utf8(v.stdout).ok())
            .map(|s| s.trim().to_owned())
    };
    if let Some(branch) = git(&["symbolic-ref", "-q", "HEAD"]) {
        println!("cargo:rerun-if-changed=.git/{branch}");
    }
    if let Some(revision) = git(&["rev-parse", "HEAD"]) {
        println!("cargo:rustc-env=KIRA_MATRIX_REVISION={revision}");
        let dirty = git(&[
            "status",
            "--porcelain",
            "--",
            "src",
            "crates",
            "Cargo.lock",
            "Cargo.toml",
            "build.rs",
        ])
        .is_none_or(|s| !s.is_empty());
        println!("cargo:rustc-env=KIRA_MATRIX_DIRTY={dirty}");
    }
}
