use std::process::Command;

#[test]
fn help_builds_the_full_command_tree_on_a_small_main_stack() {
    let binary = env!("CARGO_BIN_EXE_kira-matrix");
    // Match the default MSVC main stack on Unix as well.
    #[cfg(unix)]
    let output = Command::new("sh")
        .args(["-c", "ulimit -s 1024 && exec \"$0\" --help", binary])
        .output()
        .unwrap();
    #[cfg(not(unix))]
    let output = Command::new(binary).arg("--help").output().unwrap();
    assert!(
        output.status.success(),
        "{}: {}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    let help = String::from_utf8(output.stdout).unwrap();
    assert!(help.contains("crossprod"));
    assert!(help.contains("inspect"));
}
