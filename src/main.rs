mod execution;
use std::{
    io::{self, BufWriter, Write},
    process::ExitCode,
};

fn main() -> ExitCode {
    let cli = kira_matrix_cli::parse(env!("CARGO_PKG_VERSION"));
    let mut stdout = BufWriter::new(io::stdout().lock());
    match execution::run(&cli, &mut stdout).and_then(|()| Ok(stdout.flush()?)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("kira-matrix: {error}");
            ExitCode::FAILURE
        }
    }
}
