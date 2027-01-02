mod execution;
use std::{
    io::{self, BufWriter, Write},
    process::ExitCode,
};

fn parse_cli() -> io::Result<kira_matrix_cli::Cli> {
    let parse = || kira_matrix_cli::parse(env!("CARGO_PKG_VERSION"));
    if !cfg!(debug_assertions) {
        return Ok(parse());
    }

    // In unoptimized builds the nested clap builders for all subcommands
    // exceed the default 1 MiB Windows main stack, even for --help.
    let parser = std::thread::Builder::new()
        .name("cli-parser".into())
        .stack_size(4 * 1024 * 1024)
        .spawn(parse)?;
    Ok(parser
        .join()
        .unwrap_or_else(|panic| std::panic::resume_unwind(panic)))
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let cli = parse_cli()?;
    let mut stdout = BufWriter::new(io::stdout().lock());
    execution::run(cli, &mut stdout)?;
    Ok(stdout.flush()?)
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("kira-matrix: {error}");
            ExitCode::FAILURE
        }
    }
}
