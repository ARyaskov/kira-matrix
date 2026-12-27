//! Optional reproducibility records. Hash only inputs to the requested operation.
use super::*;
use serde_json::{Value as Json, json};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs};

fn digest(path: &Path, files: &mut BTreeMap<String, String>) -> CliResult {
    if path.is_symlink() {
        return Err("provenance requires regular files or directories".into());
    }
    if path.is_dir() {
        for entry in fs::read_dir(path)? {
            digest(&entry?.path(), files)?;
        }
    } else if path.is_file() {
        let mut hash = Sha256::new();
        use std::io::Read;
        let mut input = File::open(path)?;
        let mut block = [0; 65536];
        loop {
            let n = input.read(&mut block)?;
            if n == 0 {
                break;
            }
            hash.update(&block[..n]);
        }
        let mut hex = String::with_capacity(64);
        for byte in hash.finalize() {
            use std::fmt::Write as _;
            write!(&mut hex, "{byte:02x}")?;
        }
        files.insert(
            path.to_str().ok_or("non-UTF-8 provenance path")?.to_owned(),
            hex,
        );
    } else {
        return Err("cannot checksum a stream or special file".into());
    }
    Ok(())
}

pub(super) fn capture(cli: &Cli, path: &Path) -> Result<Json, Box<dyn Error>> {
    let input = cli.command.input();
    let destination = location(path)?;
    if path.try_exists()?
        || (input.input.is_dir() && destination.starts_with(input.input.canonicalize()?))
        || cli
            .command
            .output()
            .is_some_and(|o| location(&o.output).is_ok_and(|p| p == destination))
    {
        return Err("choose a new provenance path separate from the output".into());
    }
    let mut files = BTreeMap::new();
    digest(&input.input, &mut files)?;
    for ids in [&input.feature_ids, &input.observation_ids]
        .into_iter()
        .flatten()
    {
        digest(ids, &mut files)?;
    }
    match &cli.command {
        Command::Project(p) => digest(&p.model, &mut files)?,
        Command::FitPca { fit } | Command::FitLsi { fit, .. }
            if location(&fit.model)? == destination =>
        {
            return Err("model and provenance paths must differ".into());
        }
        Command::Add(b) | Command::Subtract(b) | Command::Multiply(b) => {
            for path in [&b.right_row_ids, &b.right_column_ids]
                .into_iter()
                .flatten()
            {
                digest(path, &mut files)?;
            }
        }
        Command::Spgemm(b) => {
            if let Some(path) = &b.right_row_ids {
                digest(path, &mut files)?;
            }
        }
        _ => {}
    }
    match &cli.command {
        Command::Pseudobulk {
            metadata, cell_ids, ..
        } => {
            digest(metadata, &mut files)?;
            if let Some(ids) = cell_ids {
                digest(ids, &mut files)?;
            }
        }
        Command::Tfidf { idf: Some(idf), .. } | Command::Lsi { idf: Some(idf), .. } => {
            digest(idf, &mut files)?
        }
        Command::Aggregate { groups, .. } => digest(groups, &mut files)?,
        Command::Vstack(s) | Command::Hstack(s) => digest(&s.right, &mut files)?,
        Command::Add(s) | Command::Subtract(s) | Command::Multiply(s) => {
            digest(&s.right, &mut files)?
        }
        Command::Matvec { vector, .. }
        | Command::Spmm { right: vector, .. }
        | Command::Spgemm(BinaryProduct { right: vector, .. }) => digest(vector, &mut files)?,
        _ => {}
    }
    let mut record = json!({"schema":1,"version":env!("CARGO_PKG_VERSION"),"arguments":std::env::args_os().skip(1).map(|s|s.into_string().map_err(|_|"non-UTF-8 argument")).collect::<Result<Vec<_>,_>>()?,"sha256":files,"source_layer":input.layer,"threads":cli.threads.get()});
    record["build"] = build_identity();
    if let Command::FitPca {
        fit: FitProjection {
            decomposition: d, ..
        },
    }
    | Command::FitLsi {
        fit: FitProjection {
            decomposition: d, ..
        },
        ..
    }
    | Command::Pca(d)
    | Command::Svd(d)
    | Command::Lsi {
        decomposition: d, ..
    } = &cli.command
    {
        record["decomposition"] = json!({"seed":d.seed,"rank":d.rank,"oversampling":d.oversampling,"power_iterations":d.power_iterations,"tolerance":d.tolerance,"projected_iterations":d.projected_iterations,"max_power_iterations":d.max_power_iterations.unwrap_or(d.power_iterations.max(32)), "allow_unconverged":d.allow_unconverged});
    }
    if let Command::FitLsi { scale, profile, .. }
    | Command::Lsi { scale, profile, .. }
    | Command::Tfidf { scale, profile, .. } = &cli.command
    {
        record["weighting"] =
            json!({"scale":scale,"profile":format!("{:?}",operators::weighting(*profile))});
    }
    if let Command::Tfidf {
        idf: Some(path), ..
    }
    | Command::Lsi {
        idf: Some(path), ..
    } = &cli.command
    {
        record["weighting"]["external_idf"] = json!({"path":path,"positional":input.positional});
    }
    Ok(record)
}

fn location(path: &Path) -> io::Result<std::path::PathBuf> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    Ok(parent
        .canonicalize()?
        .join(path.file_name().ok_or(io::ErrorKind::InvalidInput)?))
}

pub(super) fn publish(path: &Path, record: &Json) -> CliResult {
    let target = location(path)?;
    let mut file =
        tempfile::NamedTempFile::new_in(target.parent().ok_or("missing provenance parent")?)?;
    {
        let mut writer = BufWriter::new(file.as_file_mut());
        serde_json::to_writer_pretty(&mut writer, record)?;
        writeln!(writer)?;
        writer.flush()?;
    }
    file.as_file().sync_all()?;
    file.persist_noclobber(target)?;
    Ok(())
}

fn build_identity() -> Json {
    let lock = include_str!("../../Cargo.lock");
    let mut dependencies = BTreeMap::<_, Vec<_>>::new();
    for package in lock.split("[[package]]").skip(1) {
        let field = |name: &str| {
            package
                .lines()
                .find_map(|l| l.strip_prefix(name))
                .map(|s| s.trim_matches('"'))
        };
        if let (Some(name), Some(version)) = (field("name = "), field("version = ")) {
            dependencies.entry(name).or_default().push(version);
        }
    }
    json!({"revision":option_env!("KIRA_MATRIX_REVISION"),"dirty":option_env!("KIRA_MATRIX_DIRTY").map(|v|v=="true"),"lock_sha256":hex(lock.as_bytes()),"locked_dependencies":dependencies})
}

fn hex(data: &[u8]) -> String {
    Sha256::digest(data)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}
fn ordered(ids: &[String]) -> String {
    let mut sha = Sha256::new();
    for id in ids {
        sha.update((id.len() as u64).to_le_bytes());
        sha.update(id.as_bytes());
    }
    sha.finalize().iter().map(|b| format!("{b:02x}")).collect()
}
pub(super) fn source_hash(path: &Path) -> Result<String, Box<dyn Error>> {
    let mut files = BTreeMap::new();
    digest(path, &mut files)?;
    Ok(files
        .into_values()
        .next()
        .ok_or("expected a regular input")?)
}

pub(super) fn complete(cli: &Cli, record: &mut Json) -> CliResult {
    let input = cli.command.input();
    record["precision_losses"] = json!(input.precision_losses.get());
    record["backed_workers"] = json!(input.backed_workers.get());
    record["axes"] = json!({"features_sha256":input.resolved_features.get().map(|ids|ordered(ids)),"observations_sha256":input.resolved_observations.get().map(|ids|ordered(ids))});
    if let Some(paths) = input.import_paths.get() {
        let mut labels = BTreeMap::new();
        for p in paths {
            if record["sha256"]
                .get(p.to_str().ok_or("non-UTF-8 label path")?)
                .is_none()
            {
                digest(p, &mut labels)?;
            }
        }
        for (p, sha) in labels {
            record["sha256"][p] = json!(sha);
        }
        record["reader_files"] = json!(paths);
    }
    if let Command::FitPca {
        fit: FitProjection {
            decomposition: d, ..
        },
    }
    | Command::FitLsi {
        fit: FitProjection {
            decomposition: d, ..
        },
        ..
    }
    | Command::Pca(d)
    | Command::Svd(d)
    | Command::Lsi {
        decomposition: d, ..
    } = &cli.command
        && let Some(x) = d.diagnostics.get()
    {
        record["decomposition"]["actual"] = json!({"converged":x.converged,"power_iterations":x.power_iterations,"managed_bytes":x.managed_bytes,"max_relative_residual":x.max_relative_residual,"orthogonality_error":x.orthogonality_error,"residual_tolerance_met":x.residual_tolerance_met,"orthogonality_tolerance_met":x.orthogonality_tolerance_met});
    }
    let output = match &cli.command {
        Command::FitPca { fit } | Command::FitLsi { fit, .. } => Some(&fit.model),
        _ => cli.command.output().map(|o| &o.output),
    };
    if let Some(path) = output {
        let mut files = BTreeMap::new();
        digest(path, &mut files)?;
        record["output_sha256"] = json!(files);
    }
    Ok(())
}

#[cfg(feature = "kira")]
pub(super) fn bundle_record(cli: &Cli, stage: &Path, record: &mut Json) -> CliResult {
    let input = cli.command.input();
    record["build"] = build_identity();
    record["features_sha256"] = json!(input.resolved_features.get().map(|ids| ordered(ids)));
    record["observations_sha256"] =
        json!(input.resolved_observations.get().map(|ids| ordered(ids)));
    let mut inputs = BTreeMap::new();
    if let Some(paths) = input.import_paths.get() {
        for path in paths {
            digest(path, &mut inputs)?;
        }
    } else {
        if input.input.is_dir()
            && stage
                .canonicalize()?
                .starts_with(input.input.canonicalize()?)
        {
            return Err("place the bundle outside the source dataset".into());
        }
        digest(&input.input, &mut inputs)?;
    }
    if let Command::Pseudobulk {
        cell_ids, metadata, ..
    } = &cli.command
    {
        for path in [
            cell_ids.as_ref(),
            input.feature_ids.as_ref(),
            Some(metadata),
        ]
        .into_iter()
        .flatten()
        {
            digest(path, &mut inputs)?;
        }
    }
    let mut files = BTreeMap::new();
    for item in fs::read_dir(stage)? {
        let path = item?.path();
        files.insert(
            path.file_name().unwrap().to_string_lossy().to_string(),
            source_hash(&path)?,
        );
    }
    record["sha256"] = json!(inputs);
    record["output_sha256"] = json!(files);
    Ok(())
}
