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

pub(super) struct OutputDigest<W>(W, Sha256);
impl<W: Write> OutputDigest<W> {
    pub fn new(writer: W) -> Self {
        Self(writer, Sha256::new())
    }
    pub fn finish(self) -> String {
        self.1
            .finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    }
}
impl<W: Write> Write for OutputDigest<W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let n = self.0.write(bytes)?;
        self.1.update(&bytes[..n]);
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.0.flush()
    }
}

#[cfg(feature = "kira")]
pub(super) fn capture_import(input: &Input) -> CliResult {
    let mut files = BTreeMap::new();
    for path in input.import_paths.get().ok_or("missing reader paths")? {
        digest(path, &mut files)?;
    }
    input
        .import_digests
        .set(files)
        .map_err(|_| "reader paths already hashed")?;
    Ok(())
}

fn digest_matrix(path: &Path, files: &mut BTreeMap<String, String>) -> CliResult {
    if path.extension().is_some_and(|ext| ext == "mtxbundle")
        || (path.file_name().is_some_and(|name| name == "matrix.mtx")
            && path.parent().is_some_and(|p| p.join("join.tsv").exists()))
    {
        let root = if path.is_dir() {
            path
        } else {
            path.parent().ok_or("missing bundle root")?
        };
        for file in [
            "matrix.mtx",
            "obs.tsv",
            "var.tsv",
            "join.tsv",
            "coverage.tsv",
        ] {
            digest(&root.join(file), files)?;
        }
        return Ok(());
    }
    digest(path, files)
}

pub(super) fn capture(
    cli: &Cli,
    plan: &ExecutionPlan,
    path: &Path,
) -> Result<Json, Box<dyn Error>> {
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
    // The typed reader resolves prefixes, compression, and shared sidecars.
    if !matches!(
        plan.source.format,
        InputFormat::ScioF32 | InputFormat::ScioF64 | InputFormat::ScioU64
    ) {
        digest_matrix(&input.input, &mut files)?;
    }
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
            digest_matrix(&s.right, &mut files)?
        }
        Command::Matvec { vector, .. }
        | Command::Spmm { right: vector, .. }
        | Command::Spgemm(BinaryProduct { right: vector, .. }) => {
            digest_matrix(vector, &mut files)?
        }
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
    let mut sources = BTreeMap::<_, Vec<_>>::new();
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
            let source = field("source = ");
            let revision = if source.is_none()
                && (name == "kira-matrix" || name.starts_with("kira-matrix-"))
            {
                option_env!("KIRA_MATRIX_REVISION")
            } else {
                None
            };
            sources
                .entry(name)
                .or_default()
                .push(json!({"version":version,"source":source,
                "checksum":field("checksum = "),"workspace_revision":revision}));
        }
    }
    json!({"revision":option_env!("KIRA_MATRIX_REVISION"),"dirty":option_env!("KIRA_MATRIX_DIRTY").map(|v|v=="true"),"lock_sha256":hex(lock.as_bytes()),"locked_dependencies":dependencies,
        "locked_sources":sources,"target":env!("KIRA_BUILD_TARGET"),"compiler":env!("KIRA_BUILD_RUSTC"),
        "features":env!("KIRA_BUILD_FEATURES").split(',').filter(|s| !s.is_empty()).collect::<Vec<_>>() })
}

fn hex(data: &[u8]) -> String {
    Sha256::digest(data)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}
pub(super) fn ordered(ids: &[String]) -> String {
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

fn observation_hash(input: &Input) -> Option<String> {
    input
        .group_axis_hash
        .get()
        .cloned()
        .or_else(|| input.resolved_observations.get().map(|ids| ordered(ids)))
}

fn result_axes(cli: &Cli, plan: &ExecutionPlan, path: &Path) -> Result<Json, Box<dyn Error>> {
    let input = cli.command.input();
    if let Some(samples) = input.sample_axis_hash.get() {
        return Ok(
            json!({"features_sha256":input.resolved_features.get().map(|ids|ordered(ids)), "observations_sha256":samples}),
        );
    }
    #[cfg(any(feature = "hdf5", feature = "zarr"))]
    if let Some((features, observations)) = annotated::output_axes(path, cli.max_segments)? {
        return Ok(
            json!({"features_sha256":ordered(&features),"observations_sha256":ordered(&observations)}),
        );
    }
    if path.extension().is_some_and(|ext| ext == "mtxbundle")
        && let Some(bundle) = super::market_bundle::MarketBundle::discover(path, cli.max_segments)?
    {
        return Ok(
            json!({"features_sha256":ordered(&bundle.var),"observations_sha256":ordered(&bundle.obs)}),
        );
    }
    // Matrix-only exports have no physical labels. Preserve their logical axes
    // only when the operation defines a mapping to input identifiers.
    let hash = |axis: Option<&Vec<String>>, row: bool| -> Option<String> {
        let ids = axis?;
        match &cli.command {
            Command::Select { rows, cols, .. } => {
                let selection = if row { rows } else { cols };
                let labels = selection
                    .iter()
                    .map(|&i| ids.get(i as usize).cloned())
                    .collect::<Option<Vec<_>>>()?;
                Some(ordered(&labels))
            }
            Command::Slice { rows, cols, .. } => {
                let range = if row { rows } else { cols };
                if let Some(range) = range {
                    Some(ordered(ids.get(range.start as usize..range.end as usize)?))
                } else {
                    Some(ordered(ids))
                }
            }
            Command::Vstack(_)
            | Command::Hstack(_)
            | Command::Spgemm(_)
            | Command::Aggregate { .. }
            | Command::Pseudobulk { .. } => None,
            _ => Some(ordered(ids)),
        }
    };
    let rows = matches!(plan.axes.observations, Direction::Rows);
    Ok(
        json!({"features_sha256":hash(input.resolved_features.get(), !rows), "observations_sha256":hash(input.resolved_observations.get(), rows)}),
    )
}

pub(super) fn complete(cli: &Cli, plan: &ExecutionPlan, record: &mut Json) -> CliResult {
    let input = cli.command.input();
    record["precision_losses"] = json!(input.precision_losses.get());
    record["backed_workers"] = json!(input.backed_workers.get());
    record["axes"] = json!({"features_sha256":input.resolved_features.get().map(|ids|ordered(ids)),"observations_sha256":observation_hash(input),"positional":input.positional});
    if let Some(paths) = input.import_paths.get() {
        for (p, sha) in input
            .import_digests
            .get()
            .ok_or("missing reader checksums")?
        {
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
        record["output_axes"] = result_axes(cli, plan, path)?;
    }
    record["status"] = json!("complete");
    Ok(())
}

#[cfg(feature = "kira")]
pub(super) fn bundle_record(cli: &Cli, stage: &Path, record: &mut Json) -> CliResult {
    let input = cli.command.input();
    record["build"] = build_identity();
    record["features_sha256"] = json!(input.resolved_features.get().map(|ids| ordered(ids)));
    record["observations_sha256"] = json!(observation_hash(input));
    record["output_axes"] = json!({"features_sha256":record["features_sha256"], "observations_sha256":input.sample_axis_hash.get()});
    record["status"] = json!("complete");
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
        digest_matrix(&input.input, &mut inputs)?;
    }
    if let Command::Pseudobulk {
        cell_ids, metadata, ..
    } = &cli.command
    {
        for path in [
            cell_ids.as_ref(),
            input.feature_ids.as_ref(),
            input.observation_ids.as_ref(),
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
