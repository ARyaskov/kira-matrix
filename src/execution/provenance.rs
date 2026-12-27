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
    #[cfg(feature = "kira")]
    if input.input.is_file() && mex_bundle(&input.input) {
        let dataset = kira_matrix::integration::kira_scio::discover(&input.input)?;
        for file in [dataset.features, dataset.genes, dataset.barcodes]
            .into_iter()
            .flatten()
        {
            digest(&file, &mut files)?;
        }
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
    if let Command::Pca(d)
    | Command::Svd(d)
    | Command::Lsi {
        decomposition: d, ..
    } = &cli.command
    {
        record["decomposition"] = json!({"seed":d.seed,"rank":d.rank,"oversampling":d.oversampling,"power_iterations":d.power_iterations,"tolerance":d.tolerance,"projected_iterations":d.projected_iterations});
    }
    if let Command::Lsi { scale, profile, .. } | Command::Tfidf { scale, profile, .. } =
        &cli.command
    {
        record["weighting"] =
            json!({"scale":scale,"profile":format!("{:?}",operators::weighting(*profile))});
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
