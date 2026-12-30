use sha2::{Digest, Sha256};

use super::*;
use crate::capacity;

const MAGIC: &[u8; 8] = b"KIRAPRJ3";
const CHECKSUM_BYTES: u64 = 32;

struct WithChecksum<T> {
    inner: T,
    checksum: Sha256,
}

impl<T> WithChecksum<T> {
    fn new(inner: T) -> Self {
        Self {
            inner,
            checksum: Sha256::new(),
        }
    }
}

impl<T: Read> Read for WithChecksum<T> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let bytes = self.inner.read(buffer)?;
        self.checksum.update(&buffer[..bytes]);
        Ok(bytes)
    }
}

impl<T: Write> Write for WithChecksum<T> {
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        let bytes = self.inner.write(buffer)?;
        self.checksum.update(&buffer[..bytes]);
        Ok(bytes)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

pub(super) fn write(model: &ProjectionModel, output: impl Write) -> io::Result<()> {
    let mut output = WithChecksum::new(output);
    output.write_all(MAGIC)?;
    let kind = match &model.preprocessing {
        ProjectionPreprocessing::Pca(_) => 0,
        ProjectionPreprocessing::Lsi(model) => match model.profile() {
            TfidfProfile::KiraNative => 1,
            TfidfProfile::Signac1 => 2,
            TfidfProfile::Signac2 => 3,
            TfidfProfile::Signac3 => 4,
            TfidfProfile::Signac4 => 5,
        },
    };
    output.write_all(&[kind])?;
    put_u64(&mut output, model.features.len() as u64)?;
    put_u64(&mut output, model.singular_values.len() as u64)?;
    put_context(&mut output, &model.context)?;
    output.write_all(&model.feature_axis_sha256())?;
    let training = &model.training;
    let options = training.options;
    for number in [
        options.oversampling as u64,
        options.power_iterations as u64,
        options.max_power_iterations.unwrap_or(0) as u64,
        options.projected_iterations as u64,
        options.seed,
        options.memory_bytes as u64,
        training.observations,
        training.power_iterations as u64,
        training.managed_bytes as u64,
    ] {
        put_u64(&mut output, number)?;
    }
    output.write_all(&[
        u8::from(options.allow_unconverged),
        u8::from(options.max_power_iterations.is_some()),
    ])?;
    put_values(
        &mut output,
        &[
            options.tolerance,
            training.left_orthogonality_error,
            training.right_orthogonality_error,
        ],
    )?;
    for id in &model.features {
        put_text(&mut output, id)?;
    }
    put_values(&mut output, &model.singular_values)?;
    put_values(&mut output, &training.residual_norms)?;
    put_values(&mut output, &training.relative_residuals)?;
    match &model.preprocessing {
        ProjectionPreprocessing::Pca(centers) => {
            for center in centers {
                put_values(&mut output, &[center.origin, center.offset])?;
            }
        }
        ProjectionPreprocessing::Lsi(model) => {
            put_values(&mut output, &[model.scale()])?;
            put_values(&mut output, model.idf())?;
        }
    }
    put_values(&mut output, &model.loadings)?;
    output.inner.write_all(&output.checksum.finalize())
}

pub(super) fn read(mut input: impl Read, max_bytes: u64) -> io::Result<ProjectionModel> {
    let payload_limit = max_bytes
        .checked_sub(CHECKSUM_BYTES)
        .ok_or_else(|| invalid("projection exceeds input byte limit"))?;
    let mut bounded = WithChecksum::new(&mut input).take(payload_limit);
    let mut header = [0; 8];
    bounded.read_exact(&mut header)?;
    if &header != MAGIC {
        return Err(invalid("unknown projection format or version"));
    }
    let mut kind = [0];
    bounded.read_exact(&mut kind)?;
    let profile = match kind[0] {
        0 => None,
        1 => Some(TfidfProfile::KiraNative),
        2 => Some(TfidfProfile::Signac1),
        3 => Some(TfidfProfile::Signac2),
        4 => Some(TfidfProfile::Signac3),
        5 => Some(TfidfProfile::Signac4),
        _ => return Err(invalid("unknown projection preprocessing profile")),
    };
    let features = get_u64(&mut bounded)?;
    let rank = get_u64(&mut bounded)?;
    if rank == 0 || rank > features {
        return Err(invalid("projection rank must fit the feature count"));
    }
    let context = get_context(&mut bounded)?;
    let mut axis_sha256 = [0; 32];
    bounded.read_exact(&mut axis_sha256)?;
    if profile.is_some()
        && !matches!(
            context.input_state,
            MatrixState::Counts | MatrixState::FractionalCounts
        )
    {
        return Err(invalid("LSI projection input state must represent counts"));
    }
    let oversampling = to_usize(get_u64(&mut bounded)?)?;
    let initial_iterations = to_usize(get_u64(&mut bounded)?)?;
    let max_power_iterations = get_u64(&mut bounded)?;
    let projected_iterations = to_usize(get_u64(&mut bounded)?)?;
    let seed = get_u64(&mut bounded)?;
    let memory_bytes = to_usize(get_u64(&mut bounded)?)?;
    let observations = get_u64(&mut bounded)?;
    let power_iterations = to_usize(get_u64(&mut bounded)?)?;
    let managed_bytes = to_usize(get_u64(&mut bounded)?)?;
    let mut flags = [0; 2];
    bounded.read_exact(&mut flags)?;
    let max_power_iterations = match flags[1] {
        0 if max_power_iterations == 0 => None,
        1 => Some(to_usize(max_power_iterations)?),
        _ => return Err(invalid("invalid projection iteration limit encoding")),
    };
    let tolerance = get_f64(&mut bounded)?;
    let left_orthogonality_error = get_f64(&mut bounded)?;
    let right_orthogonality_error = get_f64(&mut bounded)?;
    if observations < rank
        || (profile.is_none() && observations < 2)
        || projected_iterations == 0
        || power_iterations < initial_iterations
        || power_iterations > max_power_iterations.unwrap_or(initial_iterations.max(32))
        || managed_bytes > memory_bytes
        || flags[0] > 1
        || tolerance <= 0.0
        || left_orthogonality_error < 0.0
        || right_orthogonality_error < 0.0
    {
        return Err(invalid(
            "invalid projection training parameters or diagnostics",
        ));
    }
    let rank_usize = to_usize(rank)?;
    let options = SvdOptions {
        rank: rank_usize,
        oversampling,
        power_iterations: initial_iterations,
        max_power_iterations,
        allow_unconverged: flags[0] == 1,
        projected_iterations,
        seed,
        tolerance,
        memory_bytes,
    };
    let loadings = features
        .checked_mul(rank)
        .ok_or_else(|| invalid("projection dimensions overflow"))?;
    let preprocessing_values = if profile.is_some() {
        features.checked_add(1)
    } else {
        features.checked_mul(2)
    };
    let numeric_bytes = preprocessing_values
        .and_then(|values| values.checked_add(rank.checked_mul(3)?))
        .and_then(|values| values.checked_add(loadings))
        .and_then(|values| values.checked_mul(8))
        .ok_or_else(|| invalid("projection model size overflow"))?;
    let label_bytes = bounded
        .limit()
        .checked_sub(numeric_bytes)
        .ok_or_else(|| invalid("projection exceeds input byte limit"))?;
    let mut labels_reader = (&mut bounded).take(label_bytes);
    if features > label_bytes / 9 {
        return Err(invalid("projection labels exceed input byte limit"));
    }
    let features_usize = to_usize(features)?;
    let mut labels = capacity(features_usize).map_err(invalid)?;
    for _ in 0..features {
        labels.push(get_text(&mut labels_reader)?);
    }
    validate_features(&labels, features).map_err(invalid)?;
    if feature_axis_sha256(&labels) != axis_sha256 {
        return Err(invalid("projection feature axis checksum mismatch"));
    }
    let singular_values = get_values(&mut bounded, rank_usize)?;
    if singular_values.iter().any(|value| *value < 0.0)
        || singular_values.windows(2).any(|pair| pair[0] < pair[1])
    {
        return Err(invalid("expected descending nonnegative singular values"));
    }
    let residual_norms = get_values(&mut bounded, rank_usize)?;
    let relative_residuals = get_values(&mut bounded, rank_usize)?;
    if residual_norms
        .iter()
        .chain(&relative_residuals)
        .any(|value| *value < 0.0)
    {
        return Err(invalid("invalid projection residual"));
    }
    let preprocessing = if let Some(profile) = profile {
        let scale = get_f64(&mut bounded)?;
        let idf = get_values(&mut bounded, features_usize)?;
        ProjectionPreprocessing::Lsi(
            TfidfModel::from_positional_idf(idf, scale, profile).map_err(invalid)?,
        )
    } else {
        let mut centers = capacity(features_usize).map_err(invalid)?;
        for _ in 0..features {
            let center = FeatureCenter {
                origin: get_f64(&mut bounded)?,
                offset: get_f64(&mut bounded)?,
            };
            if !center.mean().is_finite() {
                return Err(invalid("nonfinite projection feature mean"));
            }
            centers.push(center);
        }
        ProjectionPreprocessing::Pca(centers)
    };
    let loadings = get_values(&mut bounded, to_usize(loadings)?)?;
    let expected = bounded.into_inner().checksum.finalize();
    let mut checksum = [0; CHECKSUM_BYTES as usize];
    input.read_exact(&mut checksum)?;
    if expected.as_slice() != checksum {
        return Err(invalid("projection checksum mismatch"));
    }
    if input.read(&mut [0])? != 0 {
        return Err(invalid("trailing bytes after projection model"));
    }
    let gram_error = crate::decomposition::orthogonality_error(&loadings, rank_usize);
    if !gram_error.is_finite() || gram_error > (1e-8 * (rank as f64).sqrt()).min(1e-3) {
        return Err(invalid("projection loadings are not orthonormal"));
    }
    Ok(ProjectionModel {
        features: labels,
        context,
        training: ProjectionTraining {
            options,
            observations,
            power_iterations,
            managed_bytes,
            residual_norms,
            relative_residuals,
            left_orthogonality_error,
            right_orthogonality_error,
        },
        preprocessing,
        singular_values,
        loadings,
    })
}

fn put_context(output: &mut impl Write, context: &ProjectionContext) -> io::Result<()> {
    let state = match context.input_state {
        MatrixState::Counts => 0,
        MatrixState::FractionalCounts => 1,
        MatrixState::Normalized => 2,
        MatrixState::LogTransformed => 3,
        MatrixState::Standardized => 4,
        MatrixState::Binary => 5,
        MatrixState::General => 6,
    };
    use MeasurementUnit as Unit;
    use ProjectionInputTransform as Transform;
    let unit = match context.source_unit {
        Unit::Unknown => 0,
        Unit::Umi => 1,
        Unit::Read => 2,
        Unit::Fragment => 6,
        Unit::Alignment => 7,
        Unit::Molecule => 3,
        Unit::WeightedCount => 4,
        Unit::Indicator => 5,
    };
    output.write_all(&[
        state,
        unit,
        u8::from(context.reference_assembly.is_some()),
        context.upstream.len() as u8,
    ])?;
    put_text(output, &context.annotation_release)?;
    put_text(output, &context.feature_type)?;
    if let Some(assembly) = &context.reference_assembly {
        put_text(output, assembly)?;
    }
    for transform in &context.upstream {
        match transform {
            Transform::NormalizeTotal { target_sum } => {
                output.write_all(&[0])?;
                put_values(output, &[*target_sum])?;
            }
            Transform::Log { base, pseudocount } => {
                output.write_all(&[1])?;
                put_values(output, &[*base, *pseudocount])?;
            }
            Transform::Standardize { parameters_sha256 } => {
                output.write_all(&[2])?;
                output.write_all(parameters_sha256)?;
            }
        }
    }
    Ok(())
}

fn get_context(input: &mut io::Take<impl Read>) -> io::Result<ProjectionContext> {
    let mut state = [0; 4];
    input.read_exact(&mut state)?;
    let input_state = match state[0] {
        0 => MatrixState::Counts,
        1 => MatrixState::FractionalCounts,
        2 => MatrixState::Normalized,
        3 => MatrixState::LogTransformed,
        4 => MatrixState::Standardized,
        5 => MatrixState::Binary,
        6 => MatrixState::General,
        _ => return Err(invalid("unknown projection input state")),
    };
    use MeasurementUnit as Unit;
    use ProjectionInputTransform as Transform;
    let source_unit = match state[1] {
        0 => Unit::Unknown,
        1 => Unit::Umi,
        2 => Unit::Read,
        6 => Unit::Fragment,
        7 => Unit::Alignment,
        3 => Unit::Molecule,
        4 => Unit::WeightedCount,
        5 => Unit::Indicator,
        _ => return Err(invalid("unknown projection source unit")),
    };
    let annotation_release = get_text(input)?;
    let feature_type = get_text(input)?;
    let reference_assembly = match state[2] {
        0 => None,
        1 => Some(get_text(input)?),
        _ => return Err(invalid("invalid projection assembly encoding")),
    };
    if state[3] > 3 {
        return Err(invalid("too many projection preprocessing steps"));
    }
    let mut upstream = capacity(usize::from(state[3])).map_err(invalid)?;
    for _ in 0..state[3] {
        let mut step = [0];
        input.read_exact(&mut step)?;
        upstream.push(match step[0] {
            0 => Transform::NormalizeTotal {
                target_sum: get_f64(input)?,
            },
            1 => Transform::Log {
                base: get_f64(input)?,
                pseudocount: get_f64(input)?,
            },
            2 => {
                let mut parameters_sha256 = [0; 32];
                input.read_exact(&mut parameters_sha256)?;
                Transform::Standardize { parameters_sha256 }
            }
            _ => return Err(invalid("unknown projection preprocessing step")),
        });
    }
    let context = ProjectionContext {
        annotation_release,
        reference_assembly,
        feature_type,
        input_state,
        source_unit,
        upstream,
    };
    context.validate().map_err(invalid)?;
    Ok(context)
}

pub(super) fn feature_axis_sha256(features: &[String]) -> [u8; 32] {
    let mut hash = Sha256::new();
    for feature in features {
        hash.update((feature.len() as u64).to_le_bytes());
        hash.update(feature.as_bytes());
    }
    hash.finalize().into()
}

fn put_text(output: &mut impl Write, text: &str) -> io::Result<()> {
    put_u64(output, text.len() as u64)?;
    output.write_all(text.as_bytes())
}

fn get_text(input: &mut io::Take<impl Read>) -> io::Result<String> {
    let length = get_u64(input)?;
    if length == 0 || length > input.limit() {
        return Err(invalid("projection text exceeds input byte limit"));
    }
    let mut bytes = filled(to_usize(length)?, 0).map_err(invalid)?;
    input.read_exact(&mut bytes)?;
    String::from_utf8(bytes).map_err(invalid)
}

fn invalid(error: impl std::fmt::Display) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, error.to_string())
}

fn to_usize(value: u64) -> io::Result<usize> {
    usize::try_from(value).map_err(invalid)
}

fn get_u64(input: &mut impl Read) -> io::Result<u64> {
    let mut buffer = [0; 8];
    input.read_exact(&mut buffer)?;
    Ok(u64::from_le_bytes(buffer))
}

fn get_f64(input: &mut impl Read) -> io::Result<f64> {
    let value = f64::from_bits(get_u64(input)?);
    if !value.is_finite() {
        return Err(invalid("nonfinite projection model value"));
    }
    Ok(value)
}

fn get_values(input: &mut impl Read, count: usize) -> io::Result<Vec<f64>> {
    let mut values = capacity(count).map_err(invalid)?;
    for _ in 0..count {
        values.push(get_f64(input)?);
    }
    Ok(values)
}

fn put_u64(output: &mut impl Write, value: u64) -> io::Result<()> {
    output.write_all(&value.to_le_bytes())
}

fn put_values(output: &mut impl Write, values: &[f64]) -> io::Result<()> {
    for value in values {
        put_u64(output, value.to_bits())?;
    }
    Ok(())
}
