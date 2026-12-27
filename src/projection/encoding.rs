use super::*;
use crate::capacity;

const MAGIC: &[u8; 8] = b"KIRAPRJ1";

pub(super) fn write(model: &ProjectionModel, mut output: impl Write) -> io::Result<()> {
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
    for id in &model.features {
        put_u64(&mut output, id.len() as u64)?;
        output.write_all(id.as_bytes())?;
    }
    put_values(&mut output, &model.singular_values)?;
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
    put_values(&mut output, &model.loadings)
}

pub(super) fn read(mut input: impl Read, max_bytes: u64) -> io::Result<ProjectionModel> {
    let mut bounded = (&mut input).take(max_bytes);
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
    let loadings = features
        .checked_mul(rank)
        .ok_or_else(|| invalid("projection dimensions overflow"))?;
    let preprocessing_values = if profile.is_some() {
        features.checked_add(1)
    } else {
        features.checked_mul(2)
    };
    let numeric_bytes = preprocessing_values
        .and_then(|values| values.checked_add(rank))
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
        let length = get_u64(&mut labels_reader)?;
        if length == 0 || length > labels_reader.limit() {
            return Err(invalid("projection feature ID exceeds input byte limit"));
        }
        let mut bytes = filled(to_usize(length)?, 0).map_err(invalid)?;
        labels_reader.read_exact(&mut bytes)?;
        labels.push(String::from_utf8(bytes).map_err(invalid)?);
    }
    validate_features(&labels, features).map_err(invalid)?;
    let singular_values = get_values(&mut bounded, to_usize(rank)?)?;
    if singular_values.iter().any(|value| *value < 0.0)
        || singular_values.windows(2).any(|pair| pair[0] < pair[1])
    {
        return Err(invalid("expected descending nonnegative singular values"));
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
    if input.read(&mut [0])? != 0 {
        return Err(invalid("trailing bytes after projection model"));
    }
    Ok(ProjectionModel {
        features: labels,
        preprocessing,
        singular_values,
        loadings,
    })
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
