use std::io::{self, Read, Write};

use crate::{DType, Error, capacity};

use super::NpzError;

const MAGIC: &[u8; 6] = b"\x93NUMPY";
const MAX_HEADER: usize = 4096;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Kind {
    Number(DType),
    Bytes3,
    SignedByte,
    SignedShort,
}

pub(super) struct Header {
    pub kind: Kind,
    pub scalar: bool,
    pub length: usize,
    pub big_endian: bool,
}

impl Header {
    pub fn read(mut input: impl Read, total: u64, limit: usize) -> Result<Self, NpzError> {
        let mut prefix = [0; 8];
        input.read_exact(&mut prefix)?;
        if &prefix[..6] != MAGIC {
            return Err(NpzError::Invalid("expected an NPY member"));
        }
        let (length, prefix_length) = match (prefix[6], prefix[7]) {
            (1, 0) => {
                let mut bytes = [0; 2];
                input.read_exact(&mut bytes)?;
                (u16::from_le_bytes(bytes) as usize, 10)
            }
            (2 | 3, 0) => {
                let mut bytes = [0; 4];
                input.read_exact(&mut bytes)?;
                (u32::from_le_bytes(bytes) as usize, 12)
            }
            _ => return Err(NpzError::Invalid("unsupported NPY version")),
        };
        if length > MAX_HEADER {
            return Err(NpzError::Invalid("NPY header exceeds 4096 bytes"));
        }
        let mut header = [0_u8; MAX_HEADER];
        input.read_exact(&mut header[..length])?;
        let text = std::str::from_utf8(&header[..length])
            .map_err(|_| NpzError::Invalid("invalid NPY header text"))?;
        let header = parse_header(text)?;
        if header.length > limit {
            return Err(Error::LimitExceeded("NPY array entries").into());
        }
        let width = match header.kind {
            Kind::Number(dtype) => dtype_size(dtype),
            Kind::Bytes3 => 3,
            Kind::SignedByte => 1,
            Kind::SignedShort => 2,
        };
        let bytes = (header.length as u64)
            .checked_mul(width as u64)
            .and_then(|n| n.checked_add((prefix_length + length) as u64));
        if bytes != Some(total) {
            return Err(NpzError::Invalid(
                "NPY payload size does not match its header",
            ));
        }
        Ok(header)
    }
}

struct Lex<'a>(&'a str);

impl<'a> Lex<'a> {
    fn token(&mut self) -> Result<&'a str, NpzError> {
        self.0 = self.0.trim_start_matches(|c: char| c.is_ascii_whitespace());
        let Some(first) = self.0.as_bytes().first().copied() else {
            return Ok("");
        };
        let end = match first {
            b'{' | b'}' | b'(' | b')' | b',' | b':' => 1,
            b'\'' | b'"' => self.0.as_bytes()[1..]
                .iter()
                .position(|&byte| byte == first)
                .map(|end| end + 2)
                .ok_or(NpzError::Invalid("unterminated NPY string"))?,
            b'0'..=b'9' | b'A'..=b'Z' | b'a'..=b'z' => self
                .0
                .bytes()
                .take_while(|byte| byte.is_ascii_alphanumeric())
                .count(),
            _ => return Err(NpzError::Invalid("unsupported NPY header token")),
        };
        let (token, rest) = self.0.split_at(end);
        self.0 = rest;
        if first == b'\'' || first == b'"' {
            Ok(&token[1..token.len() - 1])
        } else {
            Ok(token)
        }
    }

    fn require(&mut self, expected: &str) -> Result<(), NpzError> {
        if self.token()? != expected {
            return Err(NpzError::Invalid("unexpected NPY header syntax"));
        }
        Ok(())
    }
}

fn parse_header(input: &str) -> Result<Header, NpzError> {
    let mut tokens = Lex(input);
    tokens.require("{")?;
    let mut descr = None;
    let mut order = None;
    let mut shape = None;
    loop {
        let key = tokens.token()?;
        if key == "}" {
            break;
        }
        tokens.require(":")?;
        match key {
            "descr" if descr.is_none() => descr = Some(tokens.token()?),
            "fortran_order" if order.is_none() => {
                order = Some(match tokens.token()? {
                    "False" => false,
                    "True" => true,
                    _ => return Err(NpzError::Invalid("invalid NPY array order")),
                });
            }
            "shape" if shape.is_none() => {
                tokens.require("(")?;
                let value = tokens.token()?;
                shape = Some(if value == ")" {
                    (true, 1)
                } else {
                    let length = value
                        .parse()
                        .map_err(|_| NpzError::Invalid("invalid NPY array length"))?;
                    tokens.require(",")?;
                    tokens.require(")")?;
                    (false, length)
                });
            }
            _ => return Err(NpzError::Invalid("unexpected or repeated NPY header field")),
        }
        match tokens.token()? {
            "}" => break,
            "," => (),
            _ => return Err(NpzError::Invalid("expected NPY field separator")),
        }
    }
    if !tokens.0.trim().is_empty() {
        return Err(NpzError::Invalid("unexpected text after NPY header"));
    }
    let (scalar, length) = shape.ok_or(NpzError::Invalid("missing NPY shape"))?;
    order.ok_or(NpzError::Invalid("missing NPY array order"))?;
    let descr = descr.ok_or(NpzError::Invalid("missing NPY dtype"))?;
    let (endian, code) = descr
        .split_at_checked(1)
        .ok_or(NpzError::Invalid("invalid NPY dtype"))?;
    let kind = match (endian, code) {
        ("|", "S3") => Kind::Bytes3,
        ("|", "b1") => Kind::Number(DType::Bool),
        ("|" | "<" | ">", "u1") => Kind::Number(DType::U8),
        ("<" | ">", "u2") => Kind::Number(DType::U16),
        ("<" | ">", "u4") => Kind::Number(DType::U32),
        ("<" | ">", "u8") => Kind::Number(DType::U64),
        ("|" | "<" | ">", "i1") => Kind::SignedByte,
        ("<" | ">", "i2") => Kind::SignedShort,
        ("<" | ">", "i4") => Kind::Number(DType::I32),
        ("<" | ">", "i8") => Kind::Number(DType::I64),
        ("<" | ">", "f4") => Kind::Number(DType::F32),
        ("<" | ">", "f8") => Kind::Number(DType::F64),
        _ => {
            return Err(NpzError::Invalid(
                "unsupported NPY dtype; expected a primitive sparse value or signed index",
            ));
        }
    };
    Ok(Header {
        kind,
        scalar,
        length,
        big_endian: endian == ">",
    })
}

fn dtype_size(dtype: DType) -> usize {
    match dtype {
        DType::Bool | DType::U8 => 1,
        DType::U16 => 2,
        DType::U32 | DType::I32 | DType::F32 => 4,
        DType::U64 | DType::I64 | DType::F64 => 8,
    }
}

/// Numeric encoding of a primitive NPY entry.
pub trait NpyValue: crate::Value {
    const DESCR: &'static str;
    fn read_value(input: &mut impl Read, big_endian: bool) -> io::Result<Self>;
    fn write_value(self, output: &mut impl Write) -> io::Result<()>;
}

macro_rules! numeric {
    ($(($ty:ty, $descr:literal)),+) => {$(
        impl NpyValue for $ty {
            const DESCR: &'static str = $descr;
            fn read_value(input: &mut impl Read, big_endian: bool) -> io::Result<Self> {
                let mut bytes = [0; size_of::<Self>()];
                input.read_exact(&mut bytes)?;
                Ok(if big_endian { Self::from_be_bytes(bytes) } else { Self::from_le_bytes(bytes) })
            }
            fn write_value(self, output: &mut impl Write) -> io::Result<()> {
                output.write_all(&self.to_le_bytes())
            }
        }
    )+};
}
numeric!(
    (u8, "|u1"),
    (u16, "<u2"),
    (u32, "<u4"),
    (u64, "<u8"),
    (i32, "<i4"),
    (i64, "<i8"),
    (f32, "<f4"),
    (f64, "<f8")
);

impl NpyValue for bool {
    const DESCR: &'static str = "|b1";
    fn read_value(input: &mut impl Read, _big_endian: bool) -> io::Result<Self> {
        let mut byte = [0];
        input.read_exact(&mut byte)?;
        Ok(byte[0] != 0)
    }
    fn write_value(self, output: &mut impl Write) -> io::Result<()> {
        output.write_all(&[u8::from(self)])
    }
}

pub(super) fn read_narrow(mut source: impl Read, header: &Header) -> Result<Vec<i32>, NpzError> {
    let mut values = capacity(header.length)?;
    for _ in 0..header.length {
        let value = match header.kind {
            Kind::SignedByte => {
                let mut buf = [0];
                source.read_exact(&mut buf)?;
                i32::from(i8::from_ne_bytes(buf))
            }
            Kind::SignedShort => {
                let mut buf = [0; 2];
                source.read_exact(&mut buf)?;
                i32::from(if header.big_endian {
                    i16::from_be_bytes(buf)
                } else {
                    i16::from_le_bytes(buf)
                })
            }
            _ => return Err(NpzError::Invalid("expected signed byte or short")),
        };
        values.push(value);
    }
    finish_read(source)?;
    Ok(values)
}

pub(super) fn read_data<T: NpyValue>(
    mut input: impl Read,
    header: &Header,
) -> Result<Vec<T>, NpzError> {
    if header.kind != Kind::Number(T::DTYPE) {
        return Err(NpzError::Invalid("unexpected NPY value dtype"));
    }
    let mut values = capacity(header.length)?;
    for _ in 0..header.length {
        values.push(T::read_value(&mut input, header.big_endian)?);
    }
    finish_read(input)?;
    Ok(values)
}

pub(super) fn finish_read(mut input: impl Read) -> Result<(), NpzError> {
    if input.read(&mut [0])? != 0 {
        return Err(NpzError::Invalid("unexpected bytes after NPY payload"));
    }
    Ok(())
}

pub(super) fn write_header(
    mut output: impl Write,
    descr: &str,
    vector_len: Option<usize>,
) -> io::Result<()> {
    let dim = vector_len.map_or_else(|| "()".to_owned(), |length| format!("({length},)"));
    let header = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {dim}, }}");
    let length = (10 + header.len() + 1).next_multiple_of(64) - 10;
    output.write_all(MAGIC)?;
    output.write_all(&[1, 0])?;
    output.write_all(&(length as u16).to_le_bytes())?;
    output.write_all(header.as_bytes())?;
    write!(output, "{:width$}", "", width = length - header.len() - 1)?;
    output.write_all(b"\n")
}
