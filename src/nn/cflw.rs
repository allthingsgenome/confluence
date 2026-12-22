use half::f16;
use std::collections::HashMap;
use thiserror::Error;

pub const CFLW_MAGIC: [u8; 4] = *b"CFLW";
pub const CFLW_VERSION: u16 = 1;
pub const CFLW_DTYPE_F16: u8 = 1;

#[derive(Debug, Error)]
pub enum NnError {
    #[error("CFLW data truncated: needed {needed} bytes at offset {offset}, total {total}")]
    Truncated {
        offset: usize,
        needed: usize,
        total: usize,
    },
    #[error("invalid CFLW magic: expected {expected:?}, got {actual:?}")]
    InvalidMagic { expected: [u8; 4], actual: [u8; 4] },
    #[error("unsupported CFLW version: {0}")]
    UnsupportedVersion(u16),
    #[error("invalid UTF-8 tensor name at offset {0}")]
    InvalidName(usize),
    #[error("unsupported tensor dtype {dtype} for tensor '{name}' (expected 1 = f16)")]
    UnsupportedDtype { name: String, dtype: u8 },
    #[error("duplicate tensor '{0}' in CFLW archive")]
    DuplicateTensor(String),
    #[error("shape product overflow for tensor '{0}'")]
    ShapeOverflow(String),
    #[error("trailing {0} bytes at end of CFLW archive")]
    TrailingBytes(usize),
    #[error("missing tensor '{0}' in CFLW archive")]
    MissingTensor(String),
    #[error("tensor '{name}' shape mismatch: expected {expected:?}, got {actual:?}")]
    ShapeMismatch {
        name: String,
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    #[error("invalid layer configuration: {0}")]
    InvalidConfig(String),
}

#[derive(Clone, Debug)]
pub struct CflwTensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

/// Parsed `CFLW` v1 little-endian binary weight archive with `f16 -> f32` conversion.
#[derive(Clone, Debug)]
pub struct CflwWeights {
    pub tensors: HashMap<String, CflwTensor>,
    pub order: Vec<String>,
}

struct Cursor<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }

    #[inline]
    fn take(&mut self, n: usize) -> Result<&'a [u8], NnError> {
        let end = self.offset.checked_add(n).ok_or(NnError::Truncated {
            offset: self.offset,
            needed: n,
            total: self.bytes.len(),
        })?;
        if end > self.bytes.len() {
            return Err(NnError::Truncated {
                offset: self.offset,
                needed: n,
                total: self.bytes.len(),
            });
        }
        let slice = &self.bytes[self.offset..end];
        self.offset = end;
        Ok(slice)
    }

    #[inline]
    fn read_u8(&mut self) -> Result<u8, NnError> {
        Ok(self.take(1)?[0])
    }

    #[inline]
    fn read_u16_le(&mut self) -> Result<u16, NnError> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    #[inline]
    fn read_u32_le(&mut self) -> Result<u32, NnError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
}

impl CflwWeights {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, NnError> {
        let mut cur = Cursor::new(bytes);

        let magic_bytes = cur.take(4)?;
        let magic: [u8; 4] = [
            magic_bytes[0],
            magic_bytes[1],
            magic_bytes[2],
            magic_bytes[3],
        ];
        if magic != CFLW_MAGIC {
            return Err(NnError::InvalidMagic {
                expected: CFLW_MAGIC,
                actual: magic,
            });
        }

        let version = cur.read_u16_le()?;
        if version != CFLW_VERSION {
            return Err(NnError::UnsupportedVersion(version));
        }

        let num_tensors = cur.read_u32_le()? as usize;
        // Minimum possible tensor record is 4 bytes (u16 name_len + u8 ndims + u8 dtype).
        let remaining = bytes.len().saturating_sub(cur.offset);
        let max_possible = remaining / 4;
        if num_tensors > max_possible {
            return Err(NnError::Truncated {
                offset: cur.offset,
                needed: num_tensors.saturating_mul(4),
                total: bytes.len(),
            });
        }
        let mut tensors = HashMap::with_capacity(num_tensors);
        let mut order = Vec::with_capacity(num_tensors);

        for _ in 0..num_tensors {
            let name_len = cur.read_u16_le()? as usize;
            let name_offset = cur.offset;
            let name_bytes = cur.take(name_len)?;
            let name = std::str::from_utf8(name_bytes)
                .map_err(|_| NnError::InvalidName(name_offset))?
                .to_owned();

            if tensors.contains_key(&name) {
                return Err(NnError::DuplicateTensor(name));
            }

            let ndims = cur.read_u8()? as usize;
            let mut shape = Vec::with_capacity(ndims);
            let mut numel: usize = 1;
            for _ in 0..ndims {
                let dim = cur.read_u32_le()? as usize;
                numel = numel
                    .checked_mul(dim)
                    .ok_or_else(|| NnError::ShapeOverflow(name.clone()))?;
                shape.push(dim);
            }

            let dtype = cur.read_u8()?;
            if dtype != CFLW_DTYPE_F16 {
                return Err(NnError::UnsupportedDtype { name, dtype });
            }

            let byte_len = numel
                .checked_mul(2)
                .ok_or_else(|| NnError::ShapeOverflow(name.clone()))?;
            let raw_data = cur.take(byte_len)?;

            let mut data = Vec::with_capacity(numel);
            for chunk in raw_data.as_chunks::<2>().0 {
                let bits = u16::from_le_bytes(*chunk);
                data.push(f16::from_bits(bits).to_f32());
            }

            order.push(name.clone());
            tensors.insert(name, CflwTensor { shape, data });
        }

        if cur.offset != bytes.len() {
            return Err(NnError::TrailingBytes(bytes.len() - cur.offset));
        }

        Ok(Self { tensors, order })
    }

    pub fn num_tensors(&self) -> usize {
        self.tensors.len()
    }

    pub fn tensor_names(&self) -> &[String] {
        &self.order
    }

    pub fn get_tensor(&self, name: &str, expected_shape: &[usize]) -> Result<Vec<f32>, NnError> {
        let t = self
            .tensors
            .get(name)
            .ok_or_else(|| NnError::MissingTensor(name.to_owned()))?;
        if t.shape != expected_shape {
            return Err(NnError::ShapeMismatch {
                name: name.to_owned(),
                expected: expected_shape.to_vec(),
                actual: t.shape.clone(),
            });
        }
        Ok(t.data.clone())
    }

    pub fn get_scalar(&self, name: &str) -> Result<f32, NnError> {
        let t = self
            .tensors
            .get(name)
            .ok_or_else(|| NnError::MissingTensor(name.to_owned()))?;
        if t.shape != [1] {
            return Err(NnError::ShapeMismatch {
                name: name.to_owned(),
                expected: vec![1],
                actual: t.shape.clone(),
            });
        }
        Ok(t.data[0])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_bytes_rejects_huge_num_tensors_without_oom() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&CFLW_MAGIC);
        buf.extend_from_slice(&CFLW_VERSION.to_le_bytes());
        buf.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(
            CflwWeights::from_bytes(&buf),
            Err(NnError::Truncated { .. })
        ));
    }
}
