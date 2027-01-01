use std::collections::HashMap;
use std::fs;
use std::path::Path;

pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Bf16 = 30,
    Unknown(u32),
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            30 => Self::Bf16,
            other => Self::Unknown(other),
        }
    }

    pub fn to_u32(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q4_1 => 3,
            Self::Q5_0 => 6,
            Self::Q5_1 => 7,
            Self::Q8_0 => 8,
            Self::Q2K => 10,
            Self::Q3K => 11,
            Self::Q4K => 12,
            Self::Q5K => 13,
            Self::Q6K => 14,
            Self::Bf16 => 30,
            Self::Unknown(v) => v,
        }
    }

    pub fn byte_len(self, n_elements: usize) -> Result<usize, String> {
        match self {
            Self::F32 => Ok(n_elements * 4),
            Self::F16 | Self::Bf16 => Ok(n_elements * 2),
            Self::Q4_0 => {
                if n_elements % 32 != 0 {
                    return Err(format!("Q4_0 element count {n_elements} not divisible by 32"));
                }
                Ok((n_elements / 32) * 18)
            }
            Self::Q8_0 => {
                if n_elements % 32 != 0 {
                    return Err(format!("Q8_0 element count {n_elements} not divisible by 32"));
                }
                Ok((n_elements / 32) * 34)
            }
            other => Err(format!("unsupported GGML tensor type for CPU decode: {other:?}")),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum MetadataValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<MetadataValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl MetadataValue {
    pub fn as_u32(&self) -> Option<u32> {
        match *self {
            Self::U32(v) => Some(v),
            Self::I32(v) if v >= 0 => Some(v as u32),
            Self::U64(v) => u32::try_from(v).ok(),
            Self::I64(v) if v >= 0 => u32::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        match *self {
            Self::U32(v) => Some(v as usize),
            Self::I32(v) if v >= 0 => Some(v as usize),
            Self::U64(v) => usize::try_from(v).ok(),
            Self::I64(v) if v >= 0 => usize::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            Self::U32(v) => Some(v as f32),
            Self::I32(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(b) => Some(b),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[MetadataValue]> {
        match self {
            Self::Array(arr) => Some(arr.as_slice()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: GgmlType,
    pub offset: u64,
}

impl TensorInfo {
    pub fn n_elements(&self) -> usize {
        self.dims.iter().fold(1usize, |acc, &d| acc.saturating_mul(d as usize))
    }
}

#[derive(Debug, Clone)]
pub struct GgufFile {
    pub version: u32,
    pub metadata: HashMap<String, MetadataValue>,
    pub tensors: HashMap<String, TensorInfo>,
    pub tensor_order: Vec<String>,
    pub data_offset: usize,
    raw: Vec<u8>,
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn read_exact(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "cursor overflow".to_string())?;
        if end > self.bytes.len() {
            return Err(format!(
                "unexpected EOF at offset {} (needed {n} bytes, len {})",
                self.pos,
                self.bytes.len()
            ));
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.read_exact(1)?[0])
    }
    fn read_i8(&mut self) -> Result<i8, String> {
        Ok(self.read_exact(1)?[0] as i8)
    }
    fn read_u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.read_exact(2)?.try_into().unwrap()))
    }
    fn read_i16(&mut self) -> Result<i16, String> {
        Ok(i16::from_le_bytes(self.read_exact(2)?.try_into().unwrap()))
    }
    fn read_u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.read_exact(4)?.try_into().unwrap()))
    }
    fn read_i32(&mut self) -> Result<i32, String> {
        Ok(i32::from_le_bytes(self.read_exact(4)?.try_into().unwrap()))
    }
    fn read_u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.read_exact(8)?.try_into().unwrap()))
    }
    fn read_i64(&mut self) -> Result<i64, String> {
        Ok(i64::from_le_bytes(self.read_exact(8)?.try_into().unwrap()))
    }
    fn read_f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.read_exact(4)?.try_into().unwrap()))
    }
    fn read_f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_le_bytes(self.read_exact(8)?.try_into().unwrap()))
    }
    fn read_string(&mut self) -> Result<String, String> {
        let len = self.read_u64()? as usize;
        let bytes = self.read_exact(len)?;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }

    fn read_value(&mut self, vtype: u32) -> Result<MetadataValue, String> {
        match vtype {
            0 => Ok(MetadataValue::U8(self.read_u8()?)),
            1 => Ok(MetadataValue::I8(self.read_i8()?)),
            2 => Ok(MetadataValue::U16(self.read_u16()?)),
            3 => Ok(MetadataValue::I16(self.read_i16()?)),
            4 => Ok(MetadataValue::U32(self.read_u32()?)),
            5 => Ok(MetadataValue::I32(self.read_i32()?)),
            6 => Ok(MetadataValue::F32(self.read_f32()?)),
            7 => Ok(MetadataValue::Bool(self.read_u8()? != 0)),
            8 => Ok(MetadataValue::String(self.read_string()?)),
            9 => {
                let elem_type = self.read_u32()?;
                let len = self.read_u64()? as usize;
                let mut arr = Vec::with_capacity(len.min(1_000_000));
                for _ in 0..len {
                    arr.push(self.read_value(elem_type)?);
                }
                Ok(MetadataValue::Array(arr))
            }
            10 => Ok(MetadataValue::U64(self.read_u64()?)),
            11 => Ok(MetadataValue::I64(self.read_i64()?)),
            12 => Ok(MetadataValue::F64(self.read_f64()?)),
            other => Err(format!("unknown GGUF metadata value type {other}")),
        }
    }
}

impl GgufFile {
    pub fn open(path: &Path) -> Result<Self, String> {
        let raw = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        Self::from_bytes(raw)
    }

    pub fn from_bytes(raw: Vec<u8>) -> Result<Self, String> {
        let mut cur = Cursor::new(&raw);
        let magic = cur.read_exact(4)?;
        if magic != GGUF_MAGIC {
            return Err(format!("invalid GGUF magic: {magic:?}"));
        }
        let version = cur.read_u32()?;
        if version != 2 && version != 3 {
            return Err(format!("unsupported GGUF version {version} (expected 2 or 3)"));
        }
        let tensor_count = cur.read_u64()? as usize;
        let kv_count = cur.read_u64()? as usize;

        let mut metadata = HashMap::with_capacity(kv_count);
        for _ in 0..kv_count {
            let key = cur.read_string()?;
            let vtype = cur.read_u32()?;
            let val = cur.read_value(vtype)?;
            metadata.insert(key, val);
        }

        let mut tensors = HashMap::with_capacity(tensor_count);
        let mut tensor_order = Vec::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = cur.read_string()?;
            let n_dims = cur.read_u32()? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(cur.read_u64()?);
            }
            let ggml_type = GgmlType::from_u32(cur.read_u32()?);
            let offset = cur.read_u64()?;
            tensor_order.push(name.clone());
            tensors.insert(
                name.clone(),
                TensorInfo {
                    name,
                    dims,
                    ggml_type,
                    offset,
                },
            );
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_usize())
            .unwrap_or(32)
            .max(1);
        let rem = cur.pos % alignment;
        let data_offset = if rem == 0 {
            cur.pos
        } else {
            cur.pos + (alignment - rem)
        };

        Ok(Self {
            version,
            metadata,
            tensors,
            tensor_order,
            data_offset,
            raw,
        })
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<(&TensorInfo, &[u8]), String> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor {name}"))?;
        let n_el = info.n_elements();
        let byte_len = info.ggml_type.byte_len(n_el)?;
        let start = self
            .data_offset
            .checked_add(info.offset as usize)
            .ok_or_else(|| format!("tensor {name} offset overflow"))?;
        let end = start
            .checked_add(byte_len)
            .ok_or_else(|| format!("tensor {name} end overflow"))?;
        if end > self.raw.len() {
            return Err(format!(
                "tensor {name} out of bounds ({start}..{end}, file len {})",
                self.raw.len()
            ));
        }
        Ok((info, &self.raw[start..end]))
    }

    /// Dequantize a tensor (F32, F16, BF16, Q8_0, Q4_0) into a dense f32 vector.
    pub fn load_tensor_f32(&self, name: &str) -> Result<Vec<f32>, String> {
        let (info, bytes) = self.tensor_bytes(name)?;
        let n_el = info.n_elements();
        dequantize_to_f32(info.ggml_type, bytes, n_el)
    }
}

pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    let f_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(f_bits)
}

pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 31) & 1) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 0xFF {
        return (sign << 15) | (0x1F << 10) | ((mant != 0) as u16);
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return (sign << 15) | (0x1F << 10);
    }
    if new_exp <= 0 {
        return sign << 15;
    }
    (sign << 15) | ((new_exp as u16) << 10) | ((mant >> 13) as u16)
}

pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

pub fn dequantize_to_f32(
    ggml_type: GgmlType,
    bytes: &[u8],
    n_elements: usize,
) -> Result<Vec<f32>, String> {
    let mut out = Vec::with_capacity(n_elements);
    match ggml_type {
        GgmlType::F32 => {
            for chunk in bytes.chunks_exact(4) {
                out.push(f32::from_le_bytes(chunk.try_into().unwrap()));
            }
        }
        GgmlType::F16 => {
            for chunk in bytes.chunks_exact(2) {
                out.push(f16_to_f32(u16::from_le_bytes(chunk.try_into().unwrap())));
            }
        }
        GgmlType::Bf16 => {
            for chunk in bytes.chunks_exact(2) {
                out.push(bf16_to_f32(u16::from_le_bytes(chunk.try_into().unwrap())));
            }
        }
        GgmlType::Q8_0 => {
            // Each block: f16 scale (2 bytes) + 32 x i8 (32 bytes) = 34 bytes
            for block in bytes.chunks_exact(34) {
                let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                for &q in &block[2..34] {
                    out.push((q as i8) as f32 * d);
                }
            }
        }
        GgmlType::Q4_0 => {
            // Each block: f16 scale (2 bytes) + 16 bytes of 4-bit nibbles (32 weights, low nibble first 16, high nibble next 16)
            for block in bytes.chunks_exact(18) {
                let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                let mut tmp = [0.0f32; 32];
                for j in 0..16 {
                    let b = block[2 + j];
                    let lo = (b & 0x0F) as i32 - 8;
                    let hi = ((b >> 4) & 0x0F) as i32 - 8;
                    tmp[j] = lo as f32 * d;
                    tmp[j + 16] = hi as f32 * d;
                }
                out.extend_from_slice(&tmp);
            }
        }
        other => return Err(format!("unsupported GGML type for dequantization: {other:?}")),
    }
    Ok(out)
}

/// Minimal GGUF v3 serializer for synthetic model fixtures and tests.
#[derive(Default)]
pub struct GgufWriter {
    kvs: Vec<(String, MetadataValue)>,
    tensors: Vec<(String, Vec<u64>, GgmlType, Vec<u8>)>,
}

impl GgufWriter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_kv(&mut self, key: impl Into<String>, val: MetadataValue) {
        self.kvs.push((key.into(), val));
    }

    pub fn add_tensor_f32(&mut self, name: impl Into<String>, dims: Vec<u64>, data: &[f32]) {
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.tensors.push((name.into(), dims, GgmlType::F32, bytes));
    }

    pub fn add_tensor_raw(
        &mut self,
        name: impl Into<String>,
        dims: Vec<u64>,
        ggml_type: GgmlType,
        bytes: Vec<u8>,
    ) {
        self.tensors.push((name.into(), dims, ggml_type, bytes));
    }

    pub fn finish(&self) -> Vec<u8> {
        let alignment = 32usize;
        let mut out = Vec::new();
        out.extend_from_slice(GGUF_MAGIC);
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.kvs.len() as u64).to_le_bytes());

        for (k, v) in &self.kvs {
            write_str(&mut out, k);
            write_value(&mut out, v);
        }

        let mut offset = 0u64;
        for (name, dims, gtype, bytes) in &self.tensors {
            write_str(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&gtype.to_u32().to_le_bytes());
            out.extend_from_slice(&offset.to_le_bytes());
            let padded = (bytes.len() + alignment - 1) / alignment * alignment;
            offset += padded as u64;
        }

        while out.len() % alignment != 0 {
            out.push(0);
        }

        for (_, _, _, bytes) in &self.tensors {
            out.extend_from_slice(bytes);
            while out.len() % alignment != 0 {
                out.push(0);
            }
        }
        out
    }
}

fn write_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn value_type_id(v: &MetadataValue) -> u32 {
    match v {
        MetadataValue::U8(_) => 0,
        MetadataValue::I8(_) => 1,
        MetadataValue::U16(_) => 2,
        MetadataValue::I16(_) => 3,
        MetadataValue::U32(_) => 4,
        MetadataValue::I32(_) => 5,
        MetadataValue::F32(_) => 6,
        MetadataValue::Bool(_) => 7,
        MetadataValue::String(_) => 8,
        MetadataValue::Array(_) => 9,
        MetadataValue::U64(_) => 10,
        MetadataValue::I64(_) => 11,
        MetadataValue::F64(_) => 12,
    }
}

fn write_value(out: &mut Vec<u8>, v: &MetadataValue) {
    out.extend_from_slice(&value_type_id(v).to_le_bytes());
    write_value_body(out, v);
}

fn write_value_body(out: &mut Vec<u8>, v: &MetadataValue) {
    match v {
        MetadataValue::U8(x) => out.push(*x),
        MetadataValue::I8(x) => out.push(*x as u8),
        MetadataValue::U16(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetadataValue::I16(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetadataValue::U32(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetadataValue::I32(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetadataValue::F32(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetadataValue::Bool(x) => out.push(u8::from(*x)),
        MetadataValue::String(s) => write_str(out, s),
        MetadataValue::Array(arr) => {
            let elem_type = arr.first().map(value_type_id).unwrap_or(8);
            out.extend_from_slice(&elem_type.to_le_bytes());
            out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
            for item in arr {
                write_value_body(out, item);
            }
        }
        MetadataValue::U64(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetadataValue::I64(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetadataValue::F64(x) => out.extend_from_slice(&x.to_le_bytes()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gguf_round_trip_and_quant_dequant() {
        let mut w = GgufWriter::new();
        w.add_kv("general.architecture", MetadataValue::String("llama".into()));
        w.add_kv("llama.block_count", MetadataValue::U32(2));
        w.add_tensor_f32("f32_t", vec![4], &[1.0, -2.5, 0.25, 3.0]);

        // F16 tensor
        let f16_vals = [1.5f32, -0.5, 2.0, 0.0];
        let mut f16_bytes = Vec::new();
        for v in f16_vals {
            f16_bytes.extend_from_slice(&f32_to_f16(v).to_le_bytes());
        }
        w.add_tensor_raw("f16_t", vec![4], GgmlType::F16, f16_bytes);

        // Q8_0 block (scale = 0.5, values 0..32)
        let mut q8_bytes = Vec::new();
        q8_bytes.extend_from_slice(&f32_to_f16(0.5).to_le_bytes());
        for i in 0..32i8 {
            q8_bytes.push((i - 16) as u8);
        }
        w.add_tensor_raw("q8_t", vec![32], GgmlType::Q8_0, q8_bytes);

        // Q4_0 block (scale = 0.25, lo=10->+2, hi=6->-2)
        let mut q4_bytes = Vec::new();
        q4_bytes.extend_from_slice(&f32_to_f16(0.25).to_le_bytes());
        for _ in 0..16 {
            q4_bytes.push((6u8 << 4) | 10u8);
        }
        w.add_tensor_raw("q4_t", vec![32], GgmlType::Q4_0, q4_bytes);

        let gguf = GgufFile::from_bytes(w.finish()).expect("parse gguf");
        assert_eq!(gguf.version, 3);
        assert_eq!(
            gguf.metadata.get("general.architecture").and_then(|v| v.as_str()),
            Some("llama")
        );
        assert_eq!(gguf.load_tensor_f32("f32_t").unwrap(), vec![1.0, -2.5, 0.25, 3.0]);
        assert_eq!(gguf.load_tensor_f32("f16_t").unwrap(), vec![1.5, -0.5, 2.0, 0.0]);

        let q8 = gguf.load_tensor_f32("q8_t").unwrap();
        assert_eq!(q8.len(), 32);
        assert!((q8[0] - (-8.0)).abs() < 1e-3);
        assert!((q8[16] - 0.0).abs() < 1e-3);

        let q4 = gguf.load_tensor_f32("q4_t").unwrap();
        assert_eq!(q4.len(), 32);
        assert!((q4[0] - 0.5).abs() < 1e-3);
        assert!((q4[16] - (-0.5)).abs() < 1e-3);
    }
}
