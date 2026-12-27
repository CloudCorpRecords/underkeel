//! Minimal zero-copy GGUF parser: magic, version, tensor count, metadata keys, tensor infos.
use std::io::{Read, Seek, SeekFrom};

#[derive(Debug, Clone)]
pub struct TensorInfo { pub name: String, pub dims: Vec<u64>, pub dtype: u32, pub offset: u64 }
#[derive(Debug)]
pub struct GgufHeader { pub version: u32, pub tensor_count: u64, pub metadata: Vec<(String, String)>, pub tensors: Vec<TensorInfo> }

fn rd_u32<R: Read>(r: &mut R) -> std::io::Result<u32> { let mut b=[0u8;4]; r.read_exact(&mut b)?; Ok(u32::from_le_bytes(b)) }
fn rd_u64<R: Read>(r: &mut R) -> std::io::Result<u64> { let mut b=[0u8;8]; r.read_exact(&mut b)?; Ok(u64::from_le_bytes(b)) }
fn rd_str<R: Read>(r: &mut R) -> std::io::Result<String> { let n=rd_u64(r)?; let mut b=vec![0u8;n as usize]; r.read_exact(&mut b)?; Ok(String::from_utf8_lossy(&b).into_owned()) }
fn skip_value<R: Read + Seek>(r: &mut R, ty: u32) -> std::io::Result<String> {
    match ty {
        0 => { let mut b=[0u8;1]; r.read_exact(&mut b)?; Ok(b[0].to_string()) }
        1 => { let mut b=[0u8;1]; r.read_exact(&mut b)?; Ok((b[0] as i8).to_string()) }
        2 => { let mut b=[0u8;2]; r.read_exact(&mut b)?; Ok(u16::from_le_bytes(b).to_string()) }
        3 => { let mut b=[0u8;2]; r.read_exact(&mut b)?; Ok(i16::from_le_bytes(b).to_string()) }
        4 => Ok(rd_u32(r)?.to_string()), 5 => { let mut b=[0u8;4]; r.read_exact(&mut b)?; Ok(i32::from_le_bytes(b).to_string()) }
        6 => { let mut b=[0u8;4]; r.read_exact(&mut b)?; Ok(f32::from_le_bytes(b).to_string()) }
        7 => { let mut b=[0u8;1]; r.read_exact(&mut b)?; Ok((b[0]!=0).to_string()) }
        8 => rd_str(r),
        9 => { let et=rd_u32(r)?; let n=rd_u64(r)?; for _ in 0..n { skip_value(r, et)?; } Ok(format!("[array x{n}]")) }
        10 => Ok(rd_u64(r)?.to_string()), 11 => { let mut b=[0u8;8]; r.read_exact(&mut b)?; Ok(i64::from_le_bytes(b).to_string()) }
        12 => { let mut b=[0u8;8]; r.read_exact(&mut b)?; Ok(f64::from_le_bytes(b).to_string()) }
        _ => Err(std::io::Error::new(std::io::ErrorKind::InvalidData, format!("bad gguf type {ty}"))),
    }
}

pub fn parse<R: Read + Seek>(r: &mut R) -> std::io::Result<GgufHeader> {
    let mut magic=[0u8;4]; r.read_exact(&mut magic)?;
    if &magic != b"GGUF" { return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "not GGUF")); }
    let version=rd_u32(r)?; let tensor_count=rd_u64(r)?; let kv_count=rd_u64(r)?;
    let mut metadata=Vec::new();
    for _ in 0..kv_count { let k=rd_str(r)?; let ty=rd_u32(r)?; let v=skip_value(r, ty)?; metadata.push((k,v)); }
    let mut tensors=Vec::new();
    for _ in 0..tensor_count {
        let name=rd_str(r)?; let nd=rd_u32(r)?; let mut dims=Vec::new();
        for _ in 0..nd { dims.push(rd_u64(r)?); }
        let dtype=rd_u32(r)?; let offset=rd_u64(r)?; tensors.push(TensorInfo{name,dims,dtype,offset});
    }
    let _=r.seek(SeekFrom::Start(0));
    Ok(GgufHeader{version,tensor_count,metadata,tensors})
}
pub fn dtype_name(d: u32) -> &'static str { match d {0=>"F32",1=>"F16",2=>"Q4_0",3=>"Q4_1",6=>"Q5_0",7=>"Q5_1",8=>"Q8_0",9=>"Q8_1",10=>"Q2_K",11=>"Q3_K",12=>"Q4_K",13=>"Q5_K",14=>"Q6_K",15=>"Q8_K",16=>"IQ2_XXS",17=>"IQ2_XS",18=>"IQ3_XXS",19=>"IQ1_S",20=>"IQ4_NL",21=>"IQ3_S",22=>"IQ2_S",23=>"IQ4_XS",24=>"I8",25=>"I16",26=>"I32",27=>"I64",28=>"F64",29=>"IQ1_M",30=>"BF16",34=>"TQ1_0",35=>"TQ2_0",39=>"MXFP4",_=>"other"} }

/// ggml block geometry for a GGUF dtype: (elements per block, bytes per block).
/// Values are ggml's `type_traits` (ggml-common.h block layouts); `None` for
/// removed/unknown type ids (31/32/33/36/37/38 are retired repacking ids).
pub fn dtype_block(d: u32) -> Option<(u64, u64)> {
    Some(match d {
        0 => (1, 4),      // F32
        1 => (1, 2),      // F16
        2 => (32, 18),    // Q4_0
        3 => (32, 20),    // Q4_1
        6 => (32, 22),    // Q5_0
        7 => (32, 24),    // Q5_1
        8 => (32, 34),    // Q8_0
        9 => (32, 36),    // Q8_1
        10 => (256, 84),  // Q2_K
        11 => (256, 110), // Q3_K
        12 => (256, 144), // Q4_K
        13 => (256, 176), // Q5_K
        14 => (256, 210), // Q6_K
        15 => (256, 292), // Q8_K
        16 => (256, 66),  // IQ2_XXS
        17 => (256, 74),  // IQ2_XS
        18 => (256, 50),  // IQ3_XXS
        19 => (256, 56),  // IQ1_S
        20 => (32, 18),   // IQ4_NL
        21 => (256, 110), // IQ3_S
        22 => (256, 82),  // IQ2_S
        23 => (256, 136), // IQ4_XS
        24 => (1, 1),     // I8
        25 => (1, 2),     // I16
        26 => (1, 4),     // I32
        27 => (1, 8),     // I64
        28 => (1, 8),     // F64
        29 => (256, 56),  // IQ1_M
        30 => (1, 2),     // BF16
        34 => (256, 54),  // TQ1_0
        35 => (256, 66),  // TQ2_0
        39 => (32, 17),   // MXFP4
        _ => return None,
    })
}

/// Exact on-disk byte length of a tensor with `nelem` elements of `dtype`.
pub fn dtype_byte_len(dtype: u32, nelem: u64) -> Option<usize> {
    let (per_block, block_bytes) = dtype_block(dtype)?;
    if nelem % per_block != 0 {
        return None;
    }
    Some((nelem / per_block * block_bytes) as usize)
}

/// Typed metadata value (the string-flattening `parse` above loses array
/// contents; architectures like gemma4 store per-layer arrays we need).
#[derive(Debug, Clone)]
pub enum Value {
    U8(u8), I8(i8), U16(u16), I16(i16), U32(u32), I32(i32), F32(f32),
    Bool(bool), Str(String), U64(u64), I64(i64), F64(f64),
    ArrU32(Vec<u32>), ArrI32(Vec<i32>), ArrI64(Vec<i64>), ArrF64(Vec<f64>), ArrBool(Vec<bool>),
    ArrU64(Vec<u64>), ArrF32(Vec<f32>),
    ArrStr(usize),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        match self { Value::U8(v) => Some(*v as u64), Value::U16(v) => Some(*v as u64),
            Value::U32(v) => Some(*v as u64), Value::U64(v) => Some(*v),
            Value::I32(v) => Some(*v as u64), Value::I64(v) => Some(*v as u64), _ => None }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self { Value::F32(v) => Some(*v as f64), Value::F64(v) => Some(*v), _ => None }
    }
    pub fn as_str(&self) -> Option<&str> { match self { Value::Str(s) => Some(s), _ => None } }
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(v) => Some(*v),
            Value::U8(v) => Some(*v != 0),
            _ => None,
        }
    }
}

#[derive(Debug)]
pub struct TypedHeader {
    pub version: u32,
    pub tensor_count: u64,
    pub metadata: Vec<(String, Value)>,
    pub tensors: Vec<TensorInfo>,
    /// Absolute file offset where the tensor data section begins
    /// (position after tensor infos, aligned up to general.alignment, default 32).
    pub data_start: u64,
}

impl TypedHeader {
    pub fn get<'a>(&'a self, key: &str) -> Option<&'a Value> {
        self.metadata.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }
    pub fn tensor<'a>(&'a self, name: &str) -> Option<&'a TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }
}

fn rd_value<R: Read>(r: &mut R, ty: u32) -> std::io::Result<Value> {
    let mut b1 = [0u8; 1]; let mut b2 = [0u8; 2]; let mut b4 = [0u8; 4]; let mut b8 = [0u8; 8];
    Ok(match ty {
        0 => { r.read_exact(&mut b1)?; Value::U8(b1[0]) }
        1 => { r.read_exact(&mut b1)?; Value::I8(b1[0] as i8) }
        2 => { r.read_exact(&mut b2)?; Value::U16(u16::from_le_bytes(b2)) }
        3 => { r.read_exact(&mut b2)?; Value::I16(i16::from_le_bytes(b2)) }
        4 => Value::U32(rd_u32(r)?),
        5 => { r.read_exact(&mut b4)?; Value::I32(i32::from_le_bytes(b4)) }
        6 => { r.read_exact(&mut b4)?; Value::F32(f32::from_le_bytes(b4)) }
        7 => { r.read_exact(&mut b1)?; Value::Bool(b1[0] != 0) }
        8 => Value::Str(rd_str(r)?),
        9 => {
            let et = rd_u32(r)?; let n = rd_u64(r)? as usize;
            match et {
                4 => { let mut v = Vec::with_capacity(n); for _ in 0..n { v.push(rd_u32(r)?); } Value::ArrU32(v) }
                5 => { let mut v = Vec::with_capacity(n); for _ in 0..n { r.read_exact(&mut b4)?; v.push(i32::from_le_bytes(b4)); } Value::ArrI32(v) }
                6 => { let mut v = Vec::with_capacity(n); for _ in 0..n { r.read_exact(&mut b4)?; v.push(f32::from_le_bytes(b4)); } Value::ArrF32(v) }
                10 => { let mut v = Vec::with_capacity(n); for _ in 0..n { v.push(rd_u64(r)?); } Value::ArrU64(v) }
                7 => { let mut v = Vec::with_capacity(n); for _ in 0..n { r.read_exact(&mut b1)?; v.push(b1[0] != 0); } Value::ArrBool(v) }
                11 => { let mut v = Vec::with_capacity(n); for _ in 0..n { r.read_exact(&mut b8)?; v.push(i64::from_le_bytes(b8)); } Value::ArrI64(v) }
                12 => { let mut v = Vec::with_capacity(n); for _ in 0..n { r.read_exact(&mut b8)?; v.push(f64::from_le_bytes(b8)); } Value::ArrF64(v) }
                8 => { for _ in 0..n { let _ = rd_str(r)?; } Value::ArrStr(n) }
                _ => { for _ in 0..n { let _ = rd_value(r, et)?; } Value::ArrStr(0) }
            }
        }
        10 => Value::U64(rd_u64(r)?),
        11 => { r.read_exact(&mut b8)?; Value::I64(i64::from_le_bytes(b8)) }
        12 => { r.read_exact(&mut b8)?; Value::F64(f64::from_le_bytes(b8)) }
        _ => return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, format!("bad gguf type {ty}"))),
    })
}

pub fn parse_typed<R: Read + Seek>(r: &mut R) -> std::io::Result<TypedHeader> {
    let mut magic = [0u8; 4]; r.read_exact(&mut magic)?;
    if &magic != b"GGUF" { return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "not GGUF")); }
    let version = rd_u32(r)?; let tensor_count = rd_u64(r)?; let kv_count = rd_u64(r)?;
    let mut metadata = Vec::new();
    for _ in 0..kv_count { let k = rd_str(r)?; let ty = rd_u32(r)?; let v = rd_value(r, ty)?; metadata.push((k, v)); }
    let mut tensors = Vec::new();
    for _ in 0..tensor_count {
        let name = rd_str(r)?; let nd = rd_u32(r)?; let mut dims = Vec::new();
        for _ in 0..nd { dims.push(rd_u64(r)?); }
        let dtype = rd_u32(r)?; let offset = rd_u64(r)?;
        tensors.push(TensorInfo { name, dims, dtype, offset });
    }
    let pos = r.seek(SeekFrom::Current(0))?;
    let align = metadata.iter().find(|(k, _)| k == "general.alignment")
        .and_then(|(_, v)| v.as_u64()).unwrap_or(32);
    let data_start = if align > 0 { (pos + align - 1) / align * align } else { pos };
    Ok(TypedHeader { version, tensor_count, metadata, tensors, data_start })
}

/// Number of shards a GGUF is split into (1 = single file). gguf-py split
/// layout: shard 0 carries the full metadata and may hold zero tensors;
/// every shard lists only its own tensors with shard-local offsets, and
/// `split.tensors.count` gives the total across all shards.
pub fn split_count(hdr: &TypedHeader) -> usize {
    hdr.get("split.count").and_then(|v| v.as_u64()).unwrap_or(1) as usize
}

/// Derive the path of shard `index` (0-based) from any shard's path.
/// Split files are named `<base>-<index+1:05>-of-<count:05>.gguf`.
pub fn shard_path<P: AsRef<std::path::Path>>(path: P, index: usize, count: usize) -> Option<std::path::PathBuf> {
    let path = path.as_ref();
    let name = path.file_name()?.to_str()?;
    let stem = name.strip_suffix(".gguf")?;
    // "<base>-<index>-of-<count>": base is everything before the last
    // "-NNNNN" group that precedes "-of-".
    let of_pos = stem.rfind("-of-")?;
    let dash = stem[..of_pos].rfind('-')?;
    let base = &stem[..dash];
    Some(path.with_file_name(format!("{base}-{:05}-of-{:05}.gguf", index + 1, count)))
}

/// A multi-part GGUF: every shard's parsed header, in `split.no` order.
#[derive(Debug)]
pub struct SplitSet {
    pub paths: Vec<std::path::PathBuf>,
    pub headers: Vec<TypedHeader>,
}

impl SplitSet {
    /// Open the split set containing `path` (any shard, or a single file).
    /// Returns `Ok(None)` when the file is not split.
    pub fn open<P: AsRef<std::path::Path>>(path: P) -> std::io::Result<Option<SplitSet>> {
        let path = path.as_ref();
        let mut f = std::io::BufReader::new(std::fs::File::open(path)?);
        let hdr = parse_typed(&mut f)?;
        drop(f);
        let count = split_count(&hdr);
        if count <= 1 {
            return Ok(None);
        }
        let mut shards: Vec<(usize, std::path::PathBuf, TypedHeader)> = Vec::with_capacity(count);
        for i in 0..count {
            let p = shard_path(path, i, count).ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("split GGUF (count {count}) but path '{}' has no -NNNNN-of-NNNNN name", path.display()),
                )
            })?;
            let mut sf = std::io::BufReader::new(std::fs::File::open(&p)?);
            let sh = parse_typed(&mut sf)?;
            drop(sf);
            let no = sh.get("split.no").and_then(|v| v.as_u64()).unwrap_or(i as u64) as usize;
            shards.push((no, p, sh));
        }
        shards.sort_by_key(|(no, _, _)| *no);
        Ok(Some(SplitSet {
            paths: shards.iter().map(|(_, p, _)| p.clone()).collect(),
            headers: shards.into_iter().map(|(_, _, h)| h).collect(),
        }))
    }

    /// Merge all shards into one header: metadata from shard 0 (the only
    /// shard carrying the full KV set) and the union of every shard's tensor
    /// directory. The returned `Vec<usize>` is parallel to the merged
    /// `tensors` and gives the shard index each tensor's bytes live in.
    pub fn merged_header(&self) -> std::io::Result<(TypedHeader, Vec<usize>)> {
        let primary = self
            .headers
            .iter()
            .find(|h| h.get("split.no").and_then(|v| v.as_u64()) == Some(0))
            .unwrap_or(&self.headers[0]);
        let mut tensors = Vec::new();
        let mut tensor_shard = Vec::new();
        for (si, h) in self.headers.iter().enumerate() {
            for t in &h.tensors {
                if tensors.iter().any(|x: &TensorInfo| x.name == t.name) {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!("duplicate tensor '{}' across split shards", t.name),
                    ));
                }
                tensors.push(t.clone());
                tensor_shard.push(si);
            }
        }
        if let Some(want) = primary.get("split.tensors.count").and_then(|v| v.as_u64()) {
            if want as usize != tensors.len() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("split.tensors.count is {want} but shards list {} tensors", tensors.len()),
                ));
            }
        }
        Ok((
            TypedHeader {
                version: primary.version,
                tensor_count: tensors.len() as u64,
                metadata: primary.metadata.clone(),
                tensors,
                data_start: primary.data_start,
            },
            tensor_shard,
        ))
    }
}

/// Full tokenizer metadata parsed directly from a GGUF header in a single pass.
#[derive(Debug, Clone, Default)]
pub struct TokenizerData {
    pub arch: String,
    pub model: String,
    pub pre: String,
    pub tokens: Vec<String>,
    pub merges: Vec<String>,
    pub scores: Vec<f32>,
    pub token_types: Vec<i32>,
    pub bos_id: Option<u32>,
    pub eos_id: Option<u32>,
    pub unk_id: Option<u32>,
    pub add_bos: Option<bool>,
    pub add_space_prefix: Option<bool>,
    pub chat_template: Option<String>,
}

/// Extract all `tokenizer.ggml.*` fields and `general.architecture` in one fast pass.
pub fn parse_tokenizer_data<R: Read + Seek>(r: &mut R) -> std::io::Result<TokenizerData> {
    r.seek(SeekFrom::Start(0))?;
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != b"GGUF" {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "not GGUF"));
    }
    let _version = rd_u32(r)?;
    let _tensor_count = rd_u64(r)?;
    let kv_count = rd_u64(r)?;
    let mut td = TokenizerData::default();
    let mut b4 = [0u8; 4];
    for _ in 0..kv_count {
        let k = rd_str(r)?;
        let ty = rd_u32(r)?;
        match (k.as_str(), ty) {
            ("general.architecture", 8) => td.arch = rd_str(r)?,
            ("tokenizer.ggml.model", 8) => td.model = rd_str(r)?,
            ("tokenizer.ggml.pre", 8) => td.pre = rd_str(r)?,
            ("tokenizer.chat_template", 8) => td.chat_template = Some(rd_str(r)?),
            ("tokenizer.ggml.bos_token_id", 4 | 5) => td.bos_id = Some(rd_u32(r)?),
            ("tokenizer.ggml.eos_token_id", 4 | 5) => td.eos_id = Some(rd_u32(r)?),
            ("tokenizer.ggml.unknown_token_id", 4 | 5) => td.unk_id = Some(rd_u32(r)?),
            ("tokenizer.ggml.add_bos_token", 7) => {
                let mut b = [0u8; 1];
                r.read_exact(&mut b)?;
                td.add_bos = Some(b[0] != 0);
            }
            ("tokenizer.ggml.add_space_prefix", 7) => {
                let mut b = [0u8; 1];
                r.read_exact(&mut b)?;
                td.add_space_prefix = Some(b[0] != 0);
            }
            ("tokenizer.ggml.tokens", 9) => {
                let et = rd_u32(r)?;
                let n = rd_u64(r)? as usize;
                if et == 8 {
                    let mut v = Vec::with_capacity(n);
                    for _ in 0..n { v.push(rd_str(r)?); }
                    td.tokens = v;
                } else {
                    for _ in 0..n { let _ = rd_value(r, et)?; }
                }
            }
            ("tokenizer.ggml.merges", 9) => {
                let et = rd_u32(r)?;
                let n = rd_u64(r)? as usize;
                if et == 8 {
                    let mut v = Vec::with_capacity(n);
                    for _ in 0..n { v.push(rd_str(r)?); }
                    td.merges = v;
                } else {
                    for _ in 0..n { let _ = rd_value(r, et)?; }
                }
            }
            ("tokenizer.ggml.scores", 9) => {
                let et = rd_u32(r)?;
                let n = rd_u64(r)? as usize;
                if et == 6 {
                    let mut v = Vec::with_capacity(n);
                    for _ in 0..n {
                        r.read_exact(&mut b4)?;
                        v.push(f32::from_le_bytes(b4));
                    }
                    td.scores = v;
                } else {
                    for _ in 0..n { let _ = rd_value(r, et)?; }
                }
            }
            ("tokenizer.ggml.token_type", 9) => {
                let et = rd_u32(r)?;
                let n = rd_u64(r)? as usize;
                if et == 5 || et == 4 {
                    let mut v = Vec::with_capacity(n);
                    for _ in 0..n {
                        r.read_exact(&mut b4)?;
                        v.push(i32::from_le_bytes(b4));
                    }
                    td.token_types = v;
                } else {
                    for _ in 0..n { let _ = rd_value(r, et)?; }
                }
            }
            _ => {
                let _ = rd_value(r, ty)?;
            }
        }
    }
    Ok(td)
}

/// Extract `tokenizer.ggml.tokens` string table from a GGUF file (for human-readable output).
pub fn parse_vocab<R: Read + Seek>(r: &mut R) -> std::io::Result<Vec<String>> {
    r.seek(SeekFrom::Start(0))?;
    let mut magic = [0u8; 4]; r.read_exact(&mut magic)?;
    if &magic != b"GGUF" { return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "not GGUF")); }
    let _version = rd_u32(r)?; let _tensor_count = rd_u64(r)?; let kv_count = rd_u64(r)?;
    for _ in 0..kv_count {
        let k = rd_str(r)?;
        let ty = rd_u32(r)?;
        if k == "tokenizer.ggml.tokens" && ty == 9 {
            let et = rd_u32(r)?;
            let n = rd_u64(r)? as usize;
            if et == 8 {
                let mut v = Vec::with_capacity(n);
                for _ in 0..n { v.push(rd_str(r)?); }
                return Ok(v);
            }
            for _ in 0..n { let _ = rd_value(r, et)?; }
        } else {
            let _ = rd_value(r, ty)?;
        }
    }
    Ok(Vec::new())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn w_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }
    fn w_kv_u32(out: &mut Vec<u8>, k: &str, v: u32) {
        w_str(out, k);
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&v.to_le_bytes());
    }
    fn w_kv_u16(out: &mut Vec<u8>, k: &str, v: u16) {
        w_str(out, k);
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&v.to_le_bytes());
    }
    fn w_kv_str(out: &mut Vec<u8>, k: &str, v: &str) {
        w_str(out, k);
        out.extend_from_slice(&8u32.to_le_bytes());
        w_str(out, v);
    }

    /// Write a minimal GGUF v3 file. Tensor offsets are 32-aligned like
    /// real writers produce. Returns the file's data_start.
    fn write_gguf(
        path: &std::path::Path,
        kvs: &dyn Fn(&mut Vec<u8>),
        kv_count: u64,
        tensors: &[(&str, &[u64], u32, &[u8])],
    ) -> u64 {
        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"GGUF");
        hdr.extend_from_slice(&3u32.to_le_bytes());
        hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        hdr.extend_from_slice(&kv_count.to_le_bytes());
        kvs(&mut hdr);
        let mut offsets = Vec::new();
        let mut data: Vec<u8> = Vec::new();
        for (_, _, _, bytes) in tensors {
            while data.len() % 32 != 0 {
                data.push(0);
            }
            offsets.push(data.len() as u64);
            data.extend_from_slice(bytes);
        }
        for (i, (name, dims, dtype, _)) in tensors.iter().enumerate() {
            w_str(&mut hdr, name);
            hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in *dims {
                hdr.extend_from_slice(&d.to_le_bytes());
            }
            hdr.extend_from_slice(&dtype.to_le_bytes());
            hdr.extend_from_slice(&offsets[i].to_le_bytes());
        }
        while hdr.len() % 32 != 0 {
            hdr.push(0);
        }
        let data_start = hdr.len() as u64;
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(&hdr).unwrap();
        f.write_all(&data).unwrap();
        data_start
    }

    #[test]
    fn buffered_metadata_preserves_mapped_tensor_offsets() {
        let path = std::env::temp_dir().join(format!("uk-buffered-{}.gguf", std::process::id()));
        let tag = "vocabulary".repeat(4097);
        let payload = 7.25f32.to_le_bytes();
        let start = write_gguf(
            &path,
            &|out| {
                w_kv_str(out, "general.name", &tag);
                w_kv_u32(out, "general.alignment", 32);
            },
            2,
            &[("after.metadata", &[1], 0, &payload)],
        );
        {
            let mapped = crate::gguf_llm::GgufModel::open(&path).unwrap();
            let header = &mapped.hdr;
            assert_eq!(header.data_start, start);
            assert_eq!(header.get("general.name").and_then(|v| v.as_str()), Some(tag.as_str()));
            assert_eq!(mapped.tensor_bytes(&header.tensors[0]).unwrap(), &payload);
        }
        // Truncation during metadata must still surface a parse error.
        std::fs::OpenOptions::new().write(true).open(&path).unwrap().set_len(8193).unwrap();
        assert!(crate::gguf_llm::GgufModel::open(&path).is_err());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn dtype_table_matches_ggml() {
        assert_eq!(dtype_block(34), Some((256, 54))); // TQ1_0
        assert_eq!(dtype_block(35), Some((256, 66))); // TQ2_0
        assert_eq!(dtype_block(20), Some((32, 18))); // IQ4_NL
        assert_eq!(dtype_block(10), Some((256, 84))); // Q2_K
        assert_eq!(dtype_block(12), Some((256, 144))); // Q4_K
        assert_eq!(dtype_block(39), Some((32, 17))); // MXFP4
        assert_eq!(dtype_block(31), None); // retired repacking id
        assert_eq!(dtype_byte_len(34, 256), Some(54));
        assert_eq!(dtype_byte_len(20, 160003584), Some(90002016));
        assert_eq!(dtype_byte_len(0, 7), Some(28));
        assert_eq!(dtype_name(34), "TQ1_0");
        assert_eq!(dtype_name(20), "IQ4_NL");
    }

    #[test]
    fn shard_path_derivation() {
        let p = std::path::Path::new("/models/Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf");
        assert_eq!(
            shard_path(p, 1, 3).unwrap().file_name().unwrap().to_str().unwrap(),
            "Qwen4-35B-A3B-Q2_K-00002-of-00003.gguf"
        );
        assert_eq!(
            shard_path(p, 0, 3).unwrap().file_name().unwrap().to_str().unwrap(),
            "Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf"
        );
        assert!(shard_path(std::path::Path::new("/models/plain.gguf"), 0, 3).is_none());
    }

    #[test]
    fn split_merge_matches_single_file() {
        let dir = std::env::temp_dir().join(format!("uk-split-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let t_a: &[u8] = &[1u8; 128]; // F32 [32]
        let t_b: &[u8] = &[2u8; 36]; // Q4_0 [64] = 2 blocks * 18 bytes
        let t_c: &[u8] = &[3u8; 16]; // F16 [8]
        // single file with all three tensors
        let single = dir.join("model.gguf");
        write_gguf(
            &single,
            &|o| {
                w_kv_str(o, "general.architecture", "qwen3");
                w_kv_u32(o, "general.alignment", 32);
            },
            2,
            &[
                ("token_embd.weight", &[32], 0, t_a),
                ("blk.0.attn_q.weight", &[64], 2, t_b),
                ("output_norm.weight", &[8], 1, t_c),
            ],
        );
        // split set: shard 0 metadata-only, shard 1 holds a+b, shard 2 holds c
        let s0 = dir.join("model-00001-of-00003.gguf");
        write_gguf(
            &s0,
            &|o| {
                w_kv_str(o, "general.architecture", "qwen3");
                w_kv_u32(o, "general.alignment", 32);
                w_kv_u16(o, "split.no", 0);
                w_kv_u16(o, "split.count", 3);
                w_kv_u32(o, "split.tensors.count", 3);
            },
            5,
            &[],
        );
        let s1 = dir.join("model-00002-of-00003.gguf");
        write_gguf(
            &s1,
            &|o| {
                w_kv_u16(o, "split.no", 1);
                w_kv_u16(o, "split.count", 3);
            },
            2,
            &[("token_embd.weight", &[32], 0, t_a), ("blk.0.attn_q.weight", &[64], 2, t_b)],
        );
        let s2 = dir.join("model-00003-of-00003.gguf");
        write_gguf(
            &s2,
            &|o| {
                w_kv_u16(o, "split.no", 2);
                w_kv_u16(o, "split.count", 3);
            },
            2,
            &[("output_norm.weight", &[8], 1, t_c)],
        );

        assert!(SplitSet::open(&single).unwrap().is_none());
        let set = SplitSet::open(&s0).unwrap().expect("split set");
        let (merged, shard_of) = set.merged_header().unwrap();
        let mut sf = std::fs::File::open(&single).unwrap();
        let single_hdr = parse_typed(&mut sf).unwrap();
        assert_eq!(merged.tensors.len(), single_hdr.tensors.len());
        // Directory equivalence is (name, dims, dtype); offsets are
        // shard-local by design, so they are checked against each
        // shard's own header below, not the single file's global ones.
        for (mt, st) in merged.tensors.iter().zip(single_hdr.tensors.iter()) {
            assert_eq!(mt.name, st.name);
            assert_eq!(mt.dims, st.dims);
            assert_eq!(mt.dtype, st.dtype);
        }
        for (i, mt) in merged.tensors.iter().enumerate() {
            let shard_hdr = &set.headers[shard_of[i]];
            let local = shard_hdr.tensor(&mt.name).unwrap();
            assert_eq!(mt.offset, local.offset, "{} shard-local offset", mt.name);
        }
        assert_eq!(shard_of, vec![1, 1, 2]);
        assert_eq!(
            merged.get("general.architecture").and_then(|v| v.as_str()),
            Some("qwen3")
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Real-file parse test over the staged official Qwen4 split headers.
    /// Runs only when UNDERKEEL_QWEN4_SPLITDIR names a directory holding the
    /// three shard headers under their real split names.
    #[test]
    fn qwen4_official_split_headers_parse() {
        let Ok(dir) = std::env::var("UNDERKEEL_QWEN4_SPLITDIR") else { return };
        let first = std::path::Path::new(&dir).join("Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf");
        let set = SplitSet::open(&first).unwrap().expect("official split set");
        let (merged, shard_of) = set.merged_header().unwrap();
        assert_eq!(merged.tensors.len(), 882);
        assert_eq!(shard_of.len(), 882);
        assert_eq!(merged.tensors.iter().filter(|t| t.name == "per_layer_token_embd.weight").count(), 1);
        let ple = merged.tensor("per_layer_token_embd.weight").unwrap();
        assert_eq!(ple.dtype, 20); // IQ4_NL in the official Q2_K build
        assert_eq!(ple.dims, vec![128, 160003584]);
    }
}
