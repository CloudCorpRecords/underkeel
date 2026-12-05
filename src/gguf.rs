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
pub fn dtype_name(d: u32) -> &'static str { match d {0=>"F32",1=>"F16",2=>"Q4_0",3=>"Q4_1",6=>"Q5_0",7=>"Q5_1",8=>"Q8_0",9=>"Q8_1",10=>"Q2_K",11=>"Q3_K",12=>"Q4_K",13=>"Q5_K",14=>"Q6_K",15=>"Q8_K",16=>"IQ2_XXS",17=>"IQ2_XS",18=>"IQ3_XXS",19=>"IQ1_S",20=>"IQ4_NL",21=>"IQ3_S",22=>"IQ2_S",23=>"IQ4_XS",28=>"F64",29=>"IQ1_M",30=>"BF16",34=>"TQ1_0",35=>"TQ2_0",39=>"MXFP4",_=>"other"} }

/// Typed metadata value (the string-flattening `parse` above loses array
/// contents; architectures like gemma4 store per-layer arrays we need).
#[derive(Debug, Clone)]
pub enum Value {
    U8(u8), I8(i8), U16(u16), I16(i16), U32(u32), I32(i32), F32(f32),
    Bool(bool), Str(String), U64(u64), I64(i64), F64(f64),
    ArrU32(Vec<u32>), ArrI32(Vec<i32>), ArrI64(Vec<i64>), ArrF64(Vec<f64>), ArrBool(Vec<bool>),
    ArrU64(Vec<u64>),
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
                7 => { let mut v = Vec::with_capacity(n); for _ in 0..n { r.read_exact(&mut b1)?; v.push(b1[0] != 0); } Value::ArrBool(v) }
                10 => { let mut v = Vec::with_capacity(n); for _ in 0..n { v.push(rd_u64(r)?); } Value::ArrU64(v) }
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
