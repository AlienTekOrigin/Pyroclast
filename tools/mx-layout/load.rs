//! Read the first 128 complete layer-12 experts in file order. No GGUF conversion
//! is needed for the native path. Optionally compare with an existing GGUF.
#![allow(dead_code)]
#[path = "../../src/gguf.rs"] mod gguf;
#[path = "../../src/json.rs"] mod json;
use gguf::{Aligned, Gguf};
use json::J;
use std::{collections::HashMap, fs::File, io::{self, Write}, path::Path, time::Instant};
type Result<T> = std::result::Result<T,Box<dyn std::error::Error>>;
const ELEMS:usize=4096*768;
const COUNT:usize=128;

fn read<'a>(file:&File, buf:&'a mut Aligned, offset:u64, len:usize)->Result<&'a [u8]> {
    let skip=offset as usize%4096;
    let n=(skip+len).next_multiple_of(4096);
    buf.reserve(n);
    let bytes=&mut buf.slice()[..n];
    if gguf::pread(file,bytes,offset-skip as u64)?<skip+len {return Err("short tensor read".into())}
    Ok(&bytes[skip..skip+len])
}

fn pair(j:Option<&J>)->Result<[u64;2]> {
    let [J::Num(a),J::Num(b)]=j.ok_or("missing field")?.arr() else {return Err("expected integer pair".into())};
    Ok([a.parse()?,b.parse()?])
}

struct Shard {
    file:File,
    offsets:HashMap<String,u64>,
}
impl Shard {
    fn open(path:&Path)->Result<Self>{
        let file=gguf::open_raw(path)?;
        let mut buf=Aligned::new();
        let len=u64::from_le_bytes(read(&file,&mut buf,0,8)?.try_into()?);
        if !(2..=100_000_000).contains(&len){return Err("invalid header length".into())}
        let bytes=read(&file,&mut buf,8,len as usize)?;
        let J::Obj(fields)=J::parse(std::str::from_utf8(bytes)?)? else {return Err("invalid header".into())};
        let size=file.metadata()?.len();
        let mut offsets=HashMap::new();
        for (name,field) in fields {
            if !name.starts_with("layers.12.experts."){continue}
            let [rows,cols]=if name.contains(".w1."){[4096,768]}else if name.contains(".w2."){[768,4096]}else{continue};
            let width=if name.ends_with(".weight_scale"){cols/32}else if name.ends_with(".weight"){cols/2}else{continue};
            let [a,b]=pair(field.get("data_offsets"))?;
            if field.get("dtype").and_then(J::str)!=Some("U8") || pair(field.get("shape"))? != [rows,width]
                || b.checked_sub(a)!=Some(rows*width) || b>size-8-len || offsets.insert(name,8+len+a).is_some(){
                return Err("invalid MXFP4 tensor".into())
            }
        }
        Ok(Self{file,offsets})
    }
}

fn mismatches(data:&[u8], gg:&[u8])->usize {
    let (codes,scales)=data.split_at(ELEMS/2);
    let mut wrong=0;
    for ((block,scale),src) in codes.chunks_exact(16).zip(scales).zip(gg.chunks_exact(17)){
        wrong+=(*scale!=src[0]) as usize;
        for j in 0..16 {
            let pack=|k:usize| (block[k/2]>>(4*(k%2)))&15;
            wrong+=(src[j+1]!=(pack(j)|(pack(j+16)<<4))) as usize;
        }
    }
    wrong
}

fn main()->Result<()> {
    let mut args=std::env::args_os().skip(1);
    let shard=Shard::open(Path::new(&args.next().ok_or("expected safetensors shard")?))?;
    let gg=args.next().map(|p|Gguf::open(Path::new(&p))).transpose()?;
    let mut ids:Vec<_>=(0..512).filter_map(|id|{
        shard.offsets.get(&format!("layers.12.experts.{id}.w1.weight")).map(|&off|(off,id))
    }).collect();
    ids.sort_unstable();
    if ids.len()<COUNT{return Err("need 128 experts".into())}
    let mut buf=Aligned::new();
    let mut tmp=Aligned::new();
    let mut wrong=[0usize;2];
    let mut output=Vec::with_capacity(COUNT*ELEMS/32*17);
    let mut elapsed=std::time::Duration::ZERO;
    for &(_,id) in &ids[..COUNT]{
        for (i,direction) in ["up","down"].iter().enumerate(){
            let key=format!("layers.12.experts.{id}.w{}.weight",i+1);
            let start=Instant::now();
            let offset=shard.offsets[&key];
            let scale=*shard.offsets.get(&format!("{key}_scale")).ok_or("missing scales")?;
            let mut data=read(&shard.file,&mut buf,offset,ELEMS/2)?.to_vec();
            data.extend_from_slice(read(&shard.file,&mut buf,scale,ELEMS/32)?);
            elapsed+=start.elapsed();
            if let Some(g)=&gg {
                // Fourth MoE: release layers 5,7,9,12 map to GGUF blocks 3,4,5,7.
                let t=g.tensor(&format!("blk.7.ffn_{direction}_exps.weight"))?;
                if t.ty!=gguf::MXFP4 || t.count()!=ELEMS*512 || t.dims[0]!=if i==0{768}else{4096}{return Err(format!("wrong GGUF matrix {} type {} {:?}",t.name,t.ty,t.dims).into())}
                wrong[i]+=mismatches(&data,g.read(t,id*ELEMS,ELEMS,&mut tmp)?);
            }
            if i==0{output.extend_from_slice(&data)}
        }
    }
    eprintln!("layer 12, {COUNT} experts, W1+W2 reads and copies: {elapsed:?}");
    if gg.is_some(){eprintln!("GGUF differing bytes after repacking W1={}, W2={}",wrong[0],wrong[1]);}
    io::stdout().lock().write_all(&output)?;
    Ok(())
}
