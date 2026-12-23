// Pictures for DeepSeek: not here yet.
use crate::hip::{Ferry, Ptr, Stream};
use crate::picture::Picture;
pub struct Eyes;
impl Eyes {
    pub fn room(_: &Picture) -> usize { 0 }
    pub fn load(_: &std::path::Path) -> Result<Eyes, String> { Err("pictures are not supported with this model yet".into()) }
    pub fn read(&self, _: &Picture, _: Ptr, _: Stream, _: Stream, _: &Ferry) {}
}
