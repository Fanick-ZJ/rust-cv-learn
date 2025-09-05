use std::slice;

use anyhow::Result;
use opencv::{core::{MatTrait, MatTraitConst}, highgui::{imshow, named_window, wait_key}, imgcodecs::{imread, IMREAD_COLOR, IMREAD_GRAYSCALE}};
use rayon::iter::{IntoParallelRefMutIterator, ParallelIterator};

fn main() -> Result<()> {
    named_window("origin", 0)?;
    named_window("dst", 0)?;
    let origin = imread(r"d:\material\DIP3E\DIP3E_CH03_Original_Images\DIP3E_Original_Images_CH03\Fig0312(a)(kidney).tif", IMREAD_GRAYSCALE)?;
    let mut dst = origin.clone();
    let range = 150..=255;
    let data_ptr = dst.data_mut();
    let total = dst.total() as u64 * dst.elem_size()? as u64;
    let data = unsafe {
        slice::from_raw_parts_mut(data_ptr, total as usize)
    };
    data.par_iter_mut().for_each(|value| {
        if range.contains(value) {
            *value = 255;
        } else {
            *value = 0;
        }
    });
    imshow("origin", &origin)?;
    imshow("dst", &dst)?;
    while wait_key(1)? != 27{}
    Ok(())
}
