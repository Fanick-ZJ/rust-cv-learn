use std::slice;

use opencv::{
    core::{min_max_loc, Mat, MatTrait, MatTraitConst}, highgui::{imshow, named_window, wait_key}, imgcodecs, imgproc
};
use anyhow::Result;
use rayon::iter::{IntoParallelIterator, ParallelIterator};

fn main() -> Result<()> {
    let origin = imgcodecs::imread(
        r"d:\material\DIP3E\DIP3E_CH03_Original_Images\DIP3E_Original_Images_CH03\Fig0316(2)(2nd_from_top).tif", 
        imgcodecs::IMREAD_COLOR
    )?;
    let _ = named_window("origin", 0);
    let _ = named_window("stretching", 0);

    let total = origin.total() as u64 * origin.elem_size()? as u64;
    let mut stretched = origin.clone();
    let mut r_min = 0.0;
    let mut r_max = 255.0;
    let _ = min_max_loc(&origin, Some(&mut r_min), Some(&mut r_max), None, None, &Mat::default());
    let data = unsafe {
        slice::from_raw_parts_mut(stretched.data_mut(), total as usize)
    };

    data.into_par_iter().for_each(|pixel| {
        let value = (*pixel as f64 - r_min) / (r_max - r_min) * 255.0;
        *pixel = value.clamp(0.0, 255.0) as u8;
    });
    imshow("origin", &origin)?;
    imshow("stretching", &stretched)?;
    while wait_key(1)? != 27{}
    Ok(())
}
