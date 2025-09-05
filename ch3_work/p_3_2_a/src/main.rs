use std::f32::consts::E;

use anyhow::Result;
use opencv::{core::{MatTraitConstManual, MatTraitManual}, highgui::{create_trackbar, imshow, named_window, wait_key}, imgcodecs::{imread, IMREAD_GRAYSCALE}};
use rayon::iter::{IndexedParallelIterator, IntoParallelRefMutIterator, ParallelIterator};

fn main() -> Result<()> {
    let src = imread(r"d:\material\DIP3E\DIP3E_CH03_Original_Images\DIP3E_Original_Images_CH03\Fig0308(a)(fractured_spine).tif", IMREAD_GRAYSCALE)?;
    let mut k = 10;
    named_window("window", 0)?;
    create_trackbar("k", "window", Some(&mut k), 50, None)?;
    let data_ptr = src.data_bytes()?;
    loop {
        let mut dst = src.clone();
        let dst_ptr = dst.data_bytes_mut()?;
        dst_ptr.par_iter_mut().enumerate().for_each(|(i, value)| {
            let src_value = data_ptr[i] as f32 / 255.0;
            let g = (1.0 - E.powf(-(src_value as f32 * (k as f32 / 10.0)).powi(2))) * 255.0;
            *value = g.clamp(0.0, 255.0) as u8;
        });
        imshow("window", &dst)?;
        // 8) 按 ESC 退出
        if wait_key(30)? == 27 {
            break;
        }
    }
    Ok(())
}
