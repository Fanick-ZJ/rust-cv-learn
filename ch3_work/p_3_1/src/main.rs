use anyhow::Result;
use opencv::{core::{Mat, MatTraitConst, MatTraitManual, Vector}, highgui::{imshow, named_window, wait_key}, imgcodecs::{imread, IMREAD_GRAYSCALE}, imgproc::calc_hist};
use rayon::iter::{IntoParallelRefMutIterator, ParallelIterator};

fn main() -> Result<()>{
    let src = imread(r"d:\material\DIP3E\DIP3E_CH03_Original_Images\DIP3E_Original_Images_CH03\Fig0310(b)(washed_out_pollen_image).tif", IMREAD_GRAYSCALE)?;
    let mut dst = src.clone();
    named_window("src", 0)?;
    named_window("dst", 0)?;
    let channel = Vector::from(vec![0]);
    let images: Vector<Mat> = Vector::from(vec![src]);
    let mask = Mat::default(); 
    let hist_size = Vector::from(vec![256]);
    let ranges = Vector::from(vec![0.0, 255.0]);
    let mut hist = Mat::default();
    calc_hist(&images, &channel, &mask, &mut hist, &hist_size, &ranges, false)?;
    // 找出直方图中非零的灰度值
    let no_zero_gray = (0..hist.rows()).filter(|i| {
        let count = hist.at_2d::<f32>(*i, 0).unwrap_or(&0.0);
        *count > 0.0
    }).collect::<Vec<i32>>();
    // 根据原始直方图中灰度的相对位置，插值到255的范围内
    let lut: Vec<u8> = (0..=255).into_iter().map(|i| {
        match no_zero_gray.iter().enumerate().find(|(_, gray)| **gray == i) {
            Some((index, _)) => {
                (((index + 1) as f64 / no_zero_gray.len() as f64) * 255.0).clamp(0.0, 255.0) as u8
            },
            None => 0
        }
    }).collect();
    dst.data_bytes_mut()?.par_iter_mut().for_each(|value| {
        *value = lut[*value as usize];
    });
    imshow("src", &images.get(0)?)?;
    imshow("dst", &dst)?;
    while wait_key(27)? != 0 {}
    Ok(())
}
