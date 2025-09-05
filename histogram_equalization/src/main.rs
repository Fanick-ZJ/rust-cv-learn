use anyhow::Result;

use opencv::{core::{sum_elems, Mat, MatTraitConst, MatTraitConstManual, MatTraitManual, Vector}, imgcodecs::{imread, imwrite, IMREAD_GRAYSCALE}, imgproc};
use rayon::iter::{IndexedParallelIterator, IntoParallelIterator, IntoParallelRefIterator, IntoParallelRefMutIterator, ParallelIterator};

fn main() -> Result<()>{
    let origin = imread(r"d:\material\DIP3E\DIP3E_CH03_Original_Images\DIP3E_Original_Images_CH03\Fig0316(2)(2nd_from_top).tif", IMREAD_GRAYSCALE)?;
    let channels = Vector::from(vec![0]);
    let images: Vector<Mat> = Vector::from(vec![origin]);
    let mask = Mat::default();
    let hist_size = Vector::from(vec![256]);
    let ranges = Vector::from(vec![0.0, 255.0]);
    let mut hist = Mat::default();
    imgproc::calc_hist(&images, &channels, &mask, &mut hist, &hist_size, &ranges, false)?;
    let total = sum_elems(&hist)?[0];
    let pdf_result: Result<Vec<_>> = (0..hist.rows()).into_iter().map(|i| -> Result<f32> {
        Ok(hist.at_2d::<f32>(i, 0)? / total as f32)
    }).collect();
    let pdf = pdf_result?;
    let cdf = pdf.iter().skip(1).fold(vec![pdf[0]], |mut acc, value| {
        let last_value = acc.last().unwrap();
        acc.push(value + last_value);
        acc
    });
    let mut dst = images.get(0)?.clone();
    let dst_data = dst.data_bytes_mut()?;
    dst_data.par_iter_mut().for_each(|value | {
        *value = (cdf[*value as usize] * 255.0) as u8
    });
    let params = Vector::new();
    imwrite(r"result.jpg", &dst, &params)?;
    Ok(())
}
