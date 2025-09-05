use anyhow::Result;
use opencv::{core::{Mat, MatExprTraitConst, MatTraitConst, MatTraitConstManual, MatTraitManual, Point, Size, BORDER_DEFAULT, CV_8UC1}, highgui::{imshow, named_window, wait_key}, imgcodecs::{imread, IMREAD_GRAYSCALE}, imgproc::{filter_2d, laplacian}};
use rayon::iter::{IndexedParallelIterator, IntoParallelRefMutIterator, ParallelIterator};

fn main() ->Result<()>{
    named_window("src", 0)?;
    named_window("laplace", 0)?;
    named_window("dst", 0)?;
    named_window("cv_laplace", 0)?;
    let src = imread(r"d:\material\DIP3E\DIP3E_CH03_Original_Images\DIP3E_Original_Images_CH03\Fig0338(a)(blurry_moon).tif", IMREAD_GRAYSCALE)?;
    let src_data = src.data_bytes()?;
    let (w, h) = (src.cols(), src.rows());
    let kernel = Mat::from_slice_2d(&vec![
        [0.0, 1.0, 0.0],
        [1.0, -4.0, 1.0],
        [0.0, 1.0, 0.0],
    ])?;
    let mut laplace = Mat::default();
    filter_2d(
        &src, 
        &mut laplace, 
        -1, 
        &kernel, 
        Point::new(-1, -1), 
        0.0, 
        BORDER_DEFAULT
    )?;
    let lapace_data = laplace.data_bytes()?;
    let mut dst = Mat::zeros(h, w, CV_8UC1)?.to_mat()?;
    let dst_data = dst.data_bytes_mut()?;
    dst_data.par_iter_mut().enumerate().for_each(|(i, value)| {
        let d = src_data[i] as i16 - lapace_data[i] as i16;
        *value = d.clamp(0,255) as u8;
    });
    let mut cv_laplace = Mat::default();
    laplacian(&src, &mut cv_laplace, -1, 1, 1.0, 0.0, BORDER_DEFAULT)?;
    imshow("src", &src)?;
    imshow("dst", &dst)?;
    imshow("laplace", &laplace)?;
    imshow("cv_laplace", &cv_laplace)?;
    while wait_key(1)? != 27{}
    Ok(())
}
