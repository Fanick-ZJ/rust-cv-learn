use anyhow::Result;
use opencv::{core::{Mat, MatExprTraitConst, MatTraitConst, MatTraitConstManual, MatTraitManual, Vector, CV_8UC1}, imgcodecs::{imread, imwrite, IMREAD_GRAYSCALE}, imgproc::CC_STAT_WIDTH};
use rayon::iter::{IndexedParallelIterator, IntoParallelIterator, IntoParallelRefMutIterator, ParallelIterator};

fn main() -> Result<()> {
    let origin = imread(
        r"d:\material\DIP3E\DIP3E_CH03_Original_Images\DIP3E_Original_Images_CH03\Fig0314(a)(100-dollars).tif",
        IMREAD_GRAYSCALE
    )?;
    let data = origin.data_bytes()?;
    let size = origin.size()?;
    // 开始分层
    let _ = (0..8).into_par_iter().try_for_each(|i| -> opencv::Result<()> {
        let mut dst = unsafe {
            Mat::new_size(size, CV_8UC1)?
        };
        let mask = 1 << i;
        let dst_data = dst.data_bytes_mut()?;
        dst_data.par_iter_mut().enumerate().for_each(|(i, value)| {
            *value = if data[i] & mask != 0 {255} else {0}
        });
        let params = Vector::new();
        imwrite(&format!("layout_{}.jpg", i), &dst, &params)?;
        Ok(())
    });
    // 重建
    (0..8).into_par_iter().try_for_each(|i| -> opencv::Result<()> {
        for j in (i + 1)..8 {
            let mut dst = Mat::zeros_size(size, CV_8UC1)?.to_mat()?;
            let dst_data = dst.data_bytes_mut()?;
            dst_data.par_iter_mut().enumerate().for_each(|(idx, value)| {
                *value = ((data[idx] & (1 << i)) != 0) as u8 * (1 << i)
                    | ((data[idx] & (1 << j)) != 0) as u8 * (1 << j);
            });
            let params = Vector::new();
            imwrite(&format!("rebuild_{}_{}.jpg", i, j), &dst, &params)?;
        }
        Ok(())
    })?;
    Ok(())
}
