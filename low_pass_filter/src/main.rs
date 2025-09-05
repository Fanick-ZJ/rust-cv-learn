use anyhow::Result;
use ndarray::{Array2};
use opencv::{boxed_ref::BoxedRef, core::{DataType, Mat, MatTraitConst, Point, BORDER_DEFAULT}, highgui::{imshow, named_window, wait_key}, imgcodecs::{imread, imwrite, IMREAD_GRAYSCALE}, imgproc::filter_2d};

fn c_as_mat<'a, T: DataType>(array: &'a Array2<T>) -> Result<BoxedRef<'a, Mat>> {
    let (rows, cols) = array.dim();

    let data = array
        .as_slice()
        .ok_or_else(|| anyhow::anyhow!("Image was not contiguous"))?;

    let cv_type = T::opencv_type();

    // SAFETY: We have confirmed that the array data is triplets of `T`, and
    // there must be "rows * cols" such triplets. The fact that `as_slice()`
    // succeeded confirms that the array data is contiguous and in
    // row-major order. The `BoxedRef` ensures that the Mat we are
    // about to create cannot outlive the array data to which it refers.
    let m: BoxedRef<_> = unsafe {
        Mat::new_rows_cols_with_data_unsafe(
            rows as i32,
            cols as i32,
            cv_type,
            data.as_ptr() as *mut std::ffi::c_void,
            opencv::core::Mat_AUTO_STEP,
        )?
        .into()
    };

    Ok(m)
}


fn main() ->Result<()>{
    named_window("origin", 0)?;
    named_window("dst", 0)?;
    let origin = imread(r"d:\material\DIP3E\DIP3E_CH03_Original_Images\DIP3E_Original_Images_CH03\Fig0333(a)(test_pattern_blurring_orig).tif", IMREAD_GRAYSCALE)?;
    let (h, w) = (origin.rows() as usize, origin.cols() as usize);
    let kernal = Array2::<f64>::ones((3,3)) / 9.0;
    println!("{:?}", kernal);
    let mut dst = Mat::default();
    let anchor = Point::new(-1, -1);
    filter_2d(
        &origin, 
        &mut dst, 
        -1, 
        &c_as_mat(&kernal)?, 
        anchor,
        0.0,
        BORDER_DEFAULT
    )?;
    imshow("origin", &origin)?;
    imshow("dst", &dst)?;
    while wait_key(1)? != 27{}
    Ok(())
}
