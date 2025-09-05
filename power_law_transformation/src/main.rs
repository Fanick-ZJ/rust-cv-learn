use core::slice;

use anyhow::Result;
use opencv::{
    highgui::{named_window, create_trackbar, imshow, wait_key},
    imgproc,
    imgcodecs,
    core::{AlgorithmHint},
    prelude::*,
    videoio::{VideoCapture, CAP_ANY},
};
use rayon::iter::{IntoParallelRefMutIterator, ParallelIterator};
fn main() -> Result<()> {

    let mut image = imgcodecs::imread(r"d:\material\DIP3E\DIP3E_CH03_Original_Images\DIP3E_Original_Images_CH03\Fig0308(a)(fractured_spine).tif", imgcodecs::IMREAD_COLOR)?;

    // 2. 创建窗口 & 滑动条
    named_window("Power_low_transformation", 0)?;
    let STAND = 100.0;

    let mut gamma = STAND as i32;
    let callback = Box::new(move |value| {
        // thresh = value;
    });
    create_trackbar(
        "C",
        "Power_low_transformation",
        Some(&mut gamma),   // 初始值 & 绑定变量
        500,              // 最大值
        Some(callback),   // 回调（可为 None）
    )?;
    loop {
        let mut copyed = image.clone();
        let data_ptr = copyed.data_mut();
        let total_bytes = image.total() as u64 * image.elem_size()? as u64;
        let expand = gamma as f64 / STAND;
        
        println!("expand: {expand}");
        // 将原始指针转换为可变切片
        let data = unsafe { slice::from_raw_parts_mut(data_ptr, total_bytes as usize) };
        data.par_iter_mut().for_each(|pixel| {
            let normalized = *pixel as f64 / 255.0;
            let powered = normalized.powf(expand);
            *pixel = (powered * 255.0).clamp(0.0, 255.0) as u8;
        });
        imshow("Power_low_transformation", &copyed)?;
        if wait_key(1)? == 27 {             // ESC 退出
            break;
        }
    }
    Ok(())
}