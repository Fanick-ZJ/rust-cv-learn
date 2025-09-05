use opencv::{
    core::{AlgorithmHint, BORDER_DEFAULT, Size},
    highgui,
    imgcodecs,
    imgproc,
    prelude::*,
};

fn main() -> opencv::Result<()> {
    // 1) 读图
    let img = imgcodecs::imread(r"d:\material\DIP3E\DIP3E_CH03_Original_Images\DIP3E_Original_Images_CH03\Fig0333(a)(test_pattern_blurring_orig).tif", imgcodecs::IMREAD_COLOR)?;

    // 2) 创建窗口
    let win = "Gaussian Demo";
    highgui::named_window(win, highgui::WINDOW_AUTOSIZE)?;

    // 3) 初始值
    let mut ksize_val = 5;   // 滑块范围 1~21，我们强制转成奇数
    let mut sigma_val = 15;  // 滑块范围 0~50，实际 sigma = val / 10.0

    // 4) 创建两条滑块
    highgui::create_trackbar("ksize", win, Some(&mut ksize_val), 21, None)?;
    highgui::create_trackbar("sigma*10", win, Some(&mut sigma_val), 50, None)?;

    loop {
        // 5) 把滑块值映射到合法范围
        let k = (ksize_val.max(1) | 1).min(21) as i32; // 保证奇数 1,3,5..21
        let sigma = sigma_val as f64 * 0.1;

        // 6) 高斯滤波
        let mut dst = Mat::default();
        imgproc::gaussian_blur(
            &img,
            &mut dst,
            Size::new(k, k),
            sigma,
            sigma,
            BORDER_DEFAULT,
            AlgorithmHint::ALGO_HINT_DEFAULT,
        )?;

        // 7) 显示
        highgui::imshow(win, &dst)?;

        // 8) 按 ESC 退出
        if highgui::wait_key(30)? == 27 {
            break;
        }
    }
    Ok(())
}