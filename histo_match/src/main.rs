use opencv::imgcodecs::{imread, IMREAD_GRAYSCALE};

fn main() {
    let origin = imread(r"d:\material\DIP3E\DIP3E_CH03_Original_Images\DIP3E_Original_Images_CH03\Fig0323(a)(mars_moon_phobos).tif", IMREAD_GRAYSCALE);
}
