use std::fs;
use std::path::{Path, PathBuf};

static IMAGE_MAGIC: u32 = 2051;
static LABEL_MAGIC: u32 = 2049;

struct Images {
    bytes: Vec<u8>,
    cols: u32,
    rows: u32,
    count: u32,
}

fn print_image_ascii(image_bytes: &[u8], rows: u32, cols: u32) {
    const RAMP_DARK_BG: &[u8] = b".:-=+*#%@";
    let max_idx = RAMP_DARK_BG.len() - 1;
    for i in 0..rows {
        for j in 0..cols {
            let pixel = image_bytes[(i * cols + j) as usize] as usize;
            let idx = pixel * max_idx / 255;
            print!("{}", RAMP_DARK_BG[idx] as char);
        }
        println!();
    }
}

fn load_images(path: PathBuf) -> Images {
    const HEADER_SIZE: u32 = 16;
    let bytes = fs::read(path).unwrap();
    let magic = u32::from_be_bytes(bytes[0..4].try_into().unwrap());
    let count = u32::from_be_bytes(bytes[4..8].try_into().unwrap());
    let rows = u32::from_be_bytes(bytes[8..12].try_into().unwrap());
    let cols = u32::from_be_bytes(bytes[12..16].try_into().unwrap());
    assert_eq!(magic, IMAGE_MAGIC);
    Images {
        bytes: (&bytes[HEADER_SIZE as usize..]).to_vec(),
        rows: rows,
        cols: cols,
        count: count,
    }
}

fn load_labels(path: PathBuf) -> Vec<u8> {
    let bytes = fs::read(path).unwrap();
    let magic = u32::from_be_bytes(bytes[0..4].try_into().unwrap());
    assert_eq!(magic, LABEL_MAGIC);
    return (&bytes[8..]).to_vec();
}

fn main() {
    let base = Path::new("./data");

    let training_images_path: PathBuf = base.join("train-images.idx3-ubyte");
    let training_labels_path: PathBuf = base.join("train-labels.idx1-ubyte");
    let _test_images_path: PathBuf = base.join("t10k-images.idx3-ubyte");
    let _test_labels_path: PathBuf = base.join("t10k-labels.idx1-ubyte");
    let labels = load_labels(training_labels_path);
    let images = load_images(training_images_path);
    assert_eq!(images.count as usize, labels.len());
    assert_eq!(
        images.bytes.len() as u32,
        images.count * images.cols * images.rows
    );

    println!("label 0: {}", labels[0]);
    print_image_ascii(
        &images.bytes[0..(images.cols * images.rows) as usize],
        images.cols,
        images.rows,
    );
}
