use rand;
use std::fs;
use std::path::{Path, PathBuf};

static IMAGE_MAGIC: u32 = 2051;
static LABEL_MAGIC: u32 = 2049;

#[allow(dead_code)]
struct Layer {
    n_in: usize,
    n_out: usize,
    weights: Vec<f64>, // n_out rows, each n_in long
    biases: Vec<f64>,
    output: Vec<f64>,
    delta: Vec<f64>,
}

impl Layer {
    fn new(n_in: usize, n_out: usize) -> Self {
        let s = 1.0 / (n_in as f64).sqrt();
        Layer {
            n_in,
            n_out,
            weights: get_rand_vec(n_in * n_out, -s, s),
            biases: vec![0.0; n_out],
            output: vec![0.0; n_out],
            delta: vec![0.0; n_out],
        }
    }

    fn forward(&mut self, x: &[f64]) {
        for i in 0..self.n_out {
            let b = self.biases[i];
            let row = &self.weights[i * self.n_in..(i + 1) * self.n_in];
            let z: f64 = row.iter().zip(x).map(|(w, x)| w * x).sum::<f64>() + b;
            self.output[i] = sigmoid(z);
        }
    }
}

struct Network {
    layers: Vec<Layer>,
}

impl Network {
    fn new(sizes: &[usize]) -> Self {
        // [784, 30, 10] -> Layer(784→30), Layer(30→10)
        let layers = sizes.windows(2).map(|s| Layer::new(s[0], s[1])).collect();
        Network { layers }
    }

    fn predict(&mut self, input: &[f64]) -> Vec<f64> {
        let mut x = input;
        for layer in &mut self.layers {
            layer.forward(x);
            x = &layer.output;
        }
        x.to_vec()
    }

    fn train_one(&mut self, input: &[f64], label: u8, lr: f64) -> Vec<f64> {
        self.predict(input);
        let target = one_hot_encode_label(label);
        let n = self.layers.len();

        let out = &mut self.layers[n - 1];
        for j in 0..out.n_out {
            let o = out.output[j];
            out.delta[j] = (o - target[j] as f64) * o * (1.0 - o);
        }

        for l in (0..n - 1).rev() {
            for i in 0..self.layers[l].n_out {
                let mut error = 0.0;
                let next = &self.layers[l + 1];
                for j in 0..next.n_out {
                    error += next.weights[j * next.n_in + i] * next.delta[j];
                }
                let h = self.layers[l].output[i];
                self.layers[l].delta[i] = error * h * (1.0 - h);
            }
        }

        for l in 0..n {
            let layer_input: Vec<f64> = if l != 0 {
                self.layers[l - 1].output.clone()
            } else {
                input.to_vec()
            };

            let layer = &mut self.layers[l];
            for i in 0..layer.n_out {
                for j in 0..layer.n_in {
                    layer.weights[i * layer.n_in + j] -= lr * layer.delta[i] * layer_input[j];
                }
                layer.biases[i] -= lr * layer.delta[i];
            }
        }

        return self.layers[n - 1].output.clone();
    }
}

struct Images {
    bytes: Vec<u8>,
    cols: u32,
    rows: u32,
    count: u32,
}

impl Images {
    fn new(path: PathBuf) -> Self {
        const HEADER_SIZE: u32 = 16;
        let bytes = fs::read(path).unwrap();
        let magic = u32::from_be_bytes(bytes[0..4].try_into().unwrap());
        let count = u32::from_be_bytes(bytes[4..8].try_into().unwrap());
        let rows = u32::from_be_bytes(bytes[8..12].try_into().unwrap());
        let cols = u32::from_be_bytes(bytes[12..16].try_into().unwrap());
        assert_eq!(bytes.len() as u32, (count * cols * rows) + HEADER_SIZE);
        assert_eq!(magic, IMAGE_MAGIC);
        Images {
            bytes: (&bytes[HEADER_SIZE as usize..]).to_vec(),
            rows: rows,
            cols: cols,
            count: count,
        }
    }
    fn get(&self, i: u32) -> Vec<u8> {
        let l = (i * self.cols * self.rows) as usize;
        let r = ((i + 1) * self.cols * self.rows) as usize;
        return (&self.bytes[l..r]).to_vec();
    }
    #[allow(dead_code)]
    fn print(&self, i: u32) {
        let r = self.rows;
        let c = self.cols;
        let image_bytes = self.get(i);
        for i in 0..r {
            for j in 0..c {
                let p = image_bytes[(i * c + j) as usize];
                print!("\x1b[38;2;{p};{p};{p}m█\x1b[0m");
            }
            println!();
        }
    }
}

fn main() {
    let base = Path::new("./data");
    let training_images_path: PathBuf = base.join("train-images.idx3-ubyte");
    let training_labels_path: PathBuf = base.join("train-labels.idx1-ubyte");
    let _test_images_path: PathBuf = base.join("t10k-images.idx3-ubyte");
    let _test_labels_path: PathBuf = base.join("t10k-labels.idx1-ubyte");

    let labels = load_labels(training_labels_path);
    let images = Images::new(training_images_path);
    assert_eq!(images.count as usize, labels.len());

    let mut output = Vec::new();
    let mut nn = Network::new(&[784, 30, 10]);
    for _ in 0..100 {
        let image_bytes = images.get(0);
        let input: Vec<f64> = image_bytes.iter().map(|&p| p as f64 / 255.0).collect();
        output = nn.train_one(&input, labels[0], 0.1);
    }
    println!("{:#?}", output);
}

fn load_labels(path: PathBuf) -> Vec<u8> {
    let bytes = fs::read(path).unwrap();
    let magic = u32::from_be_bytes(bytes[0..4].try_into().unwrap());
    assert_eq!(magic, LABEL_MAGIC);
    return (&bytes[8..]).to_vec();
}

#[allow(dead_code)]
fn one_hot_encode_label(value: u8) -> [u8; 10] {
    assert!(value <= 9);
    let mut res = [0u8; 10];
    res[value as usize] = 1;
    return res;
}

fn get_rand_vec(size: usize, min: f64, max: f64) -> Vec<f64> {
    let mut res = Vec::new();
    for _ in 0..size {
        let x: f64 = rand::random_range(min..=max);
        res.push(x);
    }
    res
}

#[allow(dead_code)]
fn max_idx(values: &[f64]) -> usize {
    let mut res: usize = 0;
    let mut max: f64 = values[0];
    for i in 0..values.len() {
        if values[i] > max {
            max = values[i];
            res = i;
        }
    }
    return res;
}

fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}
