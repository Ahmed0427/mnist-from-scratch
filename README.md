# mnist-from-scratch

A handwritten-digit recognizer in plain Rust. No ML libraries, no matrix
crates: just `Vec<f64>`, loops, and the chain rule.

    784 pixels  -->  56 hidden (sigmoid)  -->  10 outputs (sigmoid)

Reaches about 95% accuracy on the 10,000 MNIST test images after 5 epochs.


## Quick start

1. Get the 4 MNIST files (Kaggle / GitHub mirrors) and put them in `data/`:

       data/train-images.idx3-ubyte    60,000 images   ~47 MB
       data/train-labels.idx1-ubyte    60,000 labels   ~60 KB
       data/t10k-images.idx3-ubyte     10,000 images   ~7.8 MB
       data/t10k-labels.idx1-ubyte     10,000 labels   ~10 KB

2. Run it. Always use `--release`: debug builds are 10-50x slower.

       cargo run --release

   Output looks like:

       epoch 0: 93.xx%
       ...
       epoch 4: 95.xx%

Settings (epochs, learning rate, layer sizes) are at the top of `main()`.
The only dependency is `rand`, for random weights and shuffling.


## The MNIST file format

Big-endian header, then raw bytes. One byte per pixel (0 = background,
255 = ink), stored image after image, row by row.

    images file                        labels file
    offset  value                      offset  value
    0       u32 magic = 2051           0       u32 magic = 2049
    4       u32 count                  4       u32 count
    8       u32 rows  = 28             8...    u8 label (0-9), one each
    12      u32 cols  = 28
    16...   u8 pixels, 784 per image

Image `i` is the 784 bytes starting at `16 + i * 784`.
Read a header field with `u32::from_be_bytes(bytes[0..4].try_into()?)`.
Pixels are scaled to 0.0..1.0 (divide by 255) before going into the network.


## How the network works

### Forward pass (making a guess)

Each neuron takes a weighted sum of its inputs plus a bias (that's `z`),
then squashes it with sigmoid (that's `a`, the activation):

    z = w . x + b
    a = sigmoid(z) = 1 / (1 + e^-z)

Do that layer by layer. The guess is the index of the biggest output
(argmax).

Weights are stored as one flat `Vec` per layer, row-major:

    weight from input i to neuron j  =  weights[j * n_in + i]

### Loss (how wrong was it)

The label becomes a one-hot target `y`, e.g. 3 -> [0,0,0,1,0,0,0,0,0,0].

    C = 1/2 * sum_j (a_j - y_j)^2

### Backprop (who is to blame)

`delta` of a neuron = how much the loss changes if that neuron's `z`
goes up a little (dC/dz). Sigmoid's slope is `a * (1 - a)`.

    1. Output layer delta
       delta_j = (a_j - y_j) * a_j * (1 - a_j)

    2. Hidden layer delta (go backwards)
       delta_i = (sum_j w[j][i] * delta_j) * a_i * (1 - a_i)

    3. Weight update
       w[j][i] -= lr * delta_j * input_i

    4. Bias update
       b[j] -= lr * delta_j

Why each one works, in plain words:

  1. `z` changes `a`, `a` changes the loss. (a - y) is how much the loss
     cares about `a`; a(1 - a) is how much `a` moves when `z` moves.
     Multiply the two links of the chain.

  2. A hidden neuron doesn't touch the loss directly, only through every
     neuron in the next layer. Nudging it moves next-neuron j by
     w[j][i], and j matters to the loss by delta_j. Add up all those
     paths, then multiply by its own sigmoid slope. Same chain rule as
     (1), just summed over many paths.

  3. z_j = sum(w * input) + b, so raising w[j][i] raises z_j by input_i.
     So dC/dw = delta_j * input_i. If the input was 0, the weight didn't
     matter and gets no blame. Minus sign = step downhill.

  4. Same as (3), but a bias's "input" is always 1.

Order matters: compute ALL deltas first, then update the weights.
Step 2 needs the old weights.

### Training (where the learning comes from)

    for each epoch:
        shuffle the 60,000 training images
        for each image:
            forward pass -> backprop -> nudge every weight a little
        measure accuracy on the 10,000 test images

Each nudge helps one image. Over 60,000 images the nudges that only help
one image cancel out, and the ones that help many add up. What's left
is the pattern. That's the "magic".


## Code map (`src/main.rs`)

    Images              parse the image file, get image i as bytes or f64s
    load_labels         parse the label file
    Layer               weights, biases, output, delta for one layer
    Layer::forward      weighted sum + sigmoid for every neuron
    Network::new        [784, 56, 10] -> one Layer per pair of sizes
    Network::predict    forward pass through all layers
    Network::train_one  forward + backprop + update, for one image
    shuffle             Fisher-Yates shuffle of the training order
    argmax              index of the biggest output = the guess


## Lessons learned / gotchas

- Scale the initial weights by 1/sqrt(n_in). With weights in -1..1, a
  hidden neuron sums 784 terms, gets z around +-10, and sigmoid is flat
  there: gradients ~0, learning crawls.

- Evaluate on the TEST set, not the training set. The network can
  memorize training data; test accuracy is the honest number.

- ~10% accuracy = random guessing = something is wired wrong. Here it
  was predicting on training image i but comparing to test label i.
  Keeping images and labels together (e.g. an `evaluate(nn, images,
  labels)` fn) makes that bug impossible.

- Sanity check for backprop: train on ONE image 100 times. The output
  for its label should go to ~1 and the loss toward 0. If the loss goes
  up, a sign is wrong.

- Gradient check: nudge one weight by +-1e-5, compute
  (C+ - C-) / 2e-5, and compare it with the backprop gradient.

- Rust borrow checker: updating layer l needs layers[l-1].output while
  layers[l] is borrowed mutably. Fix: `.clone()` the input, or use
  `split_at_mut`.

- Shuffle every epoch, so the network doesn't learn the order.

- `cargo run --release`. Seriously.


## Ideas if I come back

- Save/load the trained weights (`f64::to_le_bytes` / `from_le_bytes`).
- Predict on my own drawn digit: draw white-on-black, then
      magick digit.png -colorspace gray -resize 28x28! digit.pgm
  PGM is a tiny header "P5\n28 28\n255\n" plus 784 raw bytes.
- Softmax output + cross-entropy loss (learns faster, about 97-98%).
- Mini-batches: average gradients over ~10-32 images per update.
- Try other activations (ReLU), more layers, learning-rate decay.
- Experiment: lr = 0.05 / 0.3 / 1.0, hidden = 30 / 100, and compare.
