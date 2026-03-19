# Ensemble NanoLanguage Model

This is a command line utility for training and using a text neural network in Rust. The model uses a Diffusion Transformer architecture with quantized weights (BitLinear) and combines two networks into an ensemble. A dynamic tokenizer based on Markov chains is used for text processing.

## Key features

* Weight quantization: BitLinear layers use values of -1, 0, and 1 during the forward pass.
* Dynamic vocabulary: new words are automatically added to the tokenizer dictionary.
* Markov chains: text generation relies on transition probabilities between words and neural network predictions.
* JSON interface: data exchange during training occurs via standard input and output (stdin/stdout) in JSON format.

## Build

You need the Cargo package manager to build the project.

```bash
cargo build --release
```

## Usage

The program supports three main commands: initialization, training, and generation.

### 1. Initialization (init)

Creates a new blank model with specified dimensions and saves the weights to a file.

```bash
cargo run --release -- init --weights model_weights.json --embed-dim 16 --num-blocks 2
```

Parameters:
* `weights`: path to the file to save weights (default is ensemble_weights.json).
* `embed-dim`: embedding dimension size.
* `num-blocks`: number of transformer blocks.

### 2. Training (train-io)

Starts the training loop. The program reads standard input line by line. Each line must be a valid JSON object.

```bash
cargo run --release -- train-io --weights model_weights.json --mutation-rate 0.05 --noise-level 0.6
```

Input JSON object format:

```json
{
  "input": "input context",
  "target": "target text",
  "epochs": 5
}
```

After each step, the program updates the weights file and prints a JSON response to the console with the status, initial and final loss values, and the current vocabulary size.

### 3. Generation (generate)

Generates text continuation using the saved model weights.

```bash
cargo run --release -- generate --weights model_weights.json --text "Start of the sentence" --noise-level 0.6
```

Parameters:
* `text`: input text to process. If this parameter is not specified, the program will expect a string input via stdin.
* `noise-level`: noise level for diffusion.

The response is returned in JSON format and contains the original input and the generated output.
