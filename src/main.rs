use clap::{Parser, Subcommand};
use std::io::{self, BufRead, Write};
use std::fs;

mod model;
mod tokenizer;
mod utils;

use model::TextDiffusionModel;
use serde::{Deserialize, Serialize};
use tokenizer::DynamicMarkovTokenizer;
use utils::{average_probabilities, calculate_cross_entropy, sample_top_k, cross_entropy_backward};

type Matrix = Vec<Vec<f64>>;

#[derive(Parser)]
#[command(author, version, about, long_about = None)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Initialize a new blank model and save it to a file
    Init {
        #[arg(short, long, default_value = "ensemble_weights.json")]
        weights: String,
        #[arg(long, default_value_t = 16)]
        embed_dim: usize,
        #[arg(long, default_value_t = 2)]
        num_blocks: usize,
    },
    /// Train via Standard Input (stdin) loop. Expects JSON objects with `input`, `target`, `epochs`.
    TrainIO {
        #[arg(short, long, default_value = "ensemble_weights.json")]
        weights: String,
        #[arg(short, long, default_value_t = 0.05)]
        mutation_rate: f64,
        #[arg(short, long, default_value_t = 0.6)]
        noise_level: f64,
    },
    /// Generate output using saved weights. Expects input text via args or stdin.
    Generate {
        #[arg(short, long, default_value = "ensemble_weights.json")]
        weights: String,
        /// The text to denoise/process
        #[arg(short, long)]
        text: Option<String>,
        #[arg(short, long, default_value_t = 0.6)]
        noise_level: f64,
    },
}

#[derive(Serialize, Deserialize)]
struct EnsembleWeights {
    model_a: TextDiffusionModel,
    model_b: TextDiffusionModel,
    tokenizer: DynamicMarkovTokenizer,
}

// Struct for JSON IO format
#[derive(Deserialize)]
struct TrainPayload {
    input: String,
    target: String,
    epochs: usize,
}

#[derive(Serialize)]
struct TrainResponse {
    status: String,
    initial_loss: f64,
    final_loss: f64,
    vocab_size: usize,
}

fn add_markov_noise(word_indices: &[usize], noise_level: f64, vocab_size: usize) -> Matrix {
    word_indices
        .iter()
        .map(|&target_idx| {
            let mut probabilities = vec![0.0; vocab_size];
            for i in 0..vocab_size {
                if i == target_idx {
                    probabilities[i] = 1.0 - noise_level + (noise_level / vocab_size as f64);
                } else {
                    probabilities[i] = noise_level / vocab_size as f64;
                }
            }
            probabilities
        })
        .collect()
}

fn main() {
    let cli = Cli::parse();

    match &cli.command {
        Commands::Init { weights, embed_dim, num_blocks } => {
            let mut tokenizer = DynamicMarkovTokenizer::new();
            let initial_vocab = tokenizer.vocab_size();
            
            let model_a = TextDiffusionModel::new(initial_vocab, *embed_dim, *num_blocks);
            let model_b = TextDiffusionModel::new(initial_vocab, *embed_dim, *num_blocks);

            let w = EnsembleWeights { model_a, model_b, tokenizer };
            let json = serde_json::to_string_pretty(&w).unwrap();
            fs::write(weights, json).expect("Failed to write weights file");
            println!("Initialized new model at '{}' (embed_dim: {}, blocks: {})", weights, embed_dim, num_blocks);
        }

        Commands::TrainIO { weights, mutation_rate, noise_level } => {
            run_train_io(weights, *mutation_rate, *noise_level);
        }

        Commands::Generate { weights, text, noise_level } => {
            run_generation(weights, text.as_deref(), *noise_level);
        }
    }
}

fn run_train_io(weights_path: &str, mutation_rate: f64, noise_level: f64) {
    let json = fs::read_to_string(weights_path).expect("Could not read weights file");
    let mut weights: EnsembleWeights = serde_json::from_str(&json).expect("Invalid JSON in weights file");
    weights.tokenizer.init_regex();

    // Setup stdin reader for JSON-lines from Colab / Python
    let stdin = io::stdin();
    for line in stdin.lock().lines() {
        let line = line.expect("Failed to read line from stdin");
        if line.trim().is_empty() { continue; }

        let payload: TrainPayload = match serde_json::from_str(&line) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("Error parsing JSON: {}", e);
                continue;
            }
        };

        // 1. Process target to update tokenizer & models
        let target_ids = weights.tokenizer.tokenize(&payload.target);
        weights.tokenizer.update_chain(&target_ids);
        
        // ensure input strings are also tokenized so words are known
        let _input_ids = weights.tokenizer.tokenize(&payload.input); 

        let current_vocab_size = weights.tokenizer.vocab_size();
        weights.model_a.resize_vocab(current_vocab_size);
        weights.model_b.resize_vocab(current_vocab_size);

        // 2. We use target_ids as the "Guide / Teacher"
        let noisy_state = add_markov_noise(&target_ids, noise_level, current_vocab_size);

        // Initial pass
        let probs_a = weights.model_a.forward(&noisy_state);
        let probs_b = weights.model_b.forward(&noisy_state);
        let best_combined_probs = average_probabilities(&probs_a, &probs_b);
        let initial_loss = calculate_cross_entropy(&best_combined_probs, &target_ids);
        
        // 3. Gradient Descent Loop
        let mut best_loss = initial_loss;
        let lr = mutation_rate; // Using mutation_rate argument as learning rate

        for _ in 0..payload.epochs {
            let current_probs_a = weights.model_a.forward(&noisy_state);
            let current_probs_b = weights.model_b.forward(&noisy_state);
            let current_combined_probs = average_probabilities(&current_probs_a, &current_probs_b);
            let current_loss = calculate_cross_entropy(&current_combined_probs, &target_ids);
            
            best_loss = current_loss;

            let grad_combined = cross_entropy_backward(&current_combined_probs, &target_ids);
            
            // Because combined = (A + B) / 2, grad_A = grad_combined / 2
            let mut grad_a = grad_combined.clone();
            let mut grad_b = grad_combined.clone();
            for i in 0..grad_a.len() {
                for j in 0..grad_a[i].len() {
                    grad_a[i][j] /= 2.0;
                    grad_b[i][j] /= 2.0;
                }
            }

            weights.model_a.backward(&grad_a, lr);
            weights.model_b.backward(&grad_b, lr);
        }

        // Save immediately after successful step
        let json_out = serde_json::to_string_pretty(&weights).unwrap();
        fs::write(weights_path, json_out).expect("Failed to write weights file");

        // Send response back via stdout
        let response = TrainResponse {
            status: "success".into(),
            initial_loss,
            final_loss: best_loss,
            vocab_size: current_vocab_size,
        };
        println!("{}", serde_json::to_string(&response).unwrap());
        io::stdout().flush().unwrap();
    }
}

fn run_generation(weights_path: &str, text: Option<&str>, noise_level: f64) {
    let json = fs::read_to_string(weights_path).expect("Could not read weights file");
    let mut weights: EnsembleWeights = serde_json::from_str(&json).expect("Invalid JSON in weights file");
    weights.tokenizer.init_regex();

    let input_text = if let Some(t) = text {
        t.to_string()
    } else {
        // Fallback to reading from stdin if no arg provided
        let mut buffer = String::new();
        io::stdin().read_line(&mut buffer).expect("Failed to read stdin");
        buffer.trim().to_string()
    };

    if input_text.is_empty() {
        eprintln!("No text provided for generation.");
        return;
    }

    let mut token_ids = weights.tokenizer.tokenize(&input_text);
    let vocab_size = weights.tokenizer.vocab_size();
    
    weights.model_a.resize_vocab(vocab_size);
    weights.model_b.resize_vocab(vocab_size);
    
    let max_new_tokens = 50;
    let temperature = 0.8;
    let top_k = 10;
    let markov_weight = 0.5;
    
    let end_token_id = weights.tokenizer.token_to_id.get("[END]").copied();

    for _ in 0..max_new_tokens {
        let noisy_state = add_markov_noise(&token_ids, noise_level, vocab_size);

        let probs_a = weights.model_a.forward(&noisy_state);
        let probs_b = weights.model_b.forward(&noisy_state);
        let combined_probs = average_probabilities(&probs_a, &probs_b);

        // Get the distribution for the last token to predict the next one
        let last_nn_probs = combined_probs.last().unwrap();
        
        // Get Markov probabilities for the current last token
        let current_last_id = *token_ids.last().unwrap();
        let markov_probs = weights.tokenizer.get_next_token_probabilities(current_last_id);
        
        // Fusion
        let mut final_probs = vec![0.0; vocab_size];
        for i in 0..vocab_size {
            final_probs[i] = (1.0 - markov_weight) * last_nn_probs.get(i).copied().unwrap_or(0.0) + markov_weight * markov_probs.get(i).copied().unwrap_or(0.0);
        }
        
        let next_token_id = sample_top_k(&final_probs, top_k, temperature);
        token_ids.push(next_token_id);
        
        if Some(next_token_id) == end_token_id {
            break;
        }
    }

    let result = weights.tokenizer.decode(&token_ids);
    
    #[derive(Serialize)]
    struct GenerateResponse {
        input: String,
        output: String,
    }
    
    let resp = GenerateResponse {
        input: input_text,
        output: result,
    };
    
    println!("{}", serde_json::to_string(&resp).unwrap());
}